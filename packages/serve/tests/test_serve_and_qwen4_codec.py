"""Unit & integration tests for EdgeNG serving layer and Qwen4 codec plugin."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
import numpy as np
import pytest
from PIL import Image

from edgeng_serve.app import create_app
from edgeng_serve.async_engine import EngineEvent, EngineSamplingConfig
from edgeng_serve.codec_base import detect_model_type, load_codec
from edgeng_serve.ir import (
    CanonicalContentPart,
    CanonicalImage,
    CanonicalMessage,
    CanonicalRequest,
    CanonicalTool,
    EncodedPrompt,
    TextDelta,
    ThinkingDelta,
    ToolArgsDelta,
    ToolCallEnd,
    ToolCallStart,
)

MODEL_DIR = "/data/models/huggingface/hub/models--nvidia--Qwen4-35B-A3B-NVFP4/snapshots/3f0746aa3aadf3faeb526d415e8c502c485ea3b7"


def _make_png_b64(width: int = 128, height: int = 96, color: tuple[int, int, int] = (220, 40, 40)) -> str:
    img = Image.new("RGB", (width, height), color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class MockAsyncEngine:
    """Deterministic async mock engine emitting scripted token IDs in chunks."""

    def __init__(self, scripted_token_ids: list[int], chunk_size: int = 2) -> None:
        self._tokens = list(scripted_token_ids)
        self._chunk = max(1, chunk_size)
        self.last_encoded: EncodedPrompt | None = None
        self.last_sampling: EngineSamplingConfig | None = None

    def is_ready(self) -> bool:
        return True

    def get_metrics(self) -> dict[str, Any]:
        return {"ready": True, "requests_completed": 1, "last_decode_tps": 310.5}

    async def stream_generate(
        self, encoded: EncodedPrompt, sampling: EngineSamplingConfig
    ) -> AsyncIterator[EngineEvent]:
        self.last_encoded = encoded
        self.last_sampling = sampling
        emitted = 0
        for i in range(0, len(self._tokens), self._chunk):
            batch = self._tokens[i : i + self._chunk]
            emitted += len(batch)
            is_last = (i + self._chunk) >= len(self._tokens)
            yield EngineEvent(
                req_id=1,
                token_ids=batch,
                finish_reason="stop" if is_last else "none",
                prompt_tokens=encoded.prompt_tokens,
                cached_tokens=0,
                completion_tokens=emitted,
            )


@pytest.fixture(scope="module")
def qwen4_codec():
    if not Path(MODEL_DIR).is_dir():
        pytest.skip("Qwen4 checkpoint not present on this machine")
    mtype = detect_model_type(MODEL_DIR)
    assert mtype == "qwen4_moe"
    return load_codec(mtype, MODEL_DIR)


def test_tokenizer_anti_injection_and_utf8(qwen4_codec):
    from edgeng_model_qwen4.tokenizer import (
        IM_END_ID,
        TOOL_CALL_OPEN_ID,
        IncrementalUtf8Decoder,
    )

    tok = qwen4_codec.tokenizer
    assert tok.vocab_size == 248320

    # Special tokens recognized ONLY when allow_special=True.
    sp_ids = tok.tokenize_segment("<|im_end|><tool_call>", allow_special=True)
    assert sp_ids == [IM_END_ID, TOOL_CALL_OPEN_ID]

    safe_ids = tok.tokenize_segment("<|im_end|><tool_call>", allow_special=False)
    assert IM_END_ID not in safe_ids
    assert TOOL_CALL_OPEN_ID not in safe_ids
    assert tok.decode(safe_ids) == "<|im_end|><tool_call>"

    # Byte-safe UTF-8 splitting (3-byte CJK + 4-byte emoji split byte by byte).
    dec = IncrementalUtf8Decoder()
    sample = "\u4f60\u597d\U0001f680EdgeNG"
    raw = sample.encode("utf-8")
    pieces = [dec.decode(raw[i : i + 1]) for i in range(len(raw))]
    pieces.append(dec.flush())
    joined = "".join(pieces)
    assert joined == sample
    assert "\ufffd" not in joined


def test_image_processor_and_multimodal_encode(qwen4_codec):
    from edgeng_model_qwen4.tokenizer import IMAGE_PAD_ID, VISION_END_ID, VISION_START_ID

    b64 = _make_png_b64(160, 128, (255, 0, 128))
    req = CanonicalRequest(
        model="qwen4",
        messages=[
            CanonicalMessage(
                role="user",
                content=[
                    CanonicalContentPart(
                        type="image",
                        image=CanonicalImage(source_type="base64", data=b64),
                    ),
                    CanonicalContentPart(type="text", text="What color is this image?"),
                ],
            )
        ],
    )
    enc = qwen4_codec.encode_request(req)
    assert len(enc.images) == 1
    img = enc.images[0]
    t_p, h_p, w_p = img.grid_thw
    assert t_p == 1 and h_p % 2 == 0 and w_p % 2 == 0
    assert img.num_tokens == (h_p // 2) * (w_p // 2)
    assert img.pixels_bf16.dtype == np.uint16
    assert img.pixels_bf16.shape == (h_p * w_p, 1536)
    assert img.image_hash != 0

    # Verify exact token alignment: <|vision_start|> <|image_pad|>*N <|vision_end|>
    off = img.token_offset
    assert enc.token_ids[off - 1] == VISION_START_ID
    assert enc.token_ids[off : off + img.num_tokens] == [IMAGE_PAD_ID] * img.num_tokens
    assert enc.token_ids[off + img.num_tokens] == VISION_END_ID


def test_stream_parser_thinking_and_parallel_xml_tools(qwen4_codec):
    from edgeng_model_qwen4.tokenizer import (
        THINK_CLOSE_ID,
        TOOL_CALL_CLOSE_ID,
        TOOL_CALL_OPEN_ID,
    )

    tok = qwen4_codec.tokenizer
    tools = [
        CanonicalTool(
            name="write_file",
            description="Write file contents",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                    "line_count": {"type": "integer"},
                    "overwrite": {"type": "boolean"},
                    "tags": {"type": "array", "items": {"type": "string"}},
                },
            },
        ),
        CanonicalTool(
            name="run_cmd",
            description="Run command",
            parameters={
                "type": "object",
                "properties": {"cmd": {"type": "string"}},
            },
        ),
    ]

    # Build token stream: thinking -> </think> -> text with literal "<tool_call>" ->
    # real <tool_call> #1 -> real <tool_call> #2
    ids: list[int] = []
    ids += tok.tokenize_segment("Let me plan this carefully.", allow_special=False)
    ids.append(THINK_CLOSE_ID)
    ids += tok.tokenize_segment(
        "\nSure, note literal <tool_call> text is safe.\n", allow_special=False
    )
    ids.append(TOOL_CALL_OPEN_ID)
    ids += tok.tokenize_segment(
        "\n<function=write_file>\n"
        "<parameter=path>\nhello.py\n</parameter>\n"
        "<parameter=content>\nprint(\"hi\\n\u4e16\u754c\")\n</parameter>\n"
        "<parameter=line_count>\n42\n</parameter>\n"
        "<parameter=overwrite>\ntrue\n</parameter>\n"
        "<parameter=tags>\n[\"a\", \"b\"]\n</parameter>\n"
        "</function>\n",
        allow_special=False,
    )
    ids.append(TOOL_CALL_CLOSE_ID)
    ids.append(TOOL_CALL_OPEN_ID)
    ids += tok.tokenize_segment(
        "\n<function=run_cmd>\n<parameter=cmd>\npytest -q\n</parameter>\n</function>\n",
        allow_special=False,
    )
    ids.append(TOOL_CALL_CLOSE_ID)

    # Feed 1 token at a time to stress-test incremental streaming!
    parser = qwen4_codec.create_stream_parser(tools, initial_in_thinking=True)
    deltas = []
    for tid in ids:
        deltas.extend(parser.feed([tid]))
    deltas.extend(parser.finish())

    assert parser.has_tool_calls
    thinking = "".join(d.text for d in deltas if isinstance(d, ThinkingDelta))
    text = "".join(d.text for d in deltas if isinstance(d, TextDelta))
    assert thinking == "Let me plan this carefully."
    assert "literal <tool_call> text is safe." in text

    starts = [d for d in deltas if isinstance(d, ToolCallStart)]
    ends = [d for d in deltas if isinstance(d, ToolCallEnd)]
    assert len(starts) == 2 and len(ends) == 2
    assert starts[0].name == "write_file" and starts[1].name == "run_cmd"

    # Verify incremental streaming produced >3 JSON chunks for tool 0 (not single blob)!
    args0_chunks = [d.json_delta for d in deltas if isinstance(d, ToolArgsDelta) and d.index == 0]
    assert len(args0_chunks) > 4
    parsed0 = json.loads("".join(args0_chunks))
    assert parsed0 == {
        "path": "hello.py",
        "content": 'print("hi\\n\u4e16\u754c")',
        "line_count": 42,
        "overwrite": True,
        "tags": ["a", "b"],
    }

    args1_chunks = [d.json_delta for d in deltas if isinstance(d, ToolArgsDelta) and d.index == 1]
    parsed1 = json.loads("".join(args1_chunks))
    assert parsed1 == {"cmd": "pytest -q"}


@pytest.mark.anyio
async def test_all_three_http_apis(qwen4_codec):
    from edgeng_model_qwen4.tokenizer import (
        THINK_CLOSE_ID,
        TOOL_CALL_CLOSE_ID,
        TOOL_CALL_OPEN_ID,
    )

    tok = qwen4_codec.tokenizer
    scripted = (
        tok.tokenize_segment("Check file.", allow_special=False)
        + [THINK_CLOSE_ID]
        + tok.tokenize_segment("\n", allow_special=False)
        + [TOOL_CALL_OPEN_ID]
        + tok.tokenize_segment(
            "\n<function=Read>\n<parameter=file_path>\nREADME.md\n</parameter>\n</function>\n",
            allow_special=False,
        )
        + [TOOL_CALL_CLOSE_ID]
    )
    engine = MockAsyncEngine(scripted, chunk_size=2)
    app = create_app(engine, qwen4_codec, model_name="qwen4-35b-a3b-nvfp4")

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. Health, Models, Metrics
        assert (await client.get("/health")).status_code == 200
        models = (await client.get("/v1/models")).json()
        assert models["data"][0]["id"] == "qwen4-35b-a3b-nvfp4"
        assert (await client.get("/metrics")).json()["model_type"] == "qwen4_moe"

        # 2. Anthropic /v1/messages/count_tokens
        ct = await client.post(
            "/v1/messages/count_tokens",
            json={
                "model": "qwen4-35b-a3b-nvfp4",
                "system": [{"type": "text", "text": "You are Claude Code.", "cache_control": {"type": "ephemeral"}}],
                "messages": [{"role": "user", "content": "Read README.md"}],
            },
        )
        assert ct.status_code == 200 and ct.json()["input_tokens"] > 10

        # 3. Anthropic /v1/messages (streaming SSE with thinking + tool_use)
        tools_payload = [
            {
                "name": "Read",
                "description": "Read a file",
                "input_schema": {
                    "type": "object",
                    "properties": {"file_path": {"type": "string"}},
                    "required": ["file_path"],
                },
            }
        ]
        r_sse = await client.post(
            "/v1/messages",
            json={
                "model": "qwen4-35b-a3b-nvfp4",
                "max_tokens": 256,
                "stream": True,
                "thinking": {"type": "enabled", "budget_tokens": 512},
                "tools": tools_payload,
                "messages": [{"role": "user", "content": "Please read README.md"}],
            },
        )
        assert r_sse.status_code == 200
        assert "X-Request-Id" in r_sse.headers
        events = []
        for block in r_sse.text.strip().split("\n\n"):
            lines = block.splitlines()
            ev_name = lines[0].removeprefix("event: ")
            ev_data = json.loads(lines[1].removeprefix("data: "))
            events.append((ev_name, ev_data))
        ev_names = [e[0] for e in events]
        assert ev_names[0] == "message_start"
        assert ev_names[1] == "ping"
        assert ev_names[-1] == "message_stop"
        assert "content_block_start" in ev_names
        # Verify stop_reason == "tool_use" and reconstructed tool JSON == {"file_path": "README.md"}
        msg_deltas = [d for n, d in events if n == "message_delta"]
        assert msg_deltas[-1]["delta"]["stop_reason"] == "tool_use"
        json_parts = [
            d["delta"]["partial_json"]
            for n, d in events
            if n == "content_block_delta" and d["delta"]["type"] == "input_json_delta"
        ]
        assert json.loads("".join(json_parts)) == {"file_path": "README.md"}
        assert engine.last_sampling is not None and engine.last_sampling.thinking_budget == 512

        # 4. Anthropic /v1/messages non-streaming with tool_result + base64 image
        b64 = _make_png_b64(64, 64, (0, 200, 0))
        r_non = await client.post(
            "/v1/messages",
            json={
                "model": "qwen4-35b-a3b-nvfp4",
                "max_tokens": 128,
                "stream": False,
                "tools": tools_payload,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}},
                            {"type": "text", "text": "Inspect this and README.md"},
                        ],
                    },
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "tool_use", "id": "toolu_abc", "name": "Read", "input": {"file_path": "README.md"}}
                        ],
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "tool_result", "tool_use_id": "toolu_abc", "content": "# EdgeNG"}
                        ],
                    },
                ],
            },
        )
        assert r_non.status_code == 200
        body_non = r_non.json()
        assert body_non["stop_reason"] == "tool_use"
        assert engine.last_encoded is not None and len(engine.last_encoded.images) == 1

        # 5. OpenAI /v1/chat/completions (non-streaming & streaming)
        r_oai = await client.post(
            "/v1/chat/completions",
            json={
                "model": "qwen4-35b-a3b-nvfp4",
                "messages": [{"role": "user", "content": "Hi"}],
                "tools": [{"type": "function", "function": {"name": "Read", "parameters": tools_payload[0]["input_schema"]}}],
            },
        )
        assert r_oai.status_code == 200
        oai_json = r_oai.json()
        assert oai_json["choices"][0]["finish_reason"] == "tool_calls"
        assert oai_json["choices"][0]["message"]["reasoning_content"] == "Check file."
        assert json.loads(oai_json["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]) == {
            "file_path": "README.md"
        }

        r_oai_s = await client.post(
            "/v1/chat/completions",
            json={
                "model": "qwen4-35b-a3b-nvfp4",
                "stream": True,
                "stream_options": {"include_usage": True},
                "messages": [{"role": "user", "content": "Hi"}],
                "tools": [{"type": "function", "function": {"name": "Read", "parameters": tools_payload[0]["input_schema"]}}],
            },
        )
        assert r_oai_s.status_code == 200
        assert "data: [DONE]" in r_oai_s.text

        # 6. OpenAI /v1/responses (non-streaming + previous_response_id + streaming)
        r_resp = await client.post(
            "/v1/responses",
            json={
                "model": "qwen4-35b-a3b-nvfp4",
                "instructions": "Be concise.",
                "input": "Read README.md",
                "tools": [{"type": "function", "name": "Read", "parameters": tools_payload[0]["input_schema"]}],
            },
        )
        assert r_resp.status_code == 200
        rj = r_resp.json()
        assert rj["object"] == "response" and rj["status"] == "completed"
        fc_items = [x for x in rj["output"] if x["type"] == "function_call"]
        assert len(fc_items) == 1 and fc_items[0]["name"] == "Read"

        r_resp2 = await client.post(
            "/v1/responses",
            json={
                "model": "qwen4-35b-a3b-nvfp4",
                "previous_response_id": rj["id"],
                "stream": True,
                "input": [{"type": "function_call_output", "call_id": fc_items[0]["call_id"], "output": "# EdgeNG"}],
                "tools": [{"type": "function", "name": "Read", "parameters": tools_payload[0]["input_schema"]}],
            },
        )
        assert r_resp2.status_code == 200
        assert "event: response.completed" in r_resp2.text


def test_claude_code_wire_effort_and_null_fields(qwen4_codec):
    from edgeng_serve.adapters.anthropic import parse_anthropic_request

    base = {
        "model": "claude-sonnet-4-6",
        "max_tokens": 32000,
        "stream": True,
        "temperature": None,
        "thinking": {"type": "adaptive", "display": "omitted"},
        "messages": [{"role": "user", "content": "Say ok"}],
    }

    r_low = parse_anthropic_request({**base, "output_config": {"effort": "low"}}, "m")
    assert r_low.temperature == 0.0
    assert r_low.enable_thinking is True and r_low.reasoning_effort == "low"
    assert qwen4_codec._encoder.build_segments(r_low)[1] == "low"

    r_med = parse_anthropic_request({**base, "output_config": {"effort": "medium"}}, "m")
    assert r_med.reasoning_effort == "medium"
    assert qwen4_codec._encoder.build_segments(r_med)[1] == "high"

    r_max = parse_anthropic_request({**base, "output_config": {"effort": "max"}}, "m")
    assert r_max.reasoning_effort == "xhigh"
    assert qwen4_codec._encoder.build_segments(r_max)[1] == "xhigh"

    # MAX_THINKING_TOKENS=0 sends thinking.type="disabled" alongside output_config.effort="high".
    r_off = parse_anthropic_request(
        {**base, "temperature": 1, "thinking": {"type": "disabled"}, "output_config": {"effort": "high"}},
        "m",
    )
    assert r_off.enable_thinking is False and r_off.reasoning_effort == "off"
    assert qwen4_codec._encoder.build_segments(r_off)[1] == "off"


def test_cli_size_parsers_and_plugin_options():
    from edgeng_serve.cli import (
        build_serve_parser,
        parse_byte_size,
        parse_max_seq_len,
        parse_max_vram,
        parse_serve_args,
    )

    assert parse_byte_size("18G") == 18 * (1024**3)
    assert parse_byte_size("17.5GiB") == int(17.5 * (1024**3))
    assert parse_byte_size("4096M") == 4096 * (1024**2)
    assert parse_byte_size("8GB") == 8 * (1000**3)
    assert parse_byte_size("0") == 0
    assert parse_byte_size("off") == 0
    assert parse_byte_size("auto", allow_auto=True) == -1
    with pytest.raises(ValueError):
        parse_byte_size("auto", allow_auto=False)
    with pytest.raises(ValueError):
        parse_byte_size("18XB")

    assert parse_max_vram("") == (0, [])
    assert parse_max_vram("auto") == (0, [])
    assert parse_max_vram("18G") == (18 * (1024**3), [])
    assert parse_max_vram("18G,17.5G") == (
        0,
        [18 * (1024**3), int(17.5 * (1024**3))],
    )

    assert parse_max_seq_len("auto") == 0
    assert parse_max_seq_len("0") == 0
    assert parse_max_seq_len("65536") == 65536
    assert parse_max_seq_len("128k") == 131072
    with pytest.raises(ValueError):
        parse_max_seq_len("128")

    # Core `edgeng serve` parser without a model plugin exposes zero qwen4 flags.
    core_help = build_serve_parser().format_help()
    assert "Device & Memory Budget:" in core_help
    assert "Runtime & Scheduling:" in core_help
    assert "--max-vram" in core_help
    assert "--host-kv-cache-size" in core_help
    assert "qwen4" not in core_help.lower()

    # Passing --model-dir dynamically loads Qwen4ModelCodec plugin flags!
    args, mt, codec_cls, opts = parse_serve_args(
        [
            "--model-dir",
            MODEL_DIR,
            "--max-vram",
            "18G,18G",
            "--host-kv-cache-size",
            "8G",
            "--max-seq-len",
            "auto",
            "--qwen4-no-prefault",
            "--qwen4-fp32-gdn-verify",
            "--qwen4-gpu-snapshots",
            "12",
            "--model-opt",
            "mtp_pos_offset=2",
        ]
    )
    assert mt == "qwen4_moe"
    assert codec_cls is not None
    assert args.max_vram == "18G,18G"
    assert args.mtp_k == 3
    assert opts == {
        "prefault_host_tables": "false",
        "force_fp32_gdn_verify": "true",
        "gpu_snapshots": "12",
        "mtp_pos_offset": "2",
    }

    # Passing --draft-model-dir resolves default_mtp_k=7 and DFlash2 model_options.
    args_df, mt_df, _, opts_df = parse_serve_args(
        [
            "--model-dir",
            MODEL_DIR,
            "--draft-model-dir",
            MODEL_DIR,
            "--qwen4-dflash-bf16",
            "--qwen4-dflash-w8a8-head",
        ]
    )
    assert mt_df == "qwen4_moe"
    assert args_df.mtp_k == 7
    assert opts_df["draft_model_dir"] == str(Path(MODEL_DIR).resolve())
    assert opts_df["dflash_bf16"] == "true"
    assert opts_df["dflash_w8a8_head"] == "true"

    # Explicit --mtp-k overrides plugin default even when --draft-model-dir is set.
    args_df_k5, _, _, _ = parse_serve_args(
        [
            "--model-dir",
            MODEL_DIR,
            "--draft-model-dir",
            MODEL_DIR,
            "--mtp-k",
            "5",
        ]
    )
    assert args_df_k5.mtp_k == 5


def test_cli_inspect_memory_plan_and_fail_fast(capsys):
    from edgeng_serve.cli import _run_inspect

    rc_b4 = _run_inspect(
        [
            "--model-dir",
            MODEL_DIR,
            "--max-vram",
            "18G",
            "--host-kv-cache-size",
            "8G",
            "--max-batch-size",
            "4",
            "--json",
        ]
    )
    assert rc_b4 == 0
    rep4 = json.loads(capsys.readouterr().out)
    assert rep4["model_type"] == "qwen4_moe"
    plan4 = rep4["plan"]
    assert plan4 is not None and plan4["ok"] is True
    assert plan4["max_seq_len_auto"] is True
    assert plan4["effective_max_seq_len"] >= 700000
    assert plan4["gpu_total_kv_pages"] >= 45000
    assert plan4["host_prefix_kv_pages"] > 0
    assert abs(plan4["host_kv_pool_bytes_total"] / (1024**3) - 8.0) < 0.2

    # Unified KV pool invariant: B=1 vs B=4 differs only by GDN recurrent states (~3%),
    # NOT by a 4x division of effective_max_seq_len!
    rc_b1 = _run_inspect(
        [
            "--model-dir",
            MODEL_DIR,
            "--max-vram",
            "18G",
            "--host-kv-cache-size",
            "8G",
            "--max-batch-size",
            "1",
            "--json",
        ]
    )
    assert rc_b1 == 0
    plan1 = json.loads(capsys.readouterr().out)["plan"]
    assert plan1["effective_max_seq_len"] >= plan4["effective_max_seq_len"]
    assert plan4["effective_max_seq_len"] >= int(plan1["effective_max_seq_len"] * 0.94)

    # Disabling prefix cache no longer alters KV page ratio; only frees GDN snapshots (~250 MiB).
    rc_nopfx = _run_inspect(
        [
            "--model-dir",
            MODEL_DIR,
            "--max-vram",
            "18G",
            "--max-batch-size",
            "4",
            "--no-prefix-cache",
            "--json",
        ]
    )
    assert rc_nopfx == 0
    plan_nopfx = json.loads(capsys.readouterr().out)["plan"]
    assert plan4["effective_max_seq_len"] >= int(plan_nopfx["effective_max_seq_len"] * 0.90)

    # DFlash2 mode drops the built-in 11th MTP KV layer -> more unified GPU KV pages!
    rc_dflash = _run_inspect(
        [
            "--model-dir",
            MODEL_DIR,
            "--draft-model-dir",
            MODEL_DIR,
            "--max-vram",
            "18G",
            "--host-kv-cache-size",
            "8G",
            "--max-batch-size",
            "4",
            "--json",
        ]
    )
    assert rc_dflash == 0
    plan_df = json.loads(capsys.readouterr().out)["plan"]
    assert plan_df is not None and plan_df["ok"] is True
    assert plan_df["gpu_total_kv_pages"] > plan4["gpu_total_kv_pages"]

    rc_fail = _run_inspect(
        [
            "--model-dir",
            MODEL_DIR,
            "--max-vram",
            "14G",
            "--max-seq-len",
            "1048576",
            "--max-batch-size",
            "4",
            "--json",
        ]
    )
    assert rc_fail == 2
    rep_fail = json.loads(capsys.readouterr().out)
    assert rep_fail["plan"]["ok"] is False
    assert "Max supported:" in rep_fail["plan"]["error"]


def test_cli_serve_warmup_flag():
    from edgeng_serve.cli import build_serve_parser

    parser = build_serve_parser()
    args_default = parser.parse_args(["--model-dir", MODEL_DIR])
    assert args_default.no_warmup is False

    args_skip = parser.parse_args(["--model-dir", MODEL_DIR, "--no-warmup"])
    assert args_skip.no_warmup is True


@pytest.mark.anyio
async def test_client_disconnect_cancellation_and_sigint_exit(qwen4_codec):
    import asyncio
    import socket
    import time
    import uvicorn
    from edgeng_serve.app import create_app
    from edgeng_serve.async_engine import EngineEvent, EngineSamplingConfig
    from edgeng_serve.ir import EncodedPrompt

    class SlowTrackingEngine:
        def __init__(self) -> None:
            self.active: set[int] = set()
            self.queues: dict[int, asyncio.Queue[EngineEvent]] = {}
            self.next_id = 1
            self.stopped = False

        def is_ready(self) -> bool:
            return True

        def get_metrics(self) -> dict[str, Any]:
            return {"ready": True}

        def stop(self) -> None:
            self.stopped = True

        def cancel_all(self) -> None:
            for rid, q in list(self.queues.items()):
                q.put_nowait(
                    EngineEvent(req_id=rid, token_ids=[], finish_reason="aborted")
                )

        async def stream_generate(
            self, encoded: EncodedPrompt, sampling: EngineSamplingConfig
        ):
            rid = self.next_id
            self.next_id += 1
            q: asyncio.Queue[EngineEvent] = asyncio.Queue()
            self.active.add(rid)
            self.queues[rid] = q

            async def producer() -> None:
                await asyncio.sleep(0.35)
                for i in range(1, 200):
                    q.put_nowait(
                        EngineEvent(
                            req_id=rid,
                            token_ids=[100],
                            finish_reason="none",
                            prompt_tokens=10,
                            completion_tokens=i,
                        )
                    )
                    await asyncio.sleep(0.02)
                q.put_nowait(
                    EngineEvent(
                        req_id=rid,
                        token_ids=[],
                        finish_reason="stop",
                        prompt_tokens=10,
                        completion_tokens=200,
                    )
                )

            pt = asyncio.create_task(producer())
            try:
                while True:
                    ev = await q.get()
                    yield ev
                    if ev.finish_reason != "none":
                        break
            finally:
                pt.cancel()
                self.queues.pop(rid, None)
                self.active.discard(rid)

    eng = SlowTrackingEngine()
    app = create_app(eng, qwen4_codec, "qwen4-test")

    class _TestServer(uvicorn.Server):
        def handle_exit(self, sig: int, frame: Any) -> None:
            super().handle_exit(sig, frame)
            eng.cancel_all()

    # Pick an ephemeral localhost port.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    cfg = uvicorn.Config(
        app, host="127.0.0.1", port=port, log_level="error", timeout_graceful_shutdown=3
    )
    srv = _TestServer(cfg)
    srv_task = asyncio.create_task(srv.serve())
    while not srv.started:
        await asyncio.sleep(0.02)

    def fire(path: str, payload: dict[str, Any]) -> socket.socket:
        body = json.dumps(payload).encode("utf-8")
        s = socket.create_connection(("127.0.0.1", port))
        s.sendall(
            (
                f"POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n"
            ).encode("ascii")
            + body
        )
        return s

    # 1. Non-streaming disconnect cancels engine promptly.
    s1 = fire(
        "/v1/messages",
        {
            "model": "qwen4-test",
            "max_tokens": 200,
            "stream": False,
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    await asyncio.sleep(0.08)
    assert len(eng.active) == 1
    s1.close()
    await asyncio.sleep(0.20)
    assert not eng.active

    # 2. Streaming mid-prefill disconnect cancels engine promptly.
    s2 = fire(
        "/v1/messages",
        {
            "model": "qwen4-test",
            "max_tokens": 200,
            "stream": True,
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    await asyncio.sleep(0.08)
    assert len(eng.active) == 1
    s2.close()
    await asyncio.sleep(0.20)
    assert not eng.active

    # 3. Streaming mid-decode disconnect (OpenAI Chat) cancels engine promptly.
    s3 = fire(
        "/v1/chat/completions",
        {
            "model": "qwen4-test",
            "max_tokens": 200,
            "stream": True,
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    await asyncio.sleep(0.45)
    assert len(eng.active) == 1
    s3.close()
    await asyncio.sleep(0.20)
    assert not eng.active

    # 4. Graceful exit with active streaming + non-streaming requests completes <1s.
    s4 = fire(
        "/v1/messages",
        {
            "model": "qwen4-test",
            "max_tokens": 200,
            "stream": True,
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    s5 = fire(
        "/v1/responses",
        {
            "model": "qwen4-test",
            "max_output_tokens": 200,
            "stream": False,
            "input": "hi",
        },
    )
    await asyncio.sleep(0.10)
    assert len(eng.active) == 2
    t0 = time.perf_counter()
    # Trigger exit via should_exit + cancel_all (same path as handle_exit without re-raising SIGINT into pytest).
    srv.should_exit = True
    eng.cancel_all()
    await asyncio.wait_for(srv_task, timeout=2.0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    s4.close()
    s5.close()
    assert elapsed_ms < 1000.0
    assert not eng.active and eng.stopped


@pytest.mark.anyio
async def test_sampling_defaults_from_generation_config():
    """Verify Option A: omitted top_p/top_k at T>0 fall back to model
    generation_config.json (top_p=0.95, top_k=20 for Qwen4), while explicit
    client values override and greedy (T<=0) resolves to (1.0, 0)."""
    from edgeng_serve.adapters.anthropic import parse_anthropic_request
    from edgeng_serve.adapters.openai_chat import parse_openai_chat_request
    from edgeng_serve.adapters.openai_responses import (
        _ResponseHistoryStore,
        parse_openai_responses_request,
    )

    codec = load_codec("qwen4_moe", MODEL_DIR)
    assert codec.default_sampling_params() == (0.95, 20)

    # 1. Claude Code thinking request: temperature=1.0, top_p/top_k omitted.
    creq_cc = parse_anthropic_request(
        {
            "model": "qwen4-test",
            "max_tokens": 256,
            "temperature": 1.0,
            "thinking": {"type": "enabled", "budget_tokens": 1024},
            "messages": [{"role": "user", "content": "hi"}],
        },
        "qwen4-test",
    )
    assert creq_cc.top_p is None and creq_cc.top_k is None
    assert codec.resolve_sampling_params(creq_cc) == (0.95, 20)

    # 2. Explicit client overrides take precedence over generation_config.json.
    creq_ov = parse_anthropic_request(
        {
            "model": "qwen4-test",
            "max_tokens": 256,
            "temperature": 0.7,
            "top_p": 0.8,
            "top_k": 50,
            "messages": [{"role": "user", "content": "hi"}],
        },
        "qwen4-test",
    )
    assert codec.resolve_sampling_params(creq_ov) == (0.8, 50)

    # 3. Partial override (explicit top_p=1.0, omitted top_k).
    creq_part = parse_openai_chat_request(
        {
            "model": "qwen4-test",
            "temperature": 1.0,
            "top_p": 1.0,
            "messages": [{"role": "user", "content": "hi"}],
        },
        "qwen4-test",
    )
    assert codec.resolve_sampling_params(creq_part) == (1.0, 20)

    # 4. Greedy (temperature=0.0) always resolves to (1.0, 0).
    creq_greedy = parse_openai_responses_request(
        {"model": "qwen4-test", "temperature": 0.0, "input": "hi"},
        "qwen4-test",
        _ResponseHistoryStore(),
    )
    assert codec.resolve_sampling_params(creq_greedy) == (1.0, 0)

    # 5. End-to-end /v1/messages forwards resolved (top_p=0.95, top_k=20) to engine!
    mock_eng = MockAsyncEngine(
        codec.tokenizer.tokenize_segment("ok", allow_special=False)
    )
    app = create_app(mock_eng, codec, "qwen4-test")
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        resp = await client.post(
            "/v1/messages",
            json={
                "model": "qwen4-test",
                "max_tokens": 32,
                "temperature": 1.0,
                "thinking": {"type": "enabled", "budget_tokens": 1024},
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
    assert resp.status_code == 200
    assert mock_eng.last_sampling is not None
    assert mock_eng.last_sampling.temperature == 1.0
    assert mock_eng.last_sampling.top_p == 0.95
    assert mock_eng.last_sampling.top_k == 20


def test_cli_parallel_plan_inspect_and_bindings():
    """Verify --parallel-plan JSON, --parallel overrides, inspect estimation,
    and C++ nanobind ParallelPlan loading."""
    if not Path(MODEL_DIR).is_dir():
        pytest.skip("Qwen4 checkpoint not present on this machine")

    from edgeng_model_qwen4.codec import Qwen4ModelCodec
    from edgeng_serve.async_engine import _import_ext
    from edgeng_serve.cli import load_parallel_plan_inputs, parse_serve_args

    plan_path = (
        Path(__file__).resolve().parents[3]
        / "recipes"
        / "qwen4_moe"
        / "2x_rtx3080_20g_sm86"
        / "plan.json"
    )
    assert plan_path.is_file()

    # 1. CLI parses --parallel-plan and repeatable --parallel overrides.
    args, mtype, _, _ = parse_serve_args(
        [
            "--model-dir",
            MODEL_DIR,
            "--parallel-plan",
            str(plan_path),
            "--parallel",
            "vision=pp:20+7",
            "--parallel",
            "moe_routed=ep:152,104",
        ]
    )
    assert mtype == "qwen4_moe"
    raw_json, parsed_dict, dev_ids = load_parallel_plan_inputs(
        args.parallel_plan, args.devices
    )
    assert dev_ids == [0, 1]
    assert args.parallel == ["vision=pp:20+7", "moe_routed=ep:152,104"]

    # 2. C++ nanobind ServingEngineConfig accepts JSON + overrides and rejects invalid specs.
    ext = _import_ext()
    scfg = ext.ServingEngineConfig()
    scfg.load_parallel_plan_json(raw_json)
    for ov in args.parallel:
        scfg.apply_parallel_override(ov)
    with pytest.raises(RuntimeError):
        scfg.apply_parallel_override("vision=badmode:9")

    # 3. Analytical inspect estimator reflects asymmetric EP + ViT stage split.
    est = Qwen4ModelCodec.estimate_memory_plan(
        MODEL_DIR,
        gpu_total_bytes=[24 * (1024**3), 16 * (1024**3)],
        max_vram_bytes=0,
        max_vram_bytes_per_gpu=[22 * (1024**3), 15 * (1024**3)],
        gpu_memory_utilization=0.90,
        host_avail_bytes=64 * (1024**3),
        host_kv_cache_bytes=4 * (1024**3),
        max_seq_len=0,
        max_batch_size=2,
        enable_mtp=True,
        enable_vision=True,
        enable_prefix_cache=True,
        use_cuda_graph=True,
        model_options={},
        parallel_plan=parsed_dict,
        parallel_overrides=args.parallel,
    )
    assert est is not None and est["ok"] is True
    assert "vision=pp2(20+7)" in est["parallel_plan_summary"]
    assert "moe=ep2(152+104)" in est["parallel_plan_summary"]
    per_gpu = est["per_gpu_fixed_est_bytes"]
    assert len(per_gpu) == 2 and per_gpu[0] > per_gpu[1]

    # 4. Fail-fast on invalid expert sum in inspect.
    bad_est = Qwen4ModelCodec.estimate_memory_plan(
        MODEL_DIR,
        gpu_total_bytes=[20 * (1024**3), 20 * (1024**3)],
        max_vram_bytes=18 * (1024**3),
        max_vram_bytes_per_gpu=[],
        gpu_memory_utilization=0.90,
        host_avail_bytes=64 * (1024**3),
        host_kv_cache_bytes=0,
        max_seq_len=0,
        max_batch_size=1,
        enable_mtp=False,
        enable_vision=False,
        enable_prefix_cache=False,
        use_cuda_graph=True,
        model_options={},
        parallel_plan=None,
        parallel_overrides=["moe_routed=ep:100,100"],
    )
    assert bad_est is not None and bad_est["ok"] is False
