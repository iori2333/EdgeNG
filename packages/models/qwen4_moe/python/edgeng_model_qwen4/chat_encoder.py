"""Qwen4 chat protocol encoder with anti-injection segments and multimodal expansion."""

from __future__ import annotations

import json
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

from edgeng_model_qwen4.image_processor import Qwen4ImageProcessor
from edgeng_model_qwen4.tokenizer import (
    ENDOFTEXT_ID,
    IM_END_ID,
    IMAGE_PAD_ID,
    Qwen4Tokenizer,
)
from edgeng_serve.ir import (
    CanonicalContentPart,
    CanonicalImage,
    CanonicalMessage,
    CanonicalRequest,
    CanonicalTool,
    CanonicalToolCall,
    EncodedPrompt,
    PreprocessedImage,
)

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
TOOL_CALL_O = "<tool_call>"
TOOL_CALL_C = "</tool_call>"
THINK_O = "<think>"
THINK_C = "</think>"
VISION_START = "<|vision_start|>"
VISION_END = "<|vision_end|>"
IMAGE_PAD = "<|image_pad|>"

SUPPORTED_EFFORTS = ("xhigh", "high", "low", "off")


@dataclass
class EncodeSegment:
    text: str
    allow_special: bool
    image: CanonicalImage | None = None


def normalize_reasoning_effort(
    enable_thinking: bool | None,
    reasoning_effort: str | None,
) -> str:
    if enable_thinking is False:
        return "off"
    if reasoning_effort == "medium":
        return "high"
    if reasoning_effort in SUPPORTED_EFFORTS:
        return reasoning_effort
    return "high"


def _as_text(val: Any) -> str:
    if isinstance(val, str):
        return val
    return json.dumps(val, ensure_ascii=False)


def _normalize_arguments(arguments: Any) -> list[tuple[str, Any]]:
    if arguments is None:
        return []
    if isinstance(arguments, str):
        s = arguments.strip()
        if not s:
            return []
        try:
            parsed = json.loads(s)
            if isinstance(parsed, dict):
                return list(parsed.items())
        except json.JSONDecodeError:
            return [("", arguments)]
        return [("", parsed)]
    if isinstance(arguments, dict):
        return list(arguments.items())
    return [("", arguments)]


def _reorder_tool_results(messages: list[CanonicalMessage]) -> list[CanonicalMessage]:
    """Reorder consecutive tool turns to match the preceding assistant's tool_calls order."""
    out: list[CanonicalMessage] = []
    id_pos: dict[str, int] = {}
    i, n = 0, len(messages)
    while i < n:
        m = messages[i]
        if m.role == "assistant":
            id_pos = {tc.id: idx for idx, tc in enumerate(m.tool_calls)}
            out.append(m)
            i += 1
            continue
        if m.role != "tool":
            out.append(m)
            i += 1
            continue
        run: list[tuple[int | None, int, CanonicalMessage]] = []
        unresolved = False
        off = 0
        while i < n and messages[i].role == "tool":
            tm = messages[i]
            pos = id_pos.get(tm.tool_call_id or "")
            if pos is None:
                unresolved = True
            run.append((pos, off, tm))
            off += 1
            i += 1
        if unresolved:
            out.extend(item[2] for item in run)
        else:
            run.sort(key=lambda item: (item[0] if item[0] is not None else 0, item[1]))
            out.extend(item[2] for item in run)
    return out


class Qwen4ChatEncoder:
    """Renders CanonicalRequest into Qwen4 token IDs + aligned PreprocessedImages."""

    def __init__(
        self,
        tokenizer: Qwen4Tokenizer,
        image_processor: Qwen4ImageProcessor | None = None,
        seg_cache_entries: int = 256,
    ) -> None:
        self.tok = tokenizer
        self.img_proc = image_processor
        self._seg_cache_max = seg_cache_entries
        self._seg_cache: OrderedDict[tuple[str, bool], list[int]] = OrderedDict()

    def _tokenize_cached(self, text: str, allow_special: bool) -> list[int]:
        if len(text) < 256:
            return self.tok.tokenize_segment(text, allow_special=allow_special)
        key = (text, allow_special)
        hit = self._seg_cache.get(key)
        if hit is not None:
            self._seg_cache.move_to_end(key)
            return hit
        ids = self.tok.tokenize_segment(text, allow_special=allow_special)
        self._seg_cache[key] = ids
        if len(self._seg_cache) > self._seg_cache_max:
            self._seg_cache.popitem(last=False)
        return ids

    def _sp(self, segs: list[EncodeSegment], text: str) -> None:
        if text:
            segs.append(EncodeSegment(text=text, allow_special=True))

    def _dt(self, segs: list[EncodeSegment], text: str) -> None:
        if text:
            segs.append(EncodeSegment(text=text, allow_special=False))

    def _render_parts(
        self, segs: list[EncodeSegment], parts: list[CanonicalContentPart]
    ) -> None:
        for p in parts:
            if p.type == "text":
                self._dt(segs, p.text)
            elif p.type == "image" and p.image is not None:
                self._sp(segs, VISION_START)
                segs.append(EncodeSegment(text=IMAGE_PAD, allow_special=True, image=p.image))
                self._sp(segs, VISION_END)

    def _render_tools_block(
        self,
        segs: list[EncodeSegment],
        tools: list[CanonicalTool],
        tool_choice: str | dict[str, Any] | None,
    ) -> None:
        self._sp(
            segs,
            "# Tools\n\n"
            "You may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n"
            "<tools>\n",
        )
        for t in tools:
            schema_obj = {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                },
            }
            self._dt(segs, json.dumps(schema_obj, ensure_ascii=False))
            self._sp(segs, "\n")
        self._sp(
            segs,
            "</tools>\n\nIf you choose to call a function, use exactly this format:\n",
        )
        self._sp(segs, f"{TOOL_CALL_O}\n")
        self._dt(
            segs,
            "<function={function-name}>\n"
            "<parameter={parameter-name}>\n"
            "{parameter-value}\n"
            "</parameter>\n"
            "</function>\n",
        )
        self._sp(segs, TOOL_CALL_C)

        # Optional tool_choice enforcement hint.
        if tool_choice == "required" or (
            isinstance(tool_choice, dict) and tool_choice.get("type") == "any"
        ):
            self._sp(segs, "\n\nYou must call at least one of the provided functions.")
        elif isinstance(tool_choice, dict):
            forced_name = ""
            if tool_choice.get("type") == "tool":
                forced_name = str(tool_choice.get("name", ""))
            elif tool_choice.get("type") == "function":
                fn = tool_choice.get("function") or {}
                forced_name = str(fn.get("name", ""))
            if forced_name:
                self._sp(segs, "\n\nYou must call the function ")
                self._dt(segs, forced_name)
                self._sp(segs, ".")

    def _render_tool_call(self, segs: list[EncodeSegment], tc: CanonicalToolCall) -> None:
        pairs = _normalize_arguments(tc.arguments)
        body = [f"<function={tc.name}>\n"]
        for k, v in pairs:
            body.append(f"<parameter={_as_text(k)}>\n{_as_text(v)}\n</parameter>\n")
        body.append("</function>\n")
        self._sp(segs, f"{TOOL_CALL_O}\n")
        self._dt(segs, "".join(body))
        self._sp(segs, TOOL_CALL_C)

    def build_segments(self, req: CanonicalRequest) -> tuple[list[EncodeSegment], str]:
        effort = normalize_reasoning_effort(req.enable_thinking, req.reasoning_effort)
        msgs = list(req.messages)

        # Respect preserve_thinking=False: drop reasoning before the last user turn.
        if not req.preserve_thinking:
            last_user = next(
                (i for i in range(len(msgs) - 1, -1, -1) if msgs[i].role == "user"),
                -1,
            )
            msgs = [
                CanonicalMessage(
                    role=m.role,
                    content=m.content,
                    reasoning_content=(None if idx < last_user and m.role == "assistant" else m.reasoning_content),
                    tool_calls=m.tool_calls,
                    tool_call_id=m.tool_call_id,
                    name=m.name,
                )
                for idx, m in enumerate(msgs)
            ]

        msgs = _reorder_tool_results(msgs)

        # Prepend official Qwen4 reasoning effort system turn (matches encoding_qwen4.py).
        effort_msg = CanonicalMessage(
            role="system",
            content=[
                CanonicalContentPart(
                    type="text", text=f"Reasoning effort is set to {effort}."
                )
            ],
        )
        msgs.insert(0, effort_msg)

        # Determine active tools (hide tools if tool_choice == "none" / {"type": "none"}).
        tc_none = req.tool_choice == "none" or (
            isinstance(req.tool_choice, dict) and req.tool_choice.get("type") == "none"
        )
        active_tools = [] if tc_none else list(req.tools)

        segs: list[EncodeSegment] = []
        for idx, m in enumerate(msgs):
            if m.role == "system":
                self._sp(segs, f"{IM_START}system\n")
                content_segs: list[EncodeSegment] = []
                self._render_parts(content_segs, m.content)
                segs.extend(content_segs)
                if active_tools and idx == 0:
                    if any(s.text for s in content_segs):
                        self._sp(segs, "\n\n")
                    self._render_tools_block(segs, active_tools, req.tool_choice)
                self._sp(segs, f"{IM_END}\n")
            elif m.role == "user":
                self._sp(segs, f"{IM_START}user\n")
                self._render_parts(segs, m.content)
                self._sp(segs, f"{IM_END}\n")
            elif m.role == "tool":
                self._sp(segs, f"{IM_START}tool\n")
                self._render_parts(segs, m.content)
                self._sp(segs, f"\n{IM_END}\n")
            elif m.role == "assistant":
                self._sp(segs, f"{IM_START}assistant\n")
                reasoning_txt = (m.reasoning_content or "").strip()
                self._sp(segs, THINK_O)
                self._dt(segs, reasoning_txt)
                self._sp(segs, THINK_C)

                content_segs = []
                self._render_parts(content_segs, m.content)
                for s in content_segs:
                    if not s.text:
                        continue
                    if s.allow_special:
                        break
                    s.text = s.text.lstrip()
                    if s.text:
                        break
                for s in reversed(content_segs):
                    if not s.text:
                        continue
                    if s.allow_special:
                        break
                    s.text = s.text.rstrip()
                    if s.text:
                        break
                segs.extend(content_segs)

                for tc in m.tool_calls:
                    self._render_tool_call(segs, tc)
                self._sp(segs, f"{IM_END}\n")

        # Generation prompt: `<|im_start|>assistant\n<think>` (or `<think></think>` if off).
        self._sp(segs, f"{IM_START}assistant\n{THINK_O}")
        if effort == "off":
            self._sp(segs, THINK_C)
        return segs, effort

    def encode(self, req: CanonicalRequest) -> EncodedPrompt:
        segs, effort = self.build_segments(req)
        token_ids: list[int] = []
        images: list[PreprocessedImage] = []

        for seg in segs:
            if seg.image is not None:
                if self.img_proc is None:
                    raise RuntimeError("Image input supplied but Qwen4ImageProcessor is unavailable")
                pixels_bf16, grid_thw, num_llm_tokens, img_hash = self.img_proc.preprocess(
                    seg.image
                )
                offset = len(token_ids)
                token_ids.extend([IMAGE_PAD_ID] * num_llm_tokens)
                images.append(
                    PreprocessedImage(
                        image_hash=img_hash,
                        grid_thw=grid_thw,
                        token_offset=offset,
                        num_tokens=num_llm_tokens,
                        pixels_bf16=pixels_bf16,
                    )
                )
            else:
                token_ids.extend(self._tokenize_cached(seg.text, seg.allow_special))

        return EncodedPrompt(
            token_ids=token_ids,
            images=images,
            stop_token_ids=[IM_END_ID, ENDOFTEXT_ID],
            initial_in_thinking=(effort != "off"),
        )
