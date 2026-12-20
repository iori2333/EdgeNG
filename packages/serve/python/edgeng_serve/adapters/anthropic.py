"""Anthropic Messages API adapter (/v1/messages & /v1/messages/count_tokens).

Designed for first-class Claude Code harness compatibility:
  - System blocks with cache_control
  - Extended thinking (`thinking: {type, budget_tokens}`) -> thinking_delta + signature_delta
  - Tool definitions (`input_schema`), `tool_choice`, `tool_use` / `tool_result` (text + image)
  - Base64 and URL image content blocks
  - Exact Anthropic SSE event sequence & stop_reason mapping
"""

from __future__ import annotations

import hashlib
import json
import uuid
from typing import Any, AsyncIterator

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse

from edgeng_serve.async_engine import AsyncEngineProtocol
from edgeng_serve.codec_base import BaseModelCodec
from edgeng_serve.ir import (
    CanonicalContentPart,
    CanonicalImage,
    CanonicalMessage,
    CanonicalRequest,
    CanonicalTool,
    CanonicalToolCall,
    FinishDelta,
    TextDelta,
    ThinkingDelta,
    ToolArgsDelta,
    ToolCallEnd,
    ToolCallStart,
)
from edgeng_serve.runner import run_canonical_stream


def _anthropic_error(status_code: int, err_type: str, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"type": "error", "error": {"type": err_type, "message": message}},
    )


def _extract_image_part(block: dict[str, Any]) -> CanonicalContentPart:
    src = block.get("source") or {}
    stype = src.get("type", "base64")
    if stype == "base64":
        return CanonicalContentPart(
            type="image",
            image=CanonicalImage(
                source_type="base64",
                data=str(src.get("data", "")),
                media_type=str(src.get("media_type", "image/png")),
            ),
        )
    if stype == "url":
        return CanonicalContentPart(
            type="image",
            image=CanonicalImage(
                source_type="url",
                data=str(src.get("url", "")),
                media_type=str(src.get("media_type", "image/png")),
            ),
        )
    raise ValueError(f"Unsupported Anthropic image source type: {stype!r}")


def _extract_text_and_images(content: Any) -> list[CanonicalContentPart]:
    if content is None:
        return []
    if isinstance(content, str):
        return [CanonicalContentPart(type="text", text=content)] if content else []
    parts: list[CanonicalContentPart] = []
    if isinstance(content, list):
        for blk in content:
            if isinstance(blk, str):
                parts.append(CanonicalContentPart(type="text", text=blk))
            elif isinstance(blk, dict):
                btype = blk.get("type")
                if btype == "text":
                    parts.append(CanonicalContentPart(type="text", text=str(blk.get("text", ""))))
                elif btype == "image":
                    parts.append(_extract_image_part(blk))
    return parts


def parse_anthropic_request(body: dict[str, Any], default_model: str) -> CanonicalRequest:
    """Convert an Anthropic `/v1/messages` JSON payload into CanonicalRequest."""
    messages: list[CanonicalMessage] = []

    # 1. System prompt (str or list of text blocks with optional cache_control).
    sys_raw = body.get("system")
    if isinstance(sys_raw, str) and sys_raw:
        messages.append(
            CanonicalMessage(
                role="system",
                content=[CanonicalContentPart(type="text", text=sys_raw)],
            )
        )
    elif isinstance(sys_raw, list):
        sys_texts = [
            str(b.get("text", ""))
            for b in sys_raw
            if isinstance(b, dict) and b.get("type") == "text"
        ]
        joined = "\n\n".join(t for t in sys_texts if t)
        if joined:
            messages.append(
                CanonicalMessage(
                    role="system",
                    content=[CanonicalContentPart(type="text", text=joined)],
                )
            )

    # 2. Conversation messages (split user tool_result blocks into canonical tool turns).
    for m in body.get("messages") or []:
        role = m.get("role", "user")
        content = m.get("content")
        if role == "assistant":
            text_parts: list[CanonicalContentPart] = []
            reasoning_parts: list[str] = []
            tool_calls: list[CanonicalToolCall] = []
            if isinstance(content, str):
                if content:
                    text_parts.append(CanonicalContentPart(type="text", text=content))
            elif isinstance(content, list):
                for blk in content:
                    if not isinstance(blk, dict):
                        continue
                    btype = blk.get("type")
                    if btype == "thinking":
                        reasoning_parts.append(str(blk.get("thinking", "")))
                    elif btype == "text":
                        text_parts.append(
                            CanonicalContentPart(type="text", text=str(blk.get("text", "")))
                        )
                    elif btype == "tool_use":
                        tool_calls.append(
                            CanonicalToolCall(
                                id=str(blk.get("id", f"toolu_{uuid.uuid4().hex[:16]}")),
                                name=str(blk.get("name", "")),
                                arguments=blk.get("input") or {},
                            )
                        )
            messages.append(
                CanonicalMessage(
                    role="assistant",
                    content=text_parts,
                    reasoning_content="".join(reasoning_parts) if reasoning_parts else None,
                    tool_calls=tool_calls,
                )
            )
        elif role == "user":
            if isinstance(content, str):
                messages.append(
                    CanonicalMessage(
                        role="user",
                        content=[CanonicalContentPart(type="text", text=content)],
                    )
                )
            elif isinstance(content, list):
                # Anthropic places tool_result blocks inside role="user" messages.
                # Emit tool_result blocks as canonical role="tool" turns first,
                # followed by any remaining user text/image parts!
                tool_msgs: list[CanonicalMessage] = []
                user_parts: list[CanonicalContentPart] = []
                for blk in content:
                    if isinstance(blk, str):
                        user_parts.append(CanonicalContentPart(type="text", text=blk))
                        continue
                    if not isinstance(blk, dict):
                        continue
                    btype = blk.get("type")
                    if btype == "tool_result":
                        tr_content = blk.get("content")
                        tr_parts = _extract_text_and_images(tr_content)
                        if blk.get("is_error"):
                            tr_parts.insert(
                                0, CanonicalContentPart(type="text", text="[Tool Error]\n")
                            )
                        if not tr_parts:
                            tr_parts.append(CanonicalContentPart(type="text", text=""))
                        tool_msgs.append(
                            CanonicalMessage(
                                role="tool",
                                content=tr_parts,
                                tool_call_id=str(blk.get("tool_use_id", "")),
                            )
                        )
                    elif btype == "text":
                        user_parts.append(
                            CanonicalContentPart(type="text", text=str(blk.get("text", "")))
                        )
                    elif btype == "image":
                        user_parts.append(_extract_image_part(blk))
                messages.extend(tool_msgs)
                if user_parts:
                    messages.append(CanonicalMessage(role="user", content=user_parts))
        else:
            messages.append(
                CanonicalMessage(role="user", content=_extract_text_and_images(content))
            )

    # 3. Tools (`input_schema` -> `parameters`).
    tools: list[CanonicalTool] = []
    for t in body.get("tools") or []:
        if not isinstance(t, dict) or not t.get("name"):
            continue
        tools.append(
            CanonicalTool(
                name=str(t["name"]),
                description=str(t.get("description", "")),
                parameters=dict(t.get("input_schema") or {"type": "object", "properties": {}}),
            )
        )

    # 4. Thinking configuration.
    enable_thinking: bool | None = None
    reasoning_effort: Any = None
    thinking_budget = 0
    thinking_cfg = body.get("thinking")
    if isinstance(thinking_cfg, dict):
        ttype = str(thinking_cfg.get("type", "enabled")).lower()
        if ttype == "disabled":
            enable_thinking = False
            reasoning_effort = "off"
        else:
            enable_thinking = True
            thinking_budget = int(thinking_cfg.get("budget_tokens") or 0)
            if thinking_budget > 0 and thinking_budget <= 1024:
                reasoning_effort = "low"
            else:
                reasoning_effort = "high"

    # Optional explicit effort override (e.g., output_config.effort).
    out_cfg = body.get("output_config")
    if isinstance(out_cfg, dict) and out_cfg.get("effort") in ("low", "high", "xhigh", "off"):
        reasoning_effort = out_cfg["effort"]
        if reasoning_effort == "off":
            enable_thinking = False

    return CanonicalRequest(
        model=str(body.get("model") or default_model),
        messages=messages,
        tools=tools,
        tool_choice=body.get("tool_choice"),
        stream=bool(body.get("stream", False)),
        temperature=float(body.get("temperature", 0.0)),
        top_p=float(body.get("top_p", 1.0)),
        top_k=int(body.get("top_k", 0)),
        max_tokens=int(body.get("max_tokens", 2048)),
        enable_thinking=enable_thinking,
        reasoning_effort=reasoning_effort,
        thinking_budget=thinking_budget,
        stop_sequences=[str(s) for s in (body.get("stop_sequences") or [])],
    )


def _map_stop_reason(reason: str) -> str:
    if reason == "tool_use":
        return "tool_use"
    if reason == "length":
        return "max_tokens"
    if reason == "stop_sequence":
        return "stop_sequence"
    return "end_turn"


def _sse(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def create_anthropic_router(
    engine: AsyncEngineProtocol,
    codec: BaseModelCodec,
    default_model: str,
) -> APIRouter:
    router = APIRouter()

    @router.post("/v1/messages/count_tokens")
    async def count_tokens(request: Request) -> JSONResponse:
        try:
            body = await request.json()
            creq = parse_anthropic_request(body, default_model)
            n_tokens = codec.count_tokens(creq)
            return JSONResponse({"input_tokens": n_tokens})
        except Exception as exc:
            return _anthropic_error(400, "invalid_request_error", str(exc))

    @router.post("/v1/messages")
    async def create_message(request: Request):
        try:
            body = await request.json()
            creq = parse_anthropic_request(body, default_model)
            encoded_prompt = codec.encode_request(creq)
        except Exception as exc:
            return _anthropic_error(400, "invalid_request_error", str(exc))

        msg_id = f"msg_{uuid.uuid4().hex[:24]}"
        req_id_hdr = f"req_{uuid.uuid4().hex[:20]}"

        if not creq.stream:
            thinking_buf: list[str] = []
            text_buf: list[str] = []
            tool_calls: dict[int, dict[str, Any]] = {}
            finish: FinishDelta | None = None

            async for delta in run_canonical_stream(
                engine, codec, creq, pre_encoded=encoded_prompt
            ):
                if isinstance(delta, ThinkingDelta):
                    thinking_buf.append(delta.text)
                elif isinstance(delta, TextDelta):
                    text_buf.append(delta.text)
                elif isinstance(delta, ToolCallStart):
                    tool_calls[delta.index] = {
                        "id": delta.call_id,
                        "name": delta.name,
                        "args": [],
                    }
                elif isinstance(delta, ToolArgsDelta):
                    if delta.index in tool_calls:
                        tool_calls[delta.index]["args"].append(delta.json_delta)
                elif isinstance(delta, FinishDelta):
                    finish = delta

            if finish and finish.reason == "error":
                return _anthropic_error(500, "api_error", finish.error_message)

            content_blocks: list[dict[str, Any]] = []
            thinking_txt = "".join(thinking_buf)
            if thinking_txt:
                sig = hashlib.sha256(thinking_txt.encode("utf-8")).hexdigest()[:32]
                content_blocks.append(
                    {"type": "thinking", "thinking": thinking_txt, "signature": sig}
                )
            body_txt = "".join(text_buf)
            if body_txt or (not thinking_txt and not tool_calls):
                content_blocks.append({"type": "text", "text": body_txt})
            for idx in sorted(tool_calls):
                tc = tool_calls[idx]
                raw_args = "".join(tc["args"]) or "{}"
                try:
                    parsed_input = json.loads(raw_args)
                    if not isinstance(parsed_input, dict):
                        parsed_input = {"value": parsed_input}
                except json.JSONDecodeError:
                    parsed_input = {}
                content_blocks.append(
                    {
                        "type": "tool_use",
                        "id": tc["id"],
                        "name": tc["name"],
                        "input": parsed_input,
                    }
                )

            fin = finish or FinishDelta(reason="stop")
            resp = {
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "model": creq.model,
                "content": content_blocks,
                "stop_reason": _map_stop_reason(fin.reason),
                "stop_sequence": fin.stop_sequence,
                "usage": {
                    "input_tokens": fin.prompt_tokens,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": fin.cached_tokens,
                    "output_tokens": fin.completion_tokens,
                },
            }
            return JSONResponse(resp, headers={"X-Request-Id": req_id_hdr})

        # Streaming Anthropic SSE path.
        async def event_gen() -> AsyncIterator[str]:
            est_prompt = encoded_prompt.prompt_tokens
            yield _sse(
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": msg_id,
                        "type": "message",
                        "role": "assistant",
                        "model": creq.model,
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {
                            "input_tokens": est_prompt,
                            "cache_creation_input_tokens": 0,
                            "cache_read_input_tokens": 0,
                            "output_tokens": 0,
                        },
                    },
                },
            )
            yield _sse("ping", {"type": "ping"})

            block_index = -1
            open_block_kind: str | None = None  # "thinking" | "text" | "tool_use"
            thinking_hasher = hashlib.sha256()
            fin = FinishDelta(reason="stop", prompt_tokens=est_prompt)

            def close_open_block() -> list[str]:
                nonlocal open_block_kind
                if open_block_kind is None:
                    return []
                out: list[str] = []
                if open_block_kind == "thinking":
                    out.append(
                        _sse(
                            "content_block_delta",
                            {
                                "type": "content_block_delta",
                                "index": block_index,
                                "delta": {
                                    "type": "signature_delta",
                                    "signature": thinking_hasher.hexdigest()[:32],
                                },
                            },
                        )
                    )
                out.append(
                    _sse(
                        "content_block_stop",
                        {"type": "content_block_stop", "index": block_index},
                    )
                )
                open_block_kind = None
                return out

            async for delta in run_canonical_stream(
                engine, codec, creq, pre_encoded=encoded_prompt
            ):
                if isinstance(delta, ThinkingDelta):
                    if open_block_kind != "thinking":
                        for chunk in close_open_block():
                            yield chunk
                        block_index += 1
                        open_block_kind = "thinking"
                        thinking_hasher = hashlib.sha256()
                        yield _sse(
                            "content_block_start",
                            {
                                "type": "content_block_start",
                                "index": block_index,
                                "content_block": {"type": "thinking", "thinking": ""},
                            },
                        )
                    thinking_hasher.update(delta.text.encode("utf-8"))
                    yield _sse(
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": block_index,
                            "delta": {"type": "thinking_delta", "thinking": delta.text},
                        },
                    )
                elif isinstance(delta, TextDelta):
                    if open_block_kind != "text":
                        for chunk in close_open_block():
                            yield chunk
                        block_index += 1
                        open_block_kind = "text"
                        yield _sse(
                            "content_block_start",
                            {
                                "type": "content_block_start",
                                "index": block_index,
                                "content_block": {"type": "text", "text": ""},
                            },
                        )
                    yield _sse(
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": block_index,
                            "delta": {"type": "text_delta", "text": delta.text},
                        },
                    )
                elif isinstance(delta, ToolCallStart):
                    for chunk in close_open_block():
                        yield chunk
                    block_index += 1
                    open_block_kind = "tool_use"
                    yield _sse(
                        "content_block_start",
                        {
                            "type": "content_block_start",
                            "index": block_index,
                            "content_block": {
                                "type": "tool_use",
                                "id": delta.call_id,
                                "name": delta.name,
                                "input": {},
                            },
                        },
                    )
                elif isinstance(delta, ToolArgsDelta):
                    if open_block_kind == "tool_use":
                        yield _sse(
                            "content_block_delta",
                            {
                                "type": "content_block_delta",
                                "index": block_index,
                                "delta": {
                                    "type": "input_json_delta",
                                    "partial_json": delta.json_delta,
                                },
                            },
                        )
                elif isinstance(delta, ToolCallEnd):
                    for chunk in close_open_block():
                        yield chunk
                elif isinstance(delta, FinishDelta):
                    fin = delta

            for chunk in close_open_block():
                yield chunk

            if fin.reason == "error":
                yield _sse(
                    "error",
                    {
                        "type": "error",
                        "error": {"type": "api_error", "message": fin.error_message},
                    },
                )
                return

            yield _sse(
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {
                        "stop_reason": _map_stop_reason(fin.reason),
                        "stop_sequence": fin.stop_sequence,
                    },
                    "usage": {
                        "input_tokens": fin.prompt_tokens,
                        "cache_read_input_tokens": fin.cached_tokens,
                        "output_tokens": fin.completion_tokens,
                    },
                },
            )
            yield _sse("message_stop", {"type": "message_stop"})

        return StreamingResponse(
            event_gen(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Request-Id": req_id_hdr,
            },
        )

    return router
