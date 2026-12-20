"""OpenAI Chat Completions API adapter (POST /v1/chat/completions)."""

from __future__ import annotations

import json
import time
import uuid
from typing import Any, AsyncIterator

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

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
    ToolCallStart,
)
from edgeng_serve.runner import (
    ClosingStreamingResponse,
    aclose_shielded,
    run_canonical_stream,
)


def _openai_error(status_code: int, message: str, err_type: str = "invalid_request_error") -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"message": message, "type": err_type, "code": None}},
    )


def _parse_image_url(url: str) -> CanonicalImage:
    if url.startswith("data:") and ";base64," in url:
        header, b64 = url.split(";base64,", 1)
        media_type = header[5:] or "image/png"
        return CanonicalImage(source_type="base64", data=b64, media_type=media_type)
    return CanonicalImage(source_type="url", data=url, media_type="image/png")


def _parse_content(content: Any) -> list[CanonicalContentPart]:
    if content is None:
        return []
    if isinstance(content, str):
        return [CanonicalContentPart(type="text", text=content)] if content else []
    parts: list[CanonicalContentPart] = []
    if isinstance(content, list):
        for item in content:
            if isinstance(item, str):
                parts.append(CanonicalContentPart(type="text", text=item))
            elif isinstance(item, dict):
                itype = item.get("type")
                if itype in ("text", "input_text"):
                    parts.append(CanonicalContentPart(type="text", text=str(item.get("text", ""))))
                elif itype == "image_url":
                    img_obj = item.get("image_url")
                    url = img_obj.get("url", "") if isinstance(img_obj, dict) else str(img_obj or "")
                    parts.append(CanonicalContentPart(type="image", image=_parse_image_url(url)))
    return parts


def parse_openai_chat_request(body: dict[str, Any], default_model: str) -> CanonicalRequest:
    messages: list[CanonicalMessage] = []
    for m in body.get("messages") or []:
        role = str(m.get("role", "user"))
        if role == "developer":
            role = "system"
        tcalls: list[CanonicalToolCall] = []
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") if isinstance(tc, dict) else None
            if isinstance(fn, dict):
                tcalls.append(
                    CanonicalToolCall(
                        id=str(tc.get("id", f"call_{uuid.uuid4().hex[:16]}")),
                        name=str(fn.get("name", "")),
                        arguments=fn.get("arguments", "{}"),
                    )
                )
        reasoning = m.get("reasoning_content")
        if reasoning is None:
            reasoning = m.get("reasoning")
        messages.append(
            CanonicalMessage(
                role=role,  # type: ignore[arg-type]
                content=_parse_content(m.get("content")),
                reasoning_content=str(reasoning) if reasoning is not None else None,
                tool_calls=tcalls,
                tool_call_id=str(m["tool_call_id"]) if m.get("tool_call_id") is not None else None,
                name=str(m["name"]) if m.get("name") is not None else None,
            )
        )

    tools: list[CanonicalTool] = []
    for t in body.get("tools") or []:
        if not isinstance(t, dict):
            continue
        fn = t.get("function") if t.get("type") == "function" else t
        if isinstance(fn, dict) and fn.get("name"):
            tools.append(
                CanonicalTool(
                    name=str(fn["name"]),
                    description=str(fn.get("description", "")),
                    parameters=dict(fn.get("parameters") or {"type": "object", "properties": {}}),
                )
            )

    stop_raw = body.get("stop")
    if isinstance(stop_raw, str):
        stop_seqs = [stop_raw]
    elif isinstance(stop_raw, list):
        stop_seqs = [str(s) for s in stop_raw]
    else:
        stop_seqs = []

    max_tokens = body.get("max_completion_tokens")
    if max_tokens is None:
        max_tokens = body.get("max_tokens", 2048)

    effort = body.get("reasoning_effort")
    if effort == "medium":
        effort = "high"
    if effort not in ("xhigh", "high", "low", "off", None):
        effort = None

    chat_kwargs = body.get("chat_template_kwargs") or {}
    enable_thinking = body.get("enable_thinking", chat_kwargs.get("enable_thinking"))

    return CanonicalRequest(
        model=str(body.get("model") or default_model),
        messages=messages,
        tools=tools,
        tool_choice=body.get("tool_choice"),
        stream=bool(body.get("stream", False)),
        temperature=float(body.get("temperature", 0.0)),
        top_p=float(body["top_p"]) if body.get("top_p") is not None else None,
        top_k=int(body["top_k"]) if body.get("top_k") is not None else None,
        max_tokens=int(max_tokens),
        enable_thinking=enable_thinking if isinstance(enable_thinking, bool) else None,
        reasoning_effort=effort,
        thinking_budget=int(body.get("thinking_budget") or 0),
        stop_sequences=stop_seqs,
        seed=int(body.get("seed") or 0),
    )


def _map_finish_reason(reason: str) -> str:
    if reason == "tool_use":
        return "tool_calls"
    if reason == "length":
        return "length"
    return "stop"


def create_openai_chat_router(
    engine: AsyncEngineProtocol,
    codec: BaseModelCodec,
    default_model: str,
) -> APIRouter:
    router = APIRouter()

    @router.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        try:
            body = await request.json()
            creq = parse_openai_chat_request(body, default_model)
        except Exception as exc:
            return _openai_error(400, str(exc))

        cmpl_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        include_usage = bool((body.get("stream_options") or {}).get("include_usage", False))

        if not creq.stream:
            thinking_buf: list[str] = []
            text_buf: list[str] = []
            tool_calls: dict[int, dict[str, Any]] = {}
            fin = FinishDelta(reason="stop")

            canon_stream = run_canonical_stream(engine, codec, creq, request=request)
            try:
                async for delta in canon_stream:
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
                        fin = delta
            finally:
                await aclose_shielded(canon_stream)

            if fin.reason == "error":
                return _openai_error(500, fin.error_message, "server_error")

            msg: dict[str, Any] = {
                "role": "assistant",
                "content": "".join(text_buf) if text_buf or not tool_calls else None,
            }
            if thinking_buf:
                msg["reasoning_content"] = "".join(thinking_buf)
            if tool_calls:
                msg["tool_calls"] = [
                    {
                        "id": tool_calls[i]["id"],
                        "type": "function",
                        "function": {
                            "name": tool_calls[i]["name"],
                            "arguments": "".join(tool_calls[i]["args"]) or "{}",
                        },
                    }
                    for i in sorted(tool_calls)
                ]

            return JSONResponse(
                {
                    "id": cmpl_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": creq.model,
                    "choices": [
                        {
                            "index": 0,
                            "message": msg,
                            "finish_reason": _map_finish_reason(fin.reason),
                        }
                    ],
                    "usage": {
                        "prompt_tokens": fin.prompt_tokens,
                        "completion_tokens": fin.completion_tokens,
                        "total_tokens": fin.prompt_tokens + fin.completion_tokens,
                        "prompt_tokens_details": {"cached_tokens": fin.cached_tokens},
                    },
                }
            )

        async def sse_gen() -> AsyncIterator[str]:
            def chunk(delta_obj: dict[str, Any], finish_reason: str | None = None, usage: dict[str, Any] | None = None) -> str:
                payload: dict[str, Any] = {
                    "id": cmpl_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": creq.model,
                    "choices": (
                        []
                        if usage is not None and not delta_obj and finish_reason is None
                        else [{"index": 0, "delta": delta_obj, "finish_reason": finish_reason}]
                    ),
                }
                if usage is not None:
                    payload["usage"] = usage
                return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

            yield chunk({"role": "assistant", "content": ""})
            fin = FinishDelta(reason="stop")

            canon_stream = run_canonical_stream(engine, codec, creq, request=request)
            try:
                async for delta in canon_stream:
                    if isinstance(delta, ThinkingDelta):
                        yield chunk({"reasoning_content": delta.text})
                    elif isinstance(delta, TextDelta):
                        yield chunk({"content": delta.text})
                    elif isinstance(delta, ToolCallStart):
                        yield chunk(
                            {
                                "tool_calls": [
                                    {
                                        "index": delta.index,
                                        "id": delta.call_id,
                                        "type": "function",
                                        "function": {"name": delta.name, "arguments": ""},
                                    }
                                ]
                            }
                        )
                    elif isinstance(delta, ToolArgsDelta):
                        yield chunk(
                            {
                                "tool_calls": [
                                    {
                                        "index": delta.index,
                                        "function": {"arguments": delta.json_delta},
                                    }
                                ]
                            }
                        )
                    elif isinstance(delta, FinishDelta):
                        fin = delta
            finally:
                await aclose_shielded(canon_stream)

            if fin.reason == "aborted":
                return

            yield chunk({}, finish_reason=_map_finish_reason(fin.reason))
            if include_usage:
                yield chunk(
                    {},
                    finish_reason=None,
                    usage={
                        "prompt_tokens": fin.prompt_tokens,
                        "completion_tokens": fin.completion_tokens,
                        "total_tokens": fin.prompt_tokens + fin.completion_tokens,
                        "prompt_tokens_details": {"cached_tokens": fin.cached_tokens},
                    },
                )
            yield "data: [DONE]\n\n"

        return ClosingStreamingResponse(
            sse_gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
        )

    return router
