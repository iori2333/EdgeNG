"""OpenAI Responses API adapter (POST /v1/responses)."""

from __future__ import annotations

import json
import time
import uuid
from collections import OrderedDict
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
    ToolCallEnd,
    ToolCallStart,
)
from edgeng_serve.runner import (
    ClosingStreamingResponse,
    aclose_shielded,
    run_canonical_stream,
)


def _responses_error(status_code: int, message: str, err_type: str = "invalid_request_error") -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"message": message, "type": err_type}},
    )


def _parse_input_image(url: str) -> CanonicalImage:
    if url.startswith("data:") and ";base64," in url:
        header, b64 = url.split(";base64,", 1)
        return CanonicalImage(source_type="base64", data=b64, media_type=header[5:] or "image/png")
    return CanonicalImage(source_type="url", data=url, media_type="image/png")


def _parse_input_parts(content: Any) -> list[CanonicalContentPart]:
    if isinstance(content, str):
        return [CanonicalContentPart(type="text", text=content)] if content else []
    parts: list[CanonicalContentPart] = []
    if isinstance(content, list):
        for item in content:
            if isinstance(item, str):
                parts.append(CanonicalContentPart(type="text", text=item))
            elif isinstance(item, dict):
                itype = item.get("type")
                if itype in ("input_text", "output_text", "text"):
                    parts.append(CanonicalContentPart(type="text", text=str(item.get("text", ""))))
                elif itype in ("input_image", "image_url"):
                    url = item.get("image_url") or item.get("url") or ""
                    if isinstance(url, dict):
                        url = url.get("url", "")
                    parts.append(CanonicalContentPart(type="image", image=_parse_input_image(str(url))))
    return parts


class _ResponseHistoryStore:
    """In-memory LRU store supporting `previous_response_id` chaining."""

    def __init__(self, max_entries: int = 256) -> None:
        self._max = max_entries
        self._data: OrderedDict[str, list[CanonicalMessage]] = OrderedDict()

    def get(self, resp_id: str) -> list[CanonicalMessage]:
        msgs = self._data.get(resp_id)
        if msgs is None:
            return []
        self._data.move_to_end(resp_id)
        return list(msgs)

    def put(self, resp_id: str, messages: list[CanonicalMessage]) -> None:
        self._data[resp_id] = list(messages)
        self._data.move_to_end(resp_id)
        while len(self._data) > self._max:
            self._data.popitem(last=False)


def parse_openai_responses_request(
    body: dict[str, Any],
    default_model: str,
    history: _ResponseHistoryStore,
) -> CanonicalRequest:
    messages: list[CanonicalMessage] = []
    prev_id = body.get("previous_response_id")
    if prev_id:
        messages.extend(history.get(str(prev_id)))

    instructions = body.get("instructions")
    if isinstance(instructions, str) and instructions:
        if messages and messages[0].role == "system":
            messages[0] = CanonicalMessage(
                role="system", content=[CanonicalContentPart(type="text", text=instructions)]
            )
        else:
            messages.insert(
                0,
                CanonicalMessage(
                    role="system",
                    content=[CanonicalContentPart(type="text", text=instructions)],
                ),
            )

    raw_input = body.get("input")
    if isinstance(raw_input, str):
        messages.append(
            CanonicalMessage(
                role="user", content=[CanonicalContentPart(type="text", text=raw_input)]
            )
        )
    elif isinstance(raw_input, list):
        for item in raw_input:
            if isinstance(item, str):
                messages.append(
                    CanonicalMessage(
                        role="user", content=[CanonicalContentPart(type="text", text=item)]
                    )
                )
                continue
            if not isinstance(item, dict):
                continue
            itype = item.get("type")
            if itype == "function_call_output":
                messages.append(
                    CanonicalMessage(
                        role="tool",
                        tool_call_id=str(item.get("call_id", "")),
                        content=[CanonicalContentPart(type="text", text=str(item.get("output", "")))],
                    )
                )
            elif itype == "function_call":
                messages.append(
                    CanonicalMessage(
                        role="assistant",
                        tool_calls=[
                            CanonicalToolCall(
                                id=str(item.get("call_id", f"call_{uuid.uuid4().hex[:16]}")),
                                name=str(item.get("name", "")),
                                arguments=item.get("arguments", "{}"),
                            )
                        ],
                    )
                )
            else:
                role = str(item.get("role", "user"))
                if role == "developer":
                    role = "system"
                messages.append(
                    CanonicalMessage(
                        role=role,  # type: ignore[arg-type]
                        content=_parse_input_parts(item.get("content")),
                    )
                )

    tools: list[CanonicalTool] = []
    for t in body.get("tools") or []:
        if not isinstance(t, dict):
            continue
        if t.get("type") == "function":
            fn = t.get("function") if isinstance(t.get("function"), dict) else t
            if fn.get("name"):
                tools.append(
                    CanonicalTool(
                        name=str(fn["name"]),
                        description=str(fn.get("description", "")),
                        parameters=dict(fn.get("parameters") or {"type": "object", "properties": {}}),
                    )
                )

    effort: Any = None
    enable_thinking: bool | None = None
    reasoning_cfg = body.get("reasoning")
    if isinstance(reasoning_cfg, dict):
        eff = reasoning_cfg.get("effort")
        if eff == "medium":
            eff = "high"
        if eff in ("xhigh", "high", "low", "off"):
            effort = eff
            if eff == "off":
                enable_thinking = False

    return CanonicalRequest(
        model=str(body.get("model") or default_model),
        messages=messages,
        tools=tools,
        tool_choice=body.get("tool_choice"),
        stream=bool(body.get("stream", False)),
        temperature=float(body.get("temperature", 0.0)),
        top_p=float(body["top_p"]) if body.get("top_p") is not None else None,
        top_k=int(body["top_k"]) if body.get("top_k") is not None else None,
        max_tokens=int(body.get("max_output_tokens") or body.get("max_tokens") or 2048),
        enable_thinking=enable_thinking,
        reasoning_effort=effort,
    )


def _sse(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def create_openai_responses_router(
    engine: AsyncEngineProtocol,
    codec: BaseModelCodec,
    default_model: str,
) -> APIRouter:
    router = APIRouter()
    history = _ResponseHistoryStore()

    @router.post("/v1/responses")
    async def create_response(request: Request):
        try:
            body = await request.json()
            creq = parse_openai_responses_request(body, default_model, history)
        except Exception as exc:
            return _responses_error(400, str(exc))

        resp_id = f"resp_{uuid.uuid4().hex[:24]}"
        created_at = int(time.time())
        store_history = bool(body.get("store", True))

        def build_response_obj(
            status: str,
            output_items: list[dict[str, Any]],
            fin: FinishDelta,
        ) -> dict[str, Any]:
            output_text = "".join(
                c.get("text", "")
                for item in output_items
                if item.get("type") == "message"
                for c in item.get("content", [])
                if c.get("type") == "output_text"
            )
            return {
                "id": resp_id,
                "object": "response",
                "created_at": created_at,
                "status": status,
                "model": creq.model,
                "output": output_items,
                "output_text": output_text,
                "usage": {
                    "input_tokens": fin.prompt_tokens,
                    "input_tokens_details": {"cached_tokens": fin.cached_tokens},
                    "output_tokens": fin.completion_tokens,
                    "total_tokens": fin.prompt_tokens + fin.completion_tokens,
                },
            }

        def save_turn(thinking_txt: str, text_txt: str, tool_calls_map: dict[int, dict[str, Any]]) -> None:
            if not store_history:
                return
            tcs = [
                CanonicalToolCall(
                    id=tool_calls_map[i]["id"],
                    name=tool_calls_map[i]["name"],
                    arguments="".join(tool_calls_map[i]["args"]) or "{}",
                )
                for i in sorted(tool_calls_map)
            ]
            asst_msg = CanonicalMessage(
                role="assistant",
                content=[CanonicalContentPart(type="text", text=text_txt)] if text_txt else [],
                reasoning_content=thinking_txt or None,
                tool_calls=tcs,
            )
            history.put(resp_id, [*creq.messages, asst_msg])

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
                return _responses_error(500, fin.error_message, "server_error")

            output_items: list[dict[str, Any]] = []
            thinking_txt = "".join(thinking_buf)
            text_txt = "".join(text_buf)
            if thinking_txt:
                output_items.append(
                    {
                        "id": f"rs_{uuid.uuid4().hex[:20]}",
                        "type": "reasoning",
                        "summary": [{"type": "summary_text", "text": thinking_txt}],
                    }
                )
            if text_txt or not tool_calls:
                output_items.append(
                    {
                        "id": f"msg_{uuid.uuid4().hex[:20]}",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": text_txt, "annotations": []}],
                    }
                )
            for idx in sorted(tool_calls):
                tc = tool_calls[idx]
                output_items.append(
                    {
                        "id": f"fc_{uuid.uuid4().hex[:20]}",
                        "type": "function_call",
                        "call_id": tc["id"],
                        "name": tc["name"],
                        "arguments": "".join(tc["args"]) or "{}",
                        "status": "completed",
                    }
                )

            save_turn(thinking_txt, text_txt, tool_calls)
            status = "incomplete" if fin.reason == "length" else "completed"
            return JSONResponse(build_response_obj(status, output_items, fin))

        async def sse_gen() -> AsyncIterator[str]:
            init_fin = FinishDelta(reason="stop")
            yield _sse(
                "response.created",
                {"type": "response.created", "response": build_response_obj("in_progress", [], init_fin)},
            )
            yield _sse(
                "response.in_progress",
                {"type": "response.in_progress", "response": build_response_obj("in_progress", [], init_fin)},
            )

            output_items: list[dict[str, Any]] = []
            thinking_buf: list[str] = []
            text_buf: list[str] = []
            tool_calls: dict[int, dict[str, Any]] = {}
            rs_item_id: str | None = None
            rs_output_idx: int = -1
            msg_item_id: str | None = None
            msg_output_idx: int = -1
            active_fc: dict[int, tuple[str, int]] = {}
            fin = FinishDelta(reason="stop")

            canon_stream = run_canonical_stream(engine, codec, creq, request=request)
            try:
                async for delta in canon_stream:
                    if isinstance(delta, ThinkingDelta):
                        if rs_item_id is None:
                            rs_item_id = f"rs_{uuid.uuid4().hex[:20]}"
                            rs_output_idx = len(output_items)
                            item = {"id": rs_item_id, "type": "reasoning", "summary": []}
                            output_items.append(item)
                            yield _sse(
                                "response.output_item.added",
                                {
                                    "type": "response.output_item.added",
                                    "output_index": rs_output_idx,
                                    "item": item,
                                },
                            )
                        thinking_buf.append(delta.text)
                        yield _sse(
                            "response.reasoning_summary_text.delta",
                            {
                                "type": "response.reasoning_summary_text.delta",
                                "item_id": rs_item_id,
                                "output_index": rs_output_idx,
                                "summary_index": 0,
                                "delta": delta.text,
                            },
                        )
                    elif isinstance(delta, TextDelta):
                        if msg_item_id is None:
                            msg_item_id = f"msg_{uuid.uuid4().hex[:20]}"
                            msg_output_idx = len(output_items)
                            item = {
                                "id": msg_item_id,
                                "type": "message",
                                "role": "assistant",
                                "status": "in_progress",
                                "content": [],
                            }
                            output_items.append(item)
                            yield _sse(
                                "response.output_item.added",
                                {
                                    "type": "response.output_item.added",
                                    "output_index": msg_output_idx,
                                    "item": item,
                                },
                            )
                        text_buf.append(delta.text)
                        yield _sse(
                            "response.output_text.delta",
                            {
                                "type": "response.output_text.delta",
                                "item_id": msg_item_id,
                                "output_index": msg_output_idx,
                                "content_index": 0,
                                "delta": delta.text,
                            },
                        )
                    elif isinstance(delta, ToolCallStart):
                        fc_id = f"fc_{uuid.uuid4().hex[:20]}"
                        out_idx = len(output_items)
                        active_fc[delta.index] = (fc_id, out_idx)
                        tool_calls[delta.index] = {
                            "id": delta.call_id,
                            "name": delta.name,
                            "args": [],
                        }
                        item = {
                            "id": fc_id,
                            "type": "function_call",
                            "call_id": delta.call_id,
                            "name": delta.name,
                            "arguments": "",
                            "status": "in_progress",
                        }
                        output_items.append(item)
                        yield _sse(
                            "response.output_item.added",
                            {
                                "type": "response.output_item.added",
                                "output_index": out_idx,
                                "item": item,
                            },
                        )
                    elif isinstance(delta, ToolArgsDelta):
                        if delta.index in active_fc:
                            fc_id, out_idx = active_fc[delta.index]
                            tool_calls[delta.index]["args"].append(delta.json_delta)
                            yield _sse(
                                "response.function_call_arguments.delta",
                                {
                                    "type": "response.function_call_arguments.delta",
                                    "item_id": fc_id,
                                    "output_index": out_idx,
                                    "delta": delta.json_delta,
                                },
                            )
                    elif isinstance(delta, ToolCallEnd):
                        if delta.index in active_fc:
                            fc_id, out_idx = active_fc[delta.index]
                            full_args = "".join(tool_calls[delta.index]["args"]) or "{}"
                            output_items[out_idx]["arguments"] = full_args
                            output_items[out_idx]["status"] = "completed"
                            yield _sse(
                                "response.output_item.done",
                                {
                                    "type": "response.output_item.done",
                                    "output_index": out_idx,
                                    "item": output_items[out_idx],
                                },
                            )
                    elif isinstance(delta, FinishDelta):
                        fin = delta
            finally:
                await aclose_shielded(canon_stream)

            if fin.reason == "aborted":
                return

            thinking_txt = "".join(thinking_buf)
            text_txt = "".join(text_buf)
            if rs_item_id is not None:
                output_items[rs_output_idx]["summary"] = [
                    {"type": "summary_text", "text": thinking_txt}
                ]
                yield _sse(
                    "response.output_item.done",
                    {
                        "type": "response.output_item.done",
                        "output_index": rs_output_idx,
                        "item": output_items[rs_output_idx],
                    },
                )
            if msg_item_id is not None:
                output_items[msg_output_idx]["status"] = "completed"
                output_items[msg_output_idx]["content"] = [
                    {"type": "output_text", "text": text_txt, "annotations": []}
                ]
                yield _sse(
                    "response.output_item.done",
                    {
                        "type": "response.output_item.done",
                        "output_index": msg_output_idx,
                        "item": output_items[msg_output_idx],
                    },
                )

            save_turn(thinking_txt, text_txt, tool_calls)
            status = "incomplete" if fin.reason == "length" else "completed"
            yield _sse(
                "response.completed",
                {
                    "type": "response.completed",
                    "response": build_response_obj(status, output_items, fin),
                },
            )

        return ClosingStreamingResponse(
            sse_gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
        )

    return router
