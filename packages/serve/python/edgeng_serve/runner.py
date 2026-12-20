"""Shared CanonicalRequest -> CanonicalDelta async stream driver."""

from __future__ import annotations

import asyncio
import contextlib
from typing import Any, AsyncIterator, Awaitable, Callable

import anyio
from fastapi.responses import StreamingResponse

from edgeng_serve.async_engine import AsyncEngineProtocol, EngineSamplingConfig
from edgeng_serve.codec_base import BaseModelCodec
from edgeng_serve.ir import (
    CanonicalDelta,
    CanonicalRequest,
    EncodedPrompt,
    FinishDelta,
    PrefillUsageDelta,
    TextDelta,
)


class ClosingStreamingResponse(StreamingResponse):
    """StreamingResponse that deterministically closes its async body iterator
    on client disconnect or cancellation so upstream C++ GPU requests abort
    immediately without waiting for Python GC."""

    async def stream_response(self, send: Any) -> None:
        try:
            await super().stream_response(send)
        finally:
            aclose = getattr(self.body_iterator, "aclose", None)
            if aclose is not None:
                with anyio.CancelScope(shield=True):
                    with contextlib.suppress(BaseException):
                        await aclose()


async def aclose_shielded(gen: Any) -> None:
    """Deterministically close an async generator even inside a cancelled scope."""
    aclose = getattr(gen, "aclose", None)
    if aclose is not None:
        with anyio.CancelScope(shield=True):
            with contextlib.suppress(BaseException):
                await aclose()


async def run_canonical_stream(
    engine: AsyncEngineProtocol,
    codec: BaseModelCodec,
    req: CanonicalRequest,
    *,
    pre_encoded: EncodedPrompt | None = None,
    request: Any = None,
    disconnect_poll_interval: float = 0.05,
) -> AsyncIterator[CanonicalDelta]:
    """Encode request, drive async C++ engine, parse tokens, handle stop_sequences
    and prompt client-disconnect cancellation for both streaming and non-streaming."""
    encoded = pre_encoded if pre_encoded is not None else codec.encode_request(req)
    parser = codec.create_stream_parser(
        req.tools, initial_in_thinking=encoded.initial_in_thinking
    )
    eff_top_p, eff_top_k = codec.resolve_sampling_params(req)
    sampling = EngineSamplingConfig(
        temperature=req.temperature,
        top_p=eff_top_p,
        top_k=eff_top_k,
        max_tokens=req.max_tokens,
        thinking_budget=req.thinking_budget,
        mtp_k=req.mtp_k,
        seed=req.seed,
        stop_token_ids=encoded.stop_token_ids,
    )

    disconnect_check: Callable[[], Awaitable[bool]] | None = (
        getattr(request, "is_disconnected", None) if request is not None else None
    )

    stop_seqs = [s for s in req.stop_sequences if s]
    max_stop_len = max((len(s) for s in stop_seqs), default=0)
    text_hold = ""
    matched_stop: str | None = None
    prompt_tokens = encoded.prompt_tokens
    cached_tokens = 0
    completion_tokens = 0
    raw_finish = "stop"
    error_message = ""
    client_disconnected = False

    def _filter_text(chunk: str) -> tuple[str, str | None]:
        nonlocal text_hold
        if not stop_seqs:
            return chunk, None
        buf = text_hold + chunk
        earliest_idx = -1
        earliest_seq: str | None = None
        for seq in stop_seqs:
            idx = buf.find(seq)
            if idx != -1 and (earliest_idx == -1 or idx < earliest_idx):
                earliest_idx = idx
                earliest_seq = seq
        if earliest_seq is not None:
            text_hold = ""
            return buf[:earliest_idx], earliest_seq
        keep = max_stop_len - 1
        if len(buf) > keep:
            emit = buf[: len(buf) - keep]
            text_hold = buf[len(buf) - keep :]
            return emit, None
        text_hold = buf
        return "", None

    stream = engine.stream_generate(encoded, sampling)
    sent_prefill_usage = False
    next_task: asyncio.Task[Any] | None = None
    try:
        while True:
            if disconnect_check is not None and await disconnect_check():
                client_disconnected = True
                raw_finish = "aborted"
                break

            if disconnect_check is not None:
                next_task = asyncio.create_task(stream.__anext__())
                while True:
                    done, _ = await asyncio.wait(
                        {next_task}, timeout=disconnect_poll_interval
                    )
                    if next_task in done:
                        break
                    if await disconnect_check():
                        client_disconnected = True
                        raw_finish = "aborted"
                        break
                if client_disconnected:
                    break
                try:
                    ev = next_task.result()
                except StopAsyncIteration:
                    next_task = None
                    break
                finally:
                    next_task = None
            else:
                try:
                    ev = await stream.__anext__()
                except StopAsyncIteration:
                    break

            if ev.prompt_tokens > 0:
                prompt_tokens = ev.prompt_tokens
            if ev.cached_tokens > 0:
                cached_tokens = ev.cached_tokens
            completion_tokens = ev.completion_tokens

            if not sent_prefill_usage:
                sent_prefill_usage = True
                yield PrefillUsageDelta(
                    prompt_tokens=prompt_tokens,
                    cached_tokens=cached_tokens,
                )

            if ev.token_ids:
                for delta in parser.feed(ev.token_ids):
                    if isinstance(delta, TextDelta) and stop_seqs:
                        out_txt, hit = _filter_text(delta.text)
                        if out_txt:
                            yield TextDelta(text=out_txt)
                        if hit is not None:
                            matched_stop = hit
                            break
                    else:
                        if text_hold:
                            yield TextDelta(text=text_hold)
                            text_hold = ""
                        yield delta
                if matched_stop is not None:
                    break

            if ev.finish_reason != "none":
                raw_finish = ev.finish_reason
                error_message = ev.error_message
                break
    finally:
        if next_task is not None and not next_task.done():
            next_task.cancel()
            with anyio.CancelScope(shield=True):
                with contextlib.suppress(BaseException):
                    await next_task
        await aclose_shielded(stream)

    if client_disconnected:
        yield FinishDelta(
            reason="aborted",
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=completion_tokens,
        )
        return

    if matched_stop is None:
        for delta in parser.finish():
            if isinstance(delta, TextDelta) and stop_seqs:
                out_txt, hit = _filter_text(delta.text)
                if out_txt:
                    yield TextDelta(text=out_txt)
                if hit is not None:
                    matched_stop = hit
                    break
            else:
                if text_hold:
                    yield TextDelta(text=text_hold)
                    text_hold = ""
                yield delta
        if text_hold and matched_stop is None:
            yield TextDelta(text=text_hold)
            text_hold = ""

    if matched_stop is not None:
        final_reason = "stop_sequence"
    elif raw_finish == "error":
        final_reason = "error"
    elif raw_finish == "aborted":
        final_reason = "aborted"
    elif raw_finish == "length":
        final_reason = "length"
    elif parser.has_tool_calls:
        final_reason = "tool_use"
    else:
        final_reason = "stop"

    yield FinishDelta(
        reason=final_reason,  # type: ignore[arg-type]
        prompt_tokens=prompt_tokens,
        cached_tokens=cached_tokens,
        completion_tokens=completion_tokens,
        stop_sequence=matched_stop,
        error_message=error_message,
    )
