"""Shared CanonicalRequest -> CanonicalDelta async stream driver."""

from __future__ import annotations

from typing import AsyncIterator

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


async def run_canonical_stream(
    engine: AsyncEngineProtocol,
    codec: BaseModelCodec,
    req: CanonicalRequest,
    *,
    pre_encoded: EncodedPrompt | None = None,
) -> AsyncIterator[CanonicalDelta]:
    """Encode request, drive async C++ engine, parse tokens, handle stop_sequences."""
    encoded = pre_encoded if pre_encoded is not None else codec.encode_request(req)
    parser = codec.create_stream_parser(
        req.tools, initial_in_thinking=encoded.initial_in_thinking
    )
    sampling = EngineSamplingConfig(
        temperature=req.temperature,
        top_p=req.top_p,
        top_k=req.top_k,
        max_tokens=req.max_tokens,
        thinking_budget=req.thinking_budget,
        mtp_k=req.mtp_k,
        seed=req.seed,
        stop_token_ids=encoded.stop_token_ids,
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
    try:
        async for ev in stream:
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
        aclose = getattr(stream, "aclose", None)
        if aclose is not None:
            await aclose()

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
