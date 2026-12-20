"""Token-ID + Incremental Qwen4 XML <tool_call> -> JSON streaming parser.

Architecture:
  1. Hard boundaries on exact Qwen4 control token IDs:
       248068 (<think>), 248069 (</think>), 248058 (<tool_call>), 248059 (</tool_call>).
     Literal tags in ordinary text/code NEVER spoof state transitions.
  2. Byte-safe IncrementalUtf8Decoder prevents U+FFFD corruption across multibyte tokens.
  3. True streaming XML -> JSON conversion inside `<tool_call>`:
     - `<function=NAME>\n` emits ToolCallStart + "{" immediately.
     - String parameters stream JSON-escaped characters live with a 14-char tail
       window for `</parameter>`, giving real-time streaming UX in Claude Code.
     - Typed parameters (integer/number/boolean/object/array) are schema-decoded
       matching official Qwen4Detector rules.
"""

from __future__ import annotations

import json
import re
import uuid
from typing import Any

from edgeng_model_qwen4.tokenizer import (
    ENDOFTEXT_ID,
    IM_END_ID,
    THINK_CLOSE_ID,
    THINK_OPEN_ID,
    TOOL_CALL_CLOSE_ID,
    TOOL_CALL_OPEN_ID,
    IncrementalUtf8Decoder,
    Qwen4Tokenizer,
)
from edgeng_serve.codec_base import BaseStreamParser
from edgeng_serve.ir import (
    CanonicalDelta,
    CanonicalTool,
    TextDelta,
    ThinkingDelta,
    ToolArgsDelta,
    ToolCallEnd,
    ToolCallStart,
)

_FUNC_RE = re.compile(r"<function=(?P<name>[^\r\n>]+)>\r?\n")
_PARAM_RE = re.compile(r"<parameter=(?P<key>[^\r\n>]+)>\r?\n")
_END_PARAM_RE = re.compile(r"\r?\n</parameter>")
_END_FUNC_RE = re.compile(r"</function>")
_END_PARAM_TAIL = 14  # len("\r\n</parameter>")


def _schema_type(schema: Any) -> str | None:
    if not isinstance(schema, dict):
        return None
    direct = schema.get("type")
    if isinstance(direct, str):
        return direct.lower()
    if isinstance(direct, list):
        return next((str(x).lower() for x in direct if x != "null"), "null")
    for union_key in ("anyOf", "oneOf"):
        choices = schema.get(union_key)
        if isinstance(choices, list):
            types = [_schema_type(c) for c in choices]
            return next((t for t in types if t and t != "null"), None)
    if "properties" in schema:
        return "object"
    if "items" in schema:
        return "array"
    if isinstance(schema.get("enum"), list):
        vals = [x for x in schema["enum"] if x is not None]
        if not vals:
            return "null"
        if all(isinstance(x, str) for x in vals):
            return "string"
        if all(isinstance(x, bool) for x in vals):
            return "boolean"
        if all(isinstance(x, int) and not isinstance(x, bool) for x in vals):
            return "integer"
        if all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in vals):
            return "number"
    return None


def _decode_value(raw: str, schema: Any = None) -> Any:
    kind = _schema_type(schema)
    if kind == "string":
        return raw
    try:
        value = json.loads(raw)
    except (json.JSONDecodeError, TypeError, ValueError):
        return raw
    if kind == "integer":
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        if isinstance(value, float) and value.is_integer():
            return int(value)
        return raw
    if kind == "number":
        return value if isinstance(value, (int, float)) and not isinstance(value, bool) else raw
    if kind == "boolean":
        return value if isinstance(value, bool) else raw
    if kind == "object":
        return value if isinstance(value, dict) else raw
    if kind == "array":
        return value if isinstance(value, list) else raw
    if kind == "null":
        return None if value is None else raw
    return value


def _json_escape_inner(s: str) -> str:
    """Escape `s` as the interior of a JSON string (without surrounding quotes)."""
    return json.dumps(s, ensure_ascii=False)[1:-1]


class Qwen4StreamParser(BaseStreamParser):
    """Stateful token-ID + incremental XML tool call parser for Qwen4."""

    # Top-level modes
    _MODE_THINK = 0
    _MODE_CONTENT = 1
    _MODE_TOOL = 2

    # Tool-internal sub-states
    _T_WAIT_FUNC = 0
    _T_BETWEEN_PARAMS = 1
    _T_PARAM_STRING = 2
    _T_PARAM_TYPED = 3
    _T_WAIT_CLOSE = 4

    def __init__(
        self,
        tokenizer: Qwen4Tokenizer,
        tools: list[CanonicalTool],
        *,
        initial_in_thinking: bool = False,
    ) -> None:
        self._tok = tokenizer
        self._tool_schemas: dict[str, dict[str, Any]] = {}
        for t in tools:
            props = (t.parameters or {}).get("properties")
            self._tool_schemas[t.name] = props if isinstance(props, dict) else {}

        self._utf8 = IncrementalUtf8Decoder()
        self._mode = self._MODE_THINK if initial_in_thinking else self._MODE_CONTENT
        self._pending_leading_ws = not initial_in_thinking
        self._emitted_content = False

        # Tool-call state
        self._tool_count = 0
        self._cur_tool_idx = -1
        self._cur_tool_name = ""
        self._cur_tool_started = False
        self._cur_tool_closed = False
        self._t_state = self._T_WAIT_FUNC
        self._t_buf = ""
        self._cur_param_key = ""
        self._cur_param_count = 0

    @property
    def has_tool_calls(self) -> bool:
        return self._tool_count > 0

    def _emit_text(self, text: str, out: list[CanonicalDelta]) -> None:
        if not text:
            return
        if self._mode == self._MODE_THINK:
            out.append(ThinkingDelta(text=text))
        elif self._mode == self._MODE_CONTENT:
            if self._pending_leading_ws and not self._emitted_content:
                stripped = text.lstrip("\r\n")
                if not stripped:
                    return
                self._pending_leading_ws = False
                self._emitted_content = True
                out.append(TextDelta(text=stripped))
            else:
                self._emitted_content = True
                out.append(TextDelta(text=text))
        elif self._mode == self._MODE_TOOL:
            self._t_buf += text
            self._pump_tool_fsm(out, eof=False)

    def _pump_tool_fsm(self, out: list[CanonicalDelta], *, eof: bool) -> None:
        while True:
            if self._t_state == self._T_WAIT_FUNC:
                m = _FUNC_RE.search(self._t_buf)
                if m is None:
                    return
                name = m.group("name").strip()
                self._t_buf = self._t_buf[m.end() :]
                self._cur_tool_idx = self._tool_count
                self._tool_count += 1
                self._cur_tool_name = name
                self._cur_tool_started = True
                self._cur_tool_closed = False
                self._cur_param_count = 0
                call_id = f"toolu_{uuid.uuid4().hex[:20]}"
                out.append(ToolCallStart(index=self._cur_tool_idx, call_id=call_id, name=name))
                out.append(ToolArgsDelta(index=self._cur_tool_idx, json_delta="{"))
                self._t_state = self._T_BETWEEN_PARAMS

            elif self._t_state == self._T_BETWEEN_PARAMS:
                self._t_buf = self._t_buf.lstrip("\r\n")
                m_param = _PARAM_RE.search(self._t_buf)
                m_end = _END_FUNC_RE.search(self._t_buf)

                # Choose whichever tag appears first in the buffer.
                if m_end is not None and (m_param is None or m_end.start() < m_param.start()):
                    self._t_buf = self._t_buf[m_end.end() :]
                    self._close_current_tool(out)
                    self._t_state = self._T_WAIT_CLOSE
                    return

                if m_param is not None:
                    key = m_param.group("key")
                    self._t_buf = self._t_buf[m_param.end() :]
                    self._cur_param_key = key
                    comma = "," if self._cur_param_count > 0 else ""
                    self._cur_param_count += 1

                    props = self._tool_schemas.get(self._cur_tool_name, {})
                    kind = _schema_type(props.get(key))
                    if kind == "string":
                        key_prefix = f'{comma}{json.dumps(key, ensure_ascii=False)}:"'
                        out.append(
                            ToolArgsDelta(index=self._cur_tool_idx, json_delta=key_prefix)
                        )
                        self._t_state = self._T_PARAM_STRING
                    else:
                        self._cur_param_comma = comma
                        self._t_state = self._T_PARAM_TYPED
                else:
                    return

            elif self._t_state == self._T_PARAM_STRING:
                m_end = _END_PARAM_RE.search(self._t_buf)
                if m_end is not None:
                    val_chunk = self._t_buf[: m_end.start()]
                    self._t_buf = self._t_buf[m_end.end() :]
                    delta_str = _json_escape_inner(val_chunk) + '"'
                    out.append(ToolArgsDelta(index=self._cur_tool_idx, json_delta=delta_str))
                    self._t_state = self._T_BETWEEN_PARAMS
                elif eof:
                    delta_str = _json_escape_inner(self._t_buf) + '"'
                    self._t_buf = ""
                    out.append(ToolArgsDelta(index=self._cur_tool_idx, json_delta=delta_str))
                    self._t_state = self._T_BETWEEN_PARAMS
                    return
                elif len(self._t_buf) > _END_PARAM_TAIL:
                    safe = self._t_buf[: len(self._t_buf) - _END_PARAM_TAIL]
                    self._t_buf = self._t_buf[len(self._t_buf) - _END_PARAM_TAIL :]
                    out.append(
                        ToolArgsDelta(
                            index=self._cur_tool_idx, json_delta=_json_escape_inner(safe)
                        )
                    )
                    return
                else:
                    return

            elif self._t_state == self._T_PARAM_TYPED:
                m_end = _END_PARAM_RE.search(self._t_buf)
                if m_end is not None:
                    raw_val = self._t_buf[: m_end.start()]
                    self._t_buf = self._t_buf[m_end.end() :]
                    props = self._tool_schemas.get(self._cur_tool_name, {})
                    decoded = _decode_value(raw_val, props.get(self._cur_param_key))
                    kv = (
                        f"{self._cur_param_comma}"
                        f"{json.dumps(self._cur_param_key, ensure_ascii=False)}:"
                        f"{json.dumps(decoded, ensure_ascii=False)}"
                    )
                    out.append(ToolArgsDelta(index=self._cur_tool_idx, json_delta=kv))
                    self._t_state = self._T_BETWEEN_PARAMS
                elif eof:
                    props = self._tool_schemas.get(self._cur_tool_name, {})
                    decoded = _decode_value(self._t_buf, props.get(self._cur_param_key))
                    self._t_buf = ""
                    kv = (
                        f"{self._cur_param_comma}"
                        f"{json.dumps(self._cur_param_key, ensure_ascii=False)}:"
                        f"{json.dumps(decoded, ensure_ascii=False)}"
                    )
                    out.append(ToolArgsDelta(index=self._cur_tool_idx, json_delta=kv))
                    self._t_state = self._T_BETWEEN_PARAMS
                    return
                else:
                    return

            else:  # _T_WAIT_CLOSE
                self._t_buf = ""
                return

    def _close_current_tool(self, out: list[CanonicalDelta]) -> None:
        if self._cur_tool_started and not self._cur_tool_closed:
            out.append(ToolArgsDelta(index=self._cur_tool_idx, json_delta="}"))
            out.append(ToolCallEnd(index=self._cur_tool_idx))
            self._cur_tool_closed = True

    def feed(self, token_ids: list[int]) -> list[CanonicalDelta]:
        out: list[CanonicalDelta] = []
        byte_buf = bytearray()

        def flush_bytes(final_utf8: bool = False) -> None:
            if byte_buf:
                txt = self._utf8.decode(bytes(byte_buf), final=False)
                byte_buf.clear()
                self._emit_text(txt, out)
            if final_utf8:
                tail = self._utf8.flush()
                self._emit_text(tail, out)

        for tid in token_ids:
            if tid in (IM_END_ID, ENDOFTEXT_ID):
                flush_bytes(final_utf8=True)
                continue

            if tid == THINK_OPEN_ID:
                flush_bytes(final_utf8=True)
                self._mode = self._MODE_THINK
                continue

            if tid == THINK_CLOSE_ID:
                flush_bytes(final_utf8=True)
                self._mode = self._MODE_CONTENT
                self._pending_leading_ws = True
                continue

            if tid == TOOL_CALL_OPEN_ID:
                flush_bytes(final_utf8=True)
                self._mode = self._MODE_TOOL
                self._t_state = self._T_WAIT_FUNC
                self._t_buf = ""
                self._cur_tool_started = False
                self._cur_tool_closed = False
                continue

            if tid == TOOL_CALL_CLOSE_ID:
                flush_bytes(final_utf8=True)
                if self._mode == self._MODE_TOOL:
                    self._pump_tool_fsm(out, eof=True)
                    self._close_current_tool(out)
                self._mode = self._MODE_CONTENT
                self._pending_leading_ws = True
                continue

            # Regular BPE token -> append raw bytes for UTF-8 safe decoding.
            byte_buf.extend(self._tok.decode_single_token_bytes(tid))

        flush_bytes(final_utf8=False)
        return out

    def finish(self) -> list[CanonicalDelta]:
        out: list[CanonicalDelta] = []
        tail = self._utf8.flush()
        if tail:
            self._emit_text(tail, out)
        if self._mode == self._MODE_TOOL:
            self._pump_tool_fsm(out, eof=True)
            self._close_current_tool(out)
        return out
