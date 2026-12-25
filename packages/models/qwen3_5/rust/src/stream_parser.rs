//! Token-ID + Incremental Qwen-family XML `<tool_call>` -> JSON streaming parser.

use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use edgeng_serve::codec::StreamParser;
use edgeng_serve::ir::{CanonicalDelta, CanonicalTool};
use regex::Regex;
use serde_json::{Map, Value};
use uuid::Uuid;

use crate::tokenizer::{
    IncrementalUtf8Decoder, QwenTokenizer, ENDOFTEXT_ID, IM_END_ID, THINK_CLOSE_ID, THINK_OPEN_ID,
    TOOL_CALL_CLOSE_ID, TOOL_CALL_OPEN_ID,
};

const END_PARAM_TAIL: usize = 14; // len("\r\n</parameter>")

fn func_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"<function=(?P<name>[^\r\n>]+)>\r?\n").unwrap())
}

fn param_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"<parameter=(?P<key>[^\r\n>]+)>\r?\n").unwrap())
}

fn end_param_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\r?\n</parameter>").unwrap())
}

fn end_func_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"</function>").unwrap())
}

fn schema_type(schema: Option<&Value>) -> Option<String> {
    let obj = schema?.as_object()?;
    if let Some(direct) = obj.get("type") {
        if let Some(s) = direct.as_str() {
            return Some(s.to_lowercase());
        }
        if let Some(arr) = direct.as_array() {
            for item in arr {
                if let Some(s) = item.as_str() {
                    if s != "null" {
                        return Some(s.to_lowercase());
                    }
                }
            }
            return Some("null".to_string());
        }
    }
    for union_key in ["anyOf", "oneOf"] {
        if let Some(choices) = obj.get(union_key).and_then(Value::as_array) {
            for c in choices {
                if let Some(t) = schema_type(Some(c)) {
                    if t != "null" {
                        return Some(t);
                    }
                }
            }
            return None;
        }
    }
    if obj.contains_key("properties") {
        return Some("object".to_string());
    }
    if obj.contains_key("items") {
        return Some("array".to_string());
    }
    if let Some(enum_vals) = obj.get("enum").and_then(Value::as_array) {
        let vals: Vec<&Value> = enum_vals.iter().filter(|v| !v.is_null()).collect();
        if vals.is_empty() {
            return Some("null".to_string());
        }
        if vals.iter().all(|v| v.is_string()) {
            return Some("string".to_string());
        }
        if vals.iter().all(|v| v.is_boolean()) {
            return Some("boolean".to_string());
        }
        if vals.iter().all(|v| v.is_i64() || v.is_u64()) {
            return Some("integer".to_string());
        }
        if vals.iter().all(|v| v.is_number()) {
            return Some("number".to_string());
        }
    }
    None
}

fn decode_value(raw: &str, schema: Option<&Value>) -> Value {
    let kind = schema_type(schema);
    if kind.as_deref() == Some("string") {
        return Value::String(raw.to_string());
    }
    let Ok(val) = serde_json::from_str::<Value>(raw) else {
        return Value::String(raw.to_string());
    };
    match kind.as_deref() {
        Some("integer") => {
            if val.is_i64() || val.is_u64() {
                return val;
            }
            if let Some(f) = val.as_f64() {
                if f.fract() == 0.0 && f.is_finite() {
                    return Value::Number((f as i64).into());
                }
            }
            Value::String(raw.to_string())
        }
        Some("number") => {
            if val.is_number() {
                val
            } else {
                Value::String(raw.to_string())
            }
        }
        Some("boolean") => {
            if val.is_boolean() {
                val
            } else {
                Value::String(raw.to_string())
            }
        }
        Some("object") => {
            if val.is_object() {
                val
            } else {
                Value::String(raw.to_string())
            }
        }
        Some("array") => {
            if val.is_array() {
                val
            } else {
                Value::String(raw.to_string())
            }
        }
        Some("null") => {
            if val.is_null() {
                Value::Null
            } else {
                Value::String(raw.to_string())
            }
        }
        _ => val,
    }
}

fn json_escape_inner(s: &str) -> String {
    let quoted = serde_json::to_string(s).unwrap_or_else(|_| "\"\"".to_string());
    quoted[1..quoted.len() - 1].to_string()
}

fn json_quote(s: &str) -> String {
    serde_json::to_string(s).unwrap_or_else(|_| "\"\"".to_string())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TopMode {
    Think,
    Content,
    Tool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ToolState {
    WaitFunc,
    BetweenParams,
    ParamString,
    ParamTyped,
    WaitClose,
}

/// Stateful token-ID + incremental XML tool call parser shared by Qwen3.5 & Qwen4.
pub struct QwenStreamParser {
    tok: Arc<QwenTokenizer>,
    tool_schemas: HashMap<String, Map<String, Value>>,
    utf8: IncrementalUtf8Decoder,
    mode: TopMode,
    pending_leading_ws: bool,
    emitted_content: bool,

    tool_count: usize,
    cur_tool_idx: usize,
    cur_tool_name: String,
    cur_tool_started: bool,
    cur_tool_closed: bool,
    t_state: ToolState,
    t_buf: String,
    cur_param_key: String,
    cur_param_comma: &'static str,
    cur_param_count: usize,
}

impl QwenStreamParser {
    pub fn new(
        tok: Arc<QwenTokenizer>,
        tools: &[CanonicalTool],
        initial_in_thinking: bool,
    ) -> Self {
        let mut tool_schemas = HashMap::new();
        for t in tools {
            let props = t
                .parameters
                .get("properties")
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default();
            tool_schemas.insert(t.name.clone(), props);
        }
        Self {
            tok,
            tool_schemas,
            utf8: IncrementalUtf8Decoder::new(),
            mode: if initial_in_thinking {
                TopMode::Think
            } else {
                TopMode::Content
            },
            pending_leading_ws: !initial_in_thinking,
            emitted_content: false,
            tool_count: 0,
            cur_tool_idx: 0,
            cur_tool_name: String::new(),
            cur_tool_started: false,
            cur_tool_closed: false,
            t_state: ToolState::WaitFunc,
            t_buf: String::new(),
            cur_param_key: String::new(),
            cur_param_comma: "",
            cur_param_count: 0,
        }
    }

    fn emit_text(&mut self, text: &str, out: &mut Vec<CanonicalDelta>) {
        if text.is_empty() {
            return;
        }
        match self.mode {
            TopMode::Think => out.push(CanonicalDelta::Thinking(text.to_string())),
            TopMode::Content => {
                if self.pending_leading_ws && !self.emitted_content {
                    let stripped = text.trim_start_matches(['\r', '\n']);
                    if stripped.is_empty() {
                        return;
                    }
                    self.pending_leading_ws = false;
                    self.emitted_content = true;
                    out.push(CanonicalDelta::Text(stripped.to_string()));
                } else {
                    self.emitted_content = true;
                    out.push(CanonicalDelta::Text(text.to_string()));
                }
            }
            TopMode::Tool => {
                self.t_buf.push_str(text);
                self.pump_tool_fsm(out, false);
            }
        }
    }

    fn close_current_tool(&mut self, out: &mut Vec<CanonicalDelta>) {
        if self.cur_tool_started && !self.cur_tool_closed {
            out.push(CanonicalDelta::ToolArgsDelta {
                index: self.cur_tool_idx,
                json_delta: "}".to_string(),
            });
            out.push(CanonicalDelta::ToolCallEnd {
                index: self.cur_tool_idx,
            });
            self.cur_tool_closed = true;
        }
    }

    fn pump_tool_fsm(&mut self, out: &mut Vec<CanonicalDelta>, eof: bool) {
        loop {
            match self.t_state {
                ToolState::WaitFunc => {
                    let Some(caps) = func_re().captures(&self.t_buf) else {
                        return;
                    };
                    let full = caps.get(0).unwrap();
                    let name = caps.name("name").unwrap().as_str().trim().to_string();
                    self.t_buf.drain(..full.end());

                    self.cur_tool_idx = self.tool_count;
                    self.tool_count += 1;
                    self.cur_tool_name = name.clone();
                    self.cur_tool_started = true;
                    self.cur_tool_closed = false;
                    self.cur_param_count = 0;

                    let hex = Uuid::new_v4().simple().to_string();
                    let call_id = format!("toolu_{}", &hex[..20]);
                    out.push(CanonicalDelta::ToolCallStart {
                        index: self.cur_tool_idx,
                        call_id,
                        name,
                    });
                    out.push(CanonicalDelta::ToolArgsDelta {
                        index: self.cur_tool_idx,
                        json_delta: "{".to_string(),
                    });
                    self.t_state = ToolState::BetweenParams;
                }
                ToolState::BetweenParams => {
                    let trimmed_len =
                        self.t_buf.len() - self.t_buf.trim_start_matches(['\r', '\n']).len();
                    if trimmed_len > 0 {
                        self.t_buf.drain(..trimmed_len);
                    }
                    let m_param = param_re().captures(&self.t_buf);
                    let m_end = end_func_re().find(&self.t_buf);

                    let param_start = m_param.as_ref().map(|c| c.get(0).unwrap().start());
                    if let Some(end_m) = m_end {
                        if param_start.map_or(true, |ps| end_m.start() < ps) {
                            let end_pos = end_m.end();
                            self.t_buf.drain(..end_pos);
                            self.close_current_tool(out);
                            self.t_state = ToolState::WaitClose;
                            return;
                        }
                    }

                    if let Some(caps) = m_param {
                        let full = caps.get(0).unwrap();
                        let key = caps.name("key").unwrap().as_str().to_string();
                        let end_pos = full.end();
                        self.t_buf.drain(..end_pos);

                        self.cur_param_key = key.clone();
                        let comma = if self.cur_param_count > 0 { "," } else { "" };
                        self.cur_param_count += 1;

                        let kind = self
                            .tool_schemas
                            .get(&self.cur_tool_name)
                            .and_then(|props| props.get(&key))
                            .and_then(|s| schema_type(Some(s)));
                        if kind.as_deref() == Some("string") {
                            let key_prefix = format!("{comma}{}:\"", json_quote(&key));
                            out.push(CanonicalDelta::ToolArgsDelta {
                                index: self.cur_tool_idx,
                                json_delta: key_prefix,
                            });
                            self.t_state = ToolState::ParamString;
                        } else {
                            self.cur_param_comma = comma;
                            self.t_state = ToolState::ParamTyped;
                        }
                    } else {
                        return;
                    }
                }
                ToolState::ParamString => {
                    if let Some(m_end) = end_param_re().find(&self.t_buf) {
                        let start = m_end.start();
                        let end = m_end.end();
                        let val_chunk = self.t_buf[..start].to_string();
                        self.t_buf.drain(..end);
                        let delta_str = format!("{}\"", json_escape_inner(&val_chunk));
                        out.push(CanonicalDelta::ToolArgsDelta {
                            index: self.cur_tool_idx,
                            json_delta: delta_str,
                        });
                        self.t_state = ToolState::BetweenParams;
                    } else if eof {
                        let rest = std::mem::take(&mut self.t_buf);
                        let delta_str = format!("{}\"", json_escape_inner(&rest));
                        out.push(CanonicalDelta::ToolArgsDelta {
                            index: self.cur_tool_idx,
                            json_delta: delta_str,
                        });
                        self.t_state = ToolState::BetweenParams;
                        return;
                    } else if self.t_buf.len() > END_PARAM_TAIL {
                        let mut split = self.t_buf.len() - END_PARAM_TAIL;
                        while split > 0 && !self.t_buf.is_char_boundary(split) {
                            split -= 1;
                        }
                        if split == 0 {
                            return;
                        }
                        let safe = self.t_buf[..split].to_string();
                        self.t_buf.drain(..split);
                        out.push(CanonicalDelta::ToolArgsDelta {
                            index: self.cur_tool_idx,
                            json_delta: json_escape_inner(&safe),
                        });
                        return;
                    } else {
                        return;
                    }
                }
                ToolState::ParamTyped => {
                    if let Some(m_end) = end_param_re().find(&self.t_buf) {
                        let start = m_end.start();
                        let end = m_end.end();
                        let raw_val = self.t_buf[..start].to_string();
                        self.t_buf.drain(..end);
                        let schema = self
                            .tool_schemas
                            .get(&self.cur_tool_name)
                            .and_then(|props| props.get(&self.cur_param_key));
                        let decoded = decode_value(&raw_val, schema);
                        let kv = format!(
                            "{}{}:{}",
                            self.cur_param_comma,
                            json_quote(&self.cur_param_key),
                            serde_json::to_string(&decoded).unwrap_or_else(|_| "null".to_string()),
                        );
                        out.push(CanonicalDelta::ToolArgsDelta {
                            index: self.cur_tool_idx,
                            json_delta: kv,
                        });
                        self.t_state = ToolState::BetweenParams;
                    } else if eof {
                        let raw_val = std::mem::take(&mut self.t_buf);
                        let schema = self
                            .tool_schemas
                            .get(&self.cur_tool_name)
                            .and_then(|props| props.get(&self.cur_param_key));
                        let decoded = decode_value(&raw_val, schema);
                        let kv = format!(
                            "{}{}:{}",
                            self.cur_param_comma,
                            json_quote(&self.cur_param_key),
                            serde_json::to_string(&decoded).unwrap_or_else(|_| "null".to_string()),
                        );
                        out.push(CanonicalDelta::ToolArgsDelta {
                            index: self.cur_tool_idx,
                            json_delta: kv,
                        });
                        self.t_state = ToolState::BetweenParams;
                        return;
                    } else {
                        return;
                    }
                }
                ToolState::WaitClose => {
                    self.t_buf.clear();
                    return;
                }
            }
        }
    }

    fn flush_bytes(
        &mut self,
        byte_buf: &mut Vec<u8>,
        final_utf8: bool,
        out: &mut Vec<CanonicalDelta>,
    ) {
        if !byte_buf.is_empty() {
            let txt = self.utf8.decode(byte_buf, false);
            byte_buf.clear();
            self.emit_text(&txt, out);
        }
        if final_utf8 {
            let tail = self.utf8.flush();
            self.emit_text(&tail, out);
        }
    }
}

impl StreamParser for QwenStreamParser {
    fn feed(&mut self, token_ids: &[i32]) -> Vec<CanonicalDelta> {
        let mut out = Vec::new();
        let mut byte_buf: Vec<u8> = Vec::new();

        for &tid in token_ids {
            if tid == IM_END_ID || tid == ENDOFTEXT_ID {
                self.flush_bytes(&mut byte_buf, true, &mut out);
                continue;
            }
            if tid == THINK_OPEN_ID {
                self.flush_bytes(&mut byte_buf, true, &mut out);
                self.mode = TopMode::Think;
                continue;
            }
            if tid == THINK_CLOSE_ID {
                self.flush_bytes(&mut byte_buf, true, &mut out);
                self.mode = TopMode::Content;
                self.pending_leading_ws = true;
                continue;
            }
            if tid == TOOL_CALL_OPEN_ID {
                self.flush_bytes(&mut byte_buf, true, &mut out);
                self.mode = TopMode::Tool;
                self.t_state = ToolState::WaitFunc;
                self.t_buf.clear();
                self.cur_tool_started = false;
                self.cur_tool_closed = false;
                continue;
            }
            if tid == TOOL_CALL_CLOSE_ID {
                self.flush_bytes(&mut byte_buf, true, &mut out);
                if self.mode == TopMode::Tool {
                    self.pump_tool_fsm(&mut out, true);
                    self.close_current_tool(&mut out);
                }
                self.mode = TopMode::Content;
                self.pending_leading_ws = true;
                continue;
            }

            byte_buf.extend_from_slice(self.tok.decode_single_token_bytes(tid));
        }

        self.flush_bytes(&mut byte_buf, false, &mut out);
        out
    }

    fn finish(&mut self) -> Vec<CanonicalDelta> {
        let mut out = Vec::new();
        let tail = self.utf8.flush();
        if !tail.is_empty() {
            self.emit_text(&tail, &mut out);
        }
        if self.mode == TopMode::Tool {
            self.pump_tool_fsm(&mut out, true);
            self.close_current_tool(&mut out);
        }
        out
    }

    fn has_tool_calls(&self) -> bool {
        self.tool_count > 0
    }
}
