//! Qwen4 chat protocol encoder with anti-injection segments and multimodal expansion.

use std::collections::HashMap;
use std::io;
use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex};

use anyhow::{bail, Result};
use edgeng_serve::ir::{
    CanonicalContentPart, CanonicalImage, CanonicalMessage, CanonicalRequest, CanonicalTool,
    CanonicalToolCall, EncodedPrompt, PreprocessedImage, ReasoningEffort, Role,
};
use lru::LruCache;
use serde::Serialize;
use serde_json::ser::Formatter;
use serde_json::{json, Value};

use crate::image_processor::Qwen4ImageProcessor;
use crate::tokenizer::{Qwen4Tokenizer, ENDOFTEXT_ID, IMAGE_PAD_ID, IM_END_ID};

const IM_START: &str = "<|im_start|>";
const IM_END: &str = "<|im_end|>";
const TOOL_CALL_O: &str = "<tool_call>";
const TOOL_CALL_C: &str = "</tool_call>";
const THINK_O: &str = "<think>";
const THINK_C: &str = "</think>";
const VISION_START: &str = "<|vision_start|>";
const VISION_END: &str = "<|vision_end|>";
const IMAGE_PAD: &str = "<|image_pad|>";

#[derive(Debug, Clone)]
pub struct EncodeSegment {
    pub text: String,
    pub allow_special: bool,
    pub image: Option<CanonicalImage>,
}

/// Formatter matching Python `json.dumps(..., ensure_ascii=False)` (`", "` and `": "`).
struct PythonJsonFormatter;

impl Formatter for PythonJsonFormatter {
    fn begin_array_value<W: ?Sized + io::Write>(&mut self, writer: &mut W, first: bool) -> io::Result<()> {
        if first {
            Ok(())
        } else {
            writer.write_all(b", ")
        }
    }

    fn begin_object_key<W: ?Sized + io::Write>(&mut self, writer: &mut W, first: bool) -> io::Result<()> {
        if first {
            Ok(())
        } else {
            writer.write_all(b", ")
        }
    }

    fn begin_object_value<W: ?Sized + io::Write>(&mut self, writer: &mut W) -> io::Result<()> {
        writer.write_all(b": ")
    }
}

pub(crate) fn py_json_dumps(val: &Value) -> String {
    let mut buf = Vec::new();
    let mut ser = serde_json::Serializer::with_formatter(&mut buf, PythonJsonFormatter);
    if val.serialize(&mut ser).is_ok() {
        String::from_utf8(buf).unwrap_or_else(|_| val.to_string())
    } else {
        val.to_string()
    }
}

pub fn normalize_reasoning_effort(
    enable_thinking: Option<bool>,
    reasoning_effort: Option<ReasoningEffort>,
) -> &'static str {
    if enable_thinking == Some(false) {
        return "off";
    }
    match reasoning_effort {
        Some(ReasoningEffort::XHigh) => "xhigh",
        Some(ReasoningEffort::High) | Some(ReasoningEffort::Medium) => "high",
        Some(ReasoningEffort::Low) => "low",
        Some(ReasoningEffort::Off) => "off",
        None => "high",
    }
}

fn as_text(val: &Value) -> String {
    match val {
        Value::String(s) => s.clone(),
        other => py_json_dumps(other),
    }
}

fn normalize_arguments(arguments: &Value) -> Vec<(String, Value)> {
    match arguments {
        Value::Null => Vec::new(),
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return Vec::new();
            }
            match serde_json::from_str::<Value>(trimmed) {
                Ok(Value::Object(map)) => map.into_iter().collect(),
                Ok(other) => vec![(String::new(), other)],
                Err(_) => vec![(String::new(), Value::String(s.clone()))],
            }
        }
        Value::Object(map) => map.iter().map(|(k, v)| (k.clone(), v.clone())).collect(),
        other => vec![(String::new(), other.clone())],
    }
}

/// Reorder consecutive tool turns to match the preceding assistant's `tool_calls` order.
fn reorder_tool_results(messages: Vec<CanonicalMessage>) -> Vec<CanonicalMessage> {
    let mut out = Vec::with_capacity(messages.len());
    let mut id_pos: HashMap<String, usize> = HashMap::new();
    let mut i = 0;
    let n = messages.len();

    while i < n {
        if messages[i].role == Role::Assistant {
            id_pos.clear();
            for (idx, tc) in messages[i].tool_calls.iter().enumerate() {
                id_pos.insert(tc.id.clone(), idx);
            }
            out.push(messages[i].clone());
            i += 1;
            continue;
        }
        if messages[i].role != Role::Tool {
            out.push(messages[i].clone());
            i += 1;
            continue;
        }

        let mut run: Vec<(Option<usize>, usize, CanonicalMessage)> = Vec::new();
        let mut unresolved = false;
        let mut off = 0usize;
        while i < n && messages[i].role == Role::Tool {
            let tm = messages[i].clone();
            let pos = id_pos.get(tm.tool_call_id.as_deref().unwrap_or("")).copied();
            if pos.is_none() {
                unresolved = true;
            }
            run.push((pos, off, tm));
            off += 1;
            i += 1;
        }
        if !unresolved {
            run.sort_by_key(|(pos, o, _)| (pos.unwrap_or(0), *o));
        }
        out.extend(run.into_iter().map(|(_, _, m)| m));
    }
    out
}

/// Renders `CanonicalRequest` into Qwen4 token IDs + aligned `PreprocessedImage`s.
pub struct Qwen4ChatEncoder {
    tok: Arc<Qwen4Tokenizer>,
    img_proc: Option<Arc<Qwen4ImageProcessor>>,
    seg_cache: Mutex<LruCache<(String, bool), Vec<i32>>>,
}

impl Qwen4ChatEncoder {
    pub fn new(
        tok: Arc<Qwen4Tokenizer>,
        img_proc: Option<Arc<Qwen4ImageProcessor>>,
        seg_cache_entries: usize,
    ) -> Self {
        let cap = NonZeroUsize::new(seg_cache_entries.max(1)).expect("non-zero");
        Self {
            tok,
            img_proc,
            seg_cache: Mutex::new(LruCache::new(cap)),
        }
    }

    fn tokenize_cached(&self, text: &str, allow_special: bool) -> Vec<i32> {
        if text.chars().count() < 256 {
            return self.tok.tokenize_segment(text, allow_special);
        }
        let key = (text.to_string(), allow_special);
        {
            let mut cache = self.seg_cache.lock().expect("seg_cache mutex poisoned");
            if let Some(hit) = cache.get(&key) {
                return hit.clone();
            }
        }
        let ids = self.tok.tokenize_segment(text, allow_special);
        {
            let mut cache = self.seg_cache.lock().expect("seg_cache mutex poisoned");
            cache.put(key, ids.clone());
        }
        ids
    }

    fn sp(segs: &mut Vec<EncodeSegment>, text: impl Into<String>) {
        let t = text.into();
        if !t.is_empty() {
            segs.push(EncodeSegment {
                text: t,
                allow_special: true,
                image: None,
            });
        }
    }

    fn dt(segs: &mut Vec<EncodeSegment>, text: impl Into<String>) {
        let t = text.into();
        if !t.is_empty() {
            segs.push(EncodeSegment {
                text: t,
                allow_special: false,
                image: None,
            });
        }
    }

    fn render_parts(segs: &mut Vec<EncodeSegment>, parts: &[CanonicalContentPart]) {
        for p in parts {
            match p {
                CanonicalContentPart::Text(txt) => Self::dt(segs, txt.clone()),
                CanonicalContentPart::Image(img) => {
                    Self::sp(segs, VISION_START);
                    segs.push(EncodeSegment {
                        text: IMAGE_PAD.to_string(),
                        allow_special: true,
                        image: Some(img.clone()),
                    });
                    Self::sp(segs, VISION_END);
                }
            }
        }
    }

    fn render_tools_block(
        segs: &mut Vec<EncodeSegment>,
        tools: &[CanonicalTool],
        tool_choice: Option<&Value>,
    ) {
        Self::sp(
            segs,
            "# Tools\n\n\
             You may call one or more functions to assist with the user query.\n\n\
             You are provided with function signatures within <tools></tools> XML tags:\n\
             <tools>\n",
        );
        for t in tools {
            let schema_obj = json!({
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                },
            });
            Self::dt(segs, py_json_dumps(&schema_obj));
            Self::sp(segs, "\n");
        }
        Self::sp(
            segs,
            "</tools>\n\nIf you choose to call a function, use exactly this format:\n",
        );
        Self::sp(segs, format!("{TOOL_CALL_O}\n"));
        Self::dt(
            segs,
            "<function={function-name}>\n\
             <parameter={parameter-name}>\n\
             {parameter-value}\n\
             </parameter>\n\
             </function>\n",
        );
        Self::sp(segs, TOOL_CALL_C);

        // Optional tool_choice enforcement hint.
        if let Some(tc) = tool_choice {
            let is_required = tc.as_str() == Some("required")
                || tc.get("type").and_then(Value::as_str) == Some("any");
            if is_required {
                Self::sp(segs, "\n\nYou must call at least one of the provided functions.");
            } else if tc.is_object() {
                let forced_name = match tc.get("type").and_then(Value::as_str) {
                    Some("tool") => tc.get("name").and_then(Value::as_str).unwrap_or(""),
                    Some("function") => tc
                        .get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(Value::as_str)
                        .unwrap_or(""),
                    _ => "",
                };
                if !forced_name.is_empty() {
                    Self::sp(segs, "\n\nYou must call the function ");
                    Self::dt(segs, forced_name);
                    Self::sp(segs, ".");
                }
            }
        }
    }

    fn render_tool_call(segs: &mut Vec<EncodeSegment>, tc: &CanonicalToolCall) {
        let pairs = normalize_arguments(&tc.arguments);
        let mut body = format!("<function={}>\n", tc.name);
        for (k, v) in pairs {
            body.push_str(&format!("<parameter={k}>\n{}\n</parameter>\n", as_text(&v)));
        }
        body.push_str("</function>\n");
        Self::sp(segs, format!("{TOOL_CALL_O}\n"));
        Self::dt(segs, body);
        Self::sp(segs, TOOL_CALL_C);
    }

    pub fn build_segments(&self, req: &CanonicalRequest) -> (Vec<EncodeSegment>, &'static str) {
        let effort = normalize_reasoning_effort(req.enable_thinking, req.reasoning_effort);
        let mut msgs = req.messages.clone();

        // Respect preserve_thinking=false: drop reasoning before the last user turn.
        if !req.preserve_thinking {
            if let Some(last_user) = msgs.iter().rposition(|m| m.role == Role::User) {
                for (idx, m) in msgs.iter_mut().enumerate() {
                    if idx < last_user && m.role == Role::Assistant {
                        m.reasoning_content = None;
                    }
                }
            }
        }

        msgs = reorder_tool_results(msgs);

        // Prepend official Qwen4 reasoning effort system turn (matches encoding_qwen4.py).
        msgs.insert(
            0,
            CanonicalMessage::text(Role::System, format!("Reasoning effort is set to {effort}.")),
        );

        let tc_none = req.tool_choice.as_ref().map_or(false, |tc| {
            tc.as_str() == Some("none") || tc.get("type").and_then(Value::as_str) == Some("none")
        });
        let active_tools: &[CanonicalTool] = if tc_none { &[] } else { &req.tools };

        let mut segs: Vec<EncodeSegment> = Vec::new();
        for (idx, m) in msgs.iter().enumerate() {
            match m.role {
                Role::System => {
                    Self::sp(&mut segs, format!("{IM_START}system\n"));
                    let mut content_segs = Vec::new();
                    Self::render_parts(&mut content_segs, &m.content);
                    let has_text = content_segs.iter().any(|s| !s.text.is_empty());
                    segs.extend(content_segs);
                    if !active_tools.is_empty() && idx == 0 {
                        if has_text {
                            Self::sp(&mut segs, "\n\n");
                        }
                        Self::render_tools_block(&mut segs, active_tools, req.tool_choice.as_ref());
                    }
                    Self::sp(&mut segs, format!("{IM_END}\n"));
                }
                Role::User => {
                    Self::sp(&mut segs, format!("{IM_START}user\n"));
                    Self::render_parts(&mut segs, &m.content);
                    Self::sp(&mut segs, format!("{IM_END}\n"));
                }
                Role::Tool => {
                    Self::sp(&mut segs, format!("{IM_START}tool\n"));
                    Self::render_parts(&mut segs, &m.content);
                    Self::sp(&mut segs, format!("\n{IM_END}\n"));
                }
                Role::Assistant => {
                    Self::sp(&mut segs, format!("{IM_START}assistant\n"));
                    let reasoning_txt = m.reasoning_content.as_deref().unwrap_or("").trim();
                    Self::sp(&mut segs, THINK_O);
                    Self::dt(&mut segs, reasoning_txt);
                    Self::sp(&mut segs, THINK_C);

                    let mut content_segs = Vec::new();
                    Self::render_parts(&mut content_segs, &m.content);
                    for s in &mut content_segs {
                        if s.text.is_empty() {
                            continue;
                        }
                        if s.allow_special {
                            break;
                        }
                        s.text = s.text.trim_start().to_string();
                        if !s.text.is_empty() {
                            break;
                        }
                    }
                    for s in content_segs.iter_mut().rev() {
                        if s.text.is_empty() {
                            continue;
                        }
                        if s.allow_special {
                            break;
                        }
                        s.text = s.text.trim_end().to_string();
                        if !s.text.is_empty() {
                            break;
                        }
                    }
                    segs.extend(content_segs);

                    for tc in &m.tool_calls {
                        Self::render_tool_call(&mut segs, tc);
                    }
                    Self::sp(&mut segs, format!("{IM_END}\n"));
                }
            }
        }

        // Generation prompt: `<|im_start|>assistant\n<think>` (or `<think></think>` if off).
        Self::sp(&mut segs, format!("{IM_START}assistant\n{THINK_O}"));
        if effort == "off" {
            Self::sp(&mut segs, THINK_C);
        }
        (segs, effort)
    }

    pub fn encode(&self, req: &CanonicalRequest) -> Result<EncodedPrompt> {
        let (segs, effort) = self.build_segments(req);
        let mut token_ids: Vec<i32> = Vec::new();
        let mut images: Vec<PreprocessedImage> = Vec::new();

        for seg in segs {
            if let Some(img) = seg.image {
                let Some(proc) = &self.img_proc else {
                    bail!("Image input supplied but Qwen4ImageProcessor is unavailable");
                };
                let (pixels_bf16, grid_thw, num_llm_tokens, img_hash) = proc.preprocess(&img)?;
                let offset = token_ids.len() as i32;
                token_ids.extend(std::iter::repeat_n(IMAGE_PAD_ID, num_llm_tokens as usize));
                images.push(PreprocessedImage {
                    image_hash: img_hash,
                    grid_thw,
                    token_offset: offset,
                    num_tokens: num_llm_tokens,
                    pixels_bf16,
                });
            } else {
                token_ids.extend(self.tokenize_cached(&seg.text, seg.allow_special));
            }
        }

        Ok(EncodedPrompt {
            token_ids,
            images,
            stop_token_ids: vec![IM_END_ID, ENDOFTEXT_ID],
            initial_in_thinking: effort != "off",
        })
    }
}
