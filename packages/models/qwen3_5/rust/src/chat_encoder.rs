//! Qwen3.5 chat protocol encoder matching `chat_template.jinja` with
//! anti-injection segmentation and multimodal image patch expansion.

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

use crate::image_processor::QwenImageProcessor;
use crate::tokenizer::{QwenTokenizer, ENDOFTEXT_ID, IMAGE_PAD_ID, IM_END_ID};

const IM_START: &str = "<|im_start|>";
const IM_END: &str = "<|im_end|>";
const TOOL_CALL_O: &str = "<tool_call>";
const TOOL_CALL_C: &str = "</tool_call>";
const THINK_O: &str = "<think>";
const THINK_C: &str = "</think>";
const VISION_START: &str = "<|vision_start|>";
const VISION_END: &str = "<|vision_end|>";
const IMAGE_PAD: &str = "<|image_pad|>";

const XHIGH_REASONING_INST: &str =
    "Reasoning effort is set to xhigh. Please think carefully through the task, validate key \
     assumptions, consider plausible alternatives, and prioritize correctness, consistency, and \
     clarity in the final answer.";
const LOW_REASONING_INST: &str =
    "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the \
     conclusion without unnecessary elaboration.";

#[derive(Debug, Clone)]
pub struct EncodeSegment {
    pub text: String,
    pub allow_special: bool,
    pub image: Option<CanonicalImage>,
}

struct PythonJsonFormatter;

impl Formatter for PythonJsonFormatter {
    fn begin_array_value<W: ?Sized + io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> io::Result<()> {
        if first {
            Ok(())
        } else {
            writer.write_all(b", ")
        }
    }

    fn begin_object_key<W: ?Sized + io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> io::Result<()> {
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

fn py_json_dumps(val: &Value) -> String {
    let mut buf = Vec::new();
    let mut ser = serde_json::Serializer::with_formatter(&mut buf, PythonJsonFormatter);
    if val.serialize(&mut ser).is_ok() {
        String::from_utf8(buf).unwrap_or_else(|_| val.to_string())
    } else {
        val.to_string()
    }
}

/// Normalizes `(enable_thinking, reasoning_effort)` onto Qwen3.5's
/// `('xhigh', 'medium', 'low', 'off')` levels (matching `chat_template.jinja`).
pub fn normalize_qwen35_reasoning_effort(
    enable_thinking: Option<bool>,
    reasoning_effort: Option<ReasoningEffort>,
) -> &'static str {
    if enable_thinking == Some(false) {
        return "off";
    }
    match reasoning_effort {
        Some(ReasoningEffort::XHigh) | None => "xhigh",
        Some(ReasoningEffort::High) | Some(ReasoningEffort::Medium) => "medium",
        Some(ReasoningEffort::Low) => "low",
        Some(ReasoningEffort::Off) => "off",
    }
}

fn reasoning_instruction_for(effort: &str) -> &'static str {
    match effort {
        "xhigh" => XHIGH_REASONING_INST,
        "low" => LOW_REASONING_INST,
        _ => "",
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

/// Renders `CanonicalRequest` into Qwen3.5 token IDs + aligned `PreprocessedImage`s.
pub struct Qwen35ChatEncoder {
    tok: Arc<QwenTokenizer>,
    img_proc: Option<Arc<QwenImageProcessor>>,
    seg_cache: Mutex<LruCache<(String, bool), Vec<i32>>>,
}

impl Qwen35ChatEncoder {
    pub fn new(
        tok: Arc<QwenTokenizer>,
        img_proc: Option<Arc<QwenImageProcessor>>,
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

    fn trim_segments(segs: &mut [EncodeSegment]) {
        for s in segs.iter_mut() {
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
        for s in segs.iter_mut().rev() {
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
    }

    fn render_tools_block(
        segs: &mut Vec<EncodeSegment>,
        tools: &[CanonicalTool],
        tool_choice: Option<&Value>,
    ) {
        Self::sp(
            segs,
            "# Tools\n\nYou have access to the following functions:\n\n<tools>",
        );
        for t in tools {
            Self::sp(segs, "\n");
            let schema_obj = json!({
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                },
            });
            Self::dt(segs, py_json_dumps(&schema_obj));
        }
        Self::sp(
            segs,
            "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n",
        );
        Self::sp(segs, format!("{TOOL_CALL_O}\n"));
        Self::dt(
            segs,
            "<function=example_function_name>\n\
             <parameter=example_parameter_1>\n\
             value_1\n\
             </parameter>\n\
             <parameter=example_parameter_2>\n\
             This is the value for the second parameter\n\
             that can span\n\
             multiple lines\n\
             </parameter>\n\
             </function>\n",
        );
        Self::sp(
            segs,
            format!(
                "{TOOL_CALL_C}\n\n<IMPORTANT>\nReminder:\n\
                 - Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within {TOOL_CALL_O}{TOOL_CALL_C} XML tags\n\
                 - Required parameters MUST be specified\n\
                 - You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n\
                 - If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n\
                 </IMPORTANT>"
            ),
        );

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

    fn render_tool_call(segs: &mut Vec<EncodeSegment>, tc: &CanonicalToolCall, prefix: &str) {
        let pairs = normalize_arguments(&tc.arguments);
        let mut body = format!("<function={}>\n", tc.name);
        for (k, v) in pairs {
            body.push_str(&format!("<parameter={k}>\n{}\n</parameter>\n", as_text(&v)));
        }
        body.push_str("</function>\n");
        Self::sp(segs, format!("{prefix}{TOOL_CALL_O}\n"));
        Self::dt(segs, body);
        Self::sp(segs, TOOL_CALL_C);
    }

    fn plain_text_of(m: &CanonicalMessage) -> String {
        let mut s = String::new();
        for p in &m.content {
            if let CanonicalContentPart::Text(t) = p {
                s.push_str(t);
            }
        }
        s
    }

    pub fn build_segments(&self, req: &CanonicalRequest) -> (Vec<EncodeSegment>, &'static str) {
        let effort = normalize_qwen35_reasoning_effort(req.enable_thinking, req.reasoning_effort);
        let reasoning_inst = reasoning_instruction_for(effort);

        let tc_none = req.tool_choice.as_ref().map_or(false, |tc| {
            tc.as_str() == Some("none") || tc.get("type").and_then(Value::as_str) == Some("none")
        });
        let active_tools: &[CanonicalTool] = if tc_none { &[] } else { &req.tools };
        let msgs = &req.messages;

        let mut segs: Vec<EncodeSegment> = Vec::new();

        // 1. System turn (tools + reasoning_instructions + optional system message)
        let first_sys = msgs.first().filter(|m| m.role == Role::System);
        if !active_tools.is_empty() {
            Self::sp(&mut segs, format!("{IM_START}system\n"));
            if !reasoning_inst.is_empty() {
                Self::sp(&mut segs, format!("{reasoning_inst}\n\n"));
            }
            Self::render_tools_block(&mut segs, active_tools, req.tool_choice.as_ref());
            if let Some(sys_m) = first_sys {
                let mut sys_segs = Vec::new();
                Self::render_parts(&mut sys_segs, &sys_m.content);
                Self::trim_segments(&mut sys_segs);
                if sys_segs.iter().any(|s| !s.text.is_empty()) {
                    Self::sp(&mut segs, "\n\n");
                    segs.extend(sys_segs);
                }
            }
            Self::sp(&mut segs, format!("{IM_END}\n"));
        } else if let Some(sys_m) = first_sys {
            let mut sys_segs = Vec::new();
            Self::render_parts(&mut sys_segs, &sys_m.content);
            Self::trim_segments(&mut sys_segs);
            let has_sys = sys_segs.iter().any(|s| !s.text.is_empty());
            if has_sys || !reasoning_inst.is_empty() {
                Self::sp(&mut segs, format!("{IM_START}system\n"));
                if !reasoning_inst.is_empty() {
                    Self::sp(&mut segs, reasoning_inst);
                    if has_sys {
                        Self::sp(&mut segs, "\n\n");
                    }
                }
                segs.extend(sys_segs);
                Self::sp(&mut segs, format!("{IM_END}\n"));
            }
        } else if !reasoning_inst.is_empty() {
            Self::sp(&mut segs, format!("{IM_START}system\n{reasoning_inst}{IM_END}\n"));
        }

        // Locate last real user query for preserve_thinking=false filtering.
        let mut last_query_index = msgs.len().saturating_sub(1);
        for idx in (0..msgs.len()).rev() {
            if msgs[idx].role == Role::User {
                let t = Self::plain_text_of(&msgs[idx]);
                let trimmed = t.trim();
                if !(trimmed.starts_with("<tool_response>") && trimmed.ends_with("</tool_response>"))
                {
                    last_query_index = idx;
                    break;
                }
            }
        }

        // 2. Conversation turns
        let n = msgs.len();
        for (idx, m) in msgs.iter().enumerate() {
            match m.role {
                Role::System => {
                    // Already rendered above if idx == 0.
                }
                Role::User => {
                    Self::sp(&mut segs, format!("{IM_START}user\n"));
                    let mut csegs = Vec::new();
                    Self::render_parts(&mut csegs, &m.content);
                    Self::trim_segments(&mut csegs);
                    segs.extend(csegs);
                    Self::sp(&mut segs, format!("{IM_END}\n"));
                }
                Role::Assistant => {
                    let reasoning_txt = m.reasoning_content.as_deref().unwrap_or("").trim();
                    let keep_think = req.preserve_thinking || idx > last_query_index;
                    let mut csegs = Vec::new();
                    Self::render_parts(&mut csegs, &m.content);
                    Self::trim_segments(&mut csegs);
                    let has_content = csegs.iter().any(|s| !s.text.is_empty());

                    Self::sp(&mut segs, format!("{IM_START}assistant\n"));
                    if keep_think {
                        Self::sp(&mut segs, format!("{THINK_O}\n"));
                        Self::dt(&mut segs, reasoning_txt);
                        Self::sp(&mut segs, format!("\n{THINK_C}\n\n"));
                    }
                    segs.extend(csegs);

                    for (ti, tc) in m.tool_calls.iter().enumerate() {
                        let pfx = if ti == 0 {
                            if has_content { "\n\n" } else { "" }
                        } else {
                            "\n"
                        };
                        Self::render_tool_call(&mut segs, tc, pfx);
                    }
                    Self::sp(&mut segs, format!("{IM_END}\n"));
                }
                Role::Tool => {
                    let prev_is_tool = idx > 0 && msgs[idx - 1].role == Role::Tool;
                    let next_is_tool = idx + 1 < n && msgs[idx + 1].role == Role::Tool;
                    if !prev_is_tool {
                        Self::sp(&mut segs, format!("{IM_START}user"));
                    }
                    Self::sp(&mut segs, "\n<tool_response>\n");
                    let mut csegs = Vec::new();
                    Self::render_parts(&mut csegs, &m.content);
                    Self::trim_segments(&mut csegs);
                    segs.extend(csegs);
                    Self::sp(&mut segs, "\n</tool_response>");
                    if !next_is_tool {
                        Self::sp(&mut segs, format!("{IM_END}\n"));
                    }
                }
            }
        }

        // 3. Generation prompt matching chat_template.jinja:
        //    thinking on  -> `<|im_start|>assistant\n<think>\n`
        //    thinking off -> `<|im_start|>assistant\n<think>\n\n</think>\n\n`
        Self::sp(&mut segs, format!("{IM_START}assistant\n"));
        if effort == "off" {
            Self::sp(&mut segs, format!("{THINK_O}\n\n{THINK_C}\n\n"));
        } else {
            Self::sp(&mut segs, format!("{THINK_O}\n"));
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
                    bail!("Image input supplied but QwenImageProcessor is unavailable");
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
