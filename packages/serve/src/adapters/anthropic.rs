//! Anthropic Messages API adapter (`/v1/messages` & `/v1/messages/count_tokens`).
//!
//! Designed for first-class Claude Code harness compatibility:
//!   - System blocks with `cache_control`
//!   - Extended thinking (`thinking: {type, budget_tokens}`) + `output_config.effort`
//!   - Tool definitions (`input_schema`), `tool_choice`, `tool_use` / `tool_result` (text + image)
//!   - Base64 and URL image content blocks
//!   - Exact Anthropic SSE event sequence & `stop_reason` mapping

use std::collections::BTreeMap;
use std::convert::Infallible;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{bail, Result};
use async_stream::stream;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use futures_util::StreamExt;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::adapters::{
    format_named_sse, opt_bool, opt_f32, opt_f32_none, opt_i32, opt_i32_none, short_hex_id,
    sse_response,
};
use crate::app::AppState;
use crate::ir::{
    CanonicalContentPart, CanonicalDelta, CanonicalImage, CanonicalMessage, CanonicalRequest,
    CanonicalTool, CanonicalToolCall, FinishKind, ImageSource, ReasoningEffort, Role,
};
use crate::runner::run_canonical_stream;

fn anthropic_error(status: StatusCode, err_type: &str, message: impl Into<String>) -> Response {
    (
        status,
        Json(json!({
            "type": "error",
            "error": {
                "type": err_type,
                "message": message.into(),
            }
        })),
    )
        .into_response()
}

fn sha256_prefix32(text: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(text.as_bytes());
    hex_prefix32(&hasher.finalize())
}

fn hex_prefix32(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(32);
    for b in &bytes[..16] {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn extract_image_part(block: &Value) -> Result<CanonicalContentPart> {
    let src = block.get("source").and_then(Value::as_object);
    let stype = src
        .and_then(|s| s.get("type"))
        .and_then(Value::as_str)
        .unwrap_or("base64");
    let media_type = src
        .and_then(|s| s.get("media_type"))
        .and_then(Value::as_str)
        .unwrap_or("image/png")
        .to_string();
    match stype {
        "base64" => {
            let data = src
                .and_then(|s| s.get("data"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            Ok(CanonicalContentPart::Image(CanonicalImage {
                source: ImageSource::Base64(data),
                media_type,
            }))
        }
        "url" => {
            let url = src
                .and_then(|s| s.get("url"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            Ok(CanonicalContentPart::Image(CanonicalImage {
                source: ImageSource::Url(url),
                media_type,
            }))
        }
        other => bail!("Unsupported Anthropic image source type: {other:?}"),
    }
}

fn extract_text_and_images(content: Option<&Value>) -> Result<Vec<CanonicalContentPart>> {
    let Some(content) = content else {
        return Ok(Vec::new());
    };
    if content.is_null() {
        return Ok(Vec::new());
    }
    if let Some(s) = content.as_str() {
        return Ok(if s.is_empty() {
            Vec::new()
        } else {
            vec![CanonicalContentPart::Text(s.to_string())]
        });
    }
    let mut parts = Vec::new();
    if let Some(arr) = content.as_array() {
        for blk in arr {
            if let Some(s) = blk.as_str() {
                parts.push(CanonicalContentPart::Text(s.to_string()));
            } else if blk.is_object() {
                match blk.get("type").and_then(Value::as_str) {
                    Some("text") => {
                        let txt = blk.get("text").and_then(Value::as_str).unwrap_or("");
                        parts.push(CanonicalContentPart::Text(txt.to_string()));
                    }
                    Some("image") => {
                        parts.push(extract_image_part(blk)?);
                    }
                    _ => {}
                }
            }
        }
    }
    Ok(parts)
}

/// Convert an Anthropic `/v1/messages` JSON payload into `CanonicalRequest`.
pub fn parse_anthropic_request(body: &Value, default_model: &str) -> Result<CanonicalRequest> {
    if !body.is_object() {
        bail!("Request body must be a JSON object");
    }
    let mut messages: Vec<CanonicalMessage> = Vec::new();

    // 1. System prompt (str or list of text blocks with optional cache_control).
    if let Some(sys_raw) = body.get("system") {
        if let Some(s) = sys_raw.as_str() {
            if !s.is_empty() {
                messages.push(CanonicalMessage::text(Role::System, s));
            }
        } else if let Some(arr) = sys_raw.as_array() {
            let texts: Vec<&str> = arr
                .iter()
                .filter_map(|b| {
                    if b.get("type").and_then(Value::as_str) == Some("text") {
                        b.get("text")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                    } else {
                        None
                    }
                })
                .collect();
            if !texts.is_empty() {
                messages.push(CanonicalMessage::text(Role::System, texts.join("\n\n")));
            }
        }
    }

    // 2. Conversation messages (split user tool_result blocks into canonical tool turns).
    if let Some(raw_msgs) = body.get("messages").and_then(Value::as_array) {
        for m in raw_msgs {
            let role = m.get("role").and_then(Value::as_str).unwrap_or("user");
            let content = m.get("content");
            if role == "assistant" {
                let mut text_parts = Vec::new();
                let mut reasoning_parts = Vec::new();
                let mut tool_calls = Vec::new();

                if let Some(c) = content {
                    if let Some(s) = c.as_str() {
                        if !s.is_empty() {
                            text_parts.push(CanonicalContentPart::Text(s.to_string()));
                        }
                    } else if let Some(arr) = c.as_array() {
                        for blk in arr {
                            if !blk.is_object() {
                                continue;
                            }
                            match blk.get("type").and_then(Value::as_str) {
                                Some("thinking") => {
                                    let t = blk
                                        .get("thinking")
                                        .and_then(Value::as_str)
                                        .unwrap_or("");
                                    reasoning_parts.push(t.to_string());
                                }
                                Some("text") => {
                                    let t = blk.get("text").and_then(Value::as_str).unwrap_or("");
                                    text_parts.push(CanonicalContentPart::Text(t.to_string()));
                                }
                                Some("tool_use") => {
                                    let id = blk
                                        .get("id")
                                        .and_then(Value::as_str)
                                        .map(ToString::to_string)
                                        .unwrap_or_else(|| short_hex_id("toolu_", 16));
                                    let name = blk
                                        .get("name")
                                        .and_then(Value::as_str)
                                        .unwrap_or("")
                                        .to_string();
                                    let input = blk
                                        .get("input")
                                        .filter(|v| !v.is_null())
                                        .cloned()
                                        .unwrap_or_else(|| json!({}));
                                    tool_calls.push(CanonicalToolCall {
                                        id,
                                        name,
                                        arguments: input,
                                    });
                                }
                                _ => {}
                            }
                        }
                    }
                }

                let reasoning_content = if reasoning_parts.is_empty() {
                    None
                } else {
                    Some(reasoning_parts.concat())
                };
                messages.push(CanonicalMessage {
                    role: Role::Assistant,
                    content: text_parts,
                    reasoning_content,
                    tool_calls,
                    tool_call_id: None,
                    name: None,
                });
            } else if role == "user" {
                if let Some(s) = content.and_then(Value::as_str) {
                    messages.push(CanonicalMessage::text(Role::User, s));
                } else if let Some(arr) = content.and_then(Value::as_array) {
                    let mut tool_msgs = Vec::new();
                    let mut user_parts = Vec::new();
                    for blk in arr {
                        if let Some(s) = blk.as_str() {
                            user_parts.push(CanonicalContentPart::Text(s.to_string()));
                            continue;
                        }
                        if !blk.is_object() {
                            continue;
                        }
                        match blk.get("type").and_then(Value::as_str) {
                            Some("tool_result") => {
                                let mut tr_parts = extract_text_and_images(blk.get("content"))?;
                                if blk.get("is_error").and_then(Value::as_bool).unwrap_or(false) {
                                    tr_parts.insert(
                                        0,
                                        CanonicalContentPart::Text("[Tool Error]\n".to_string()),
                                    );
                                }
                                if tr_parts.is_empty() {
                                    tr_parts.push(CanonicalContentPart::Text(String::new()));
                                }
                                let tool_use_id = blk
                                    .get("tool_use_id")
                                    .and_then(Value::as_str)
                                    .unwrap_or("")
                                    .to_string();
                                tool_msgs.push(CanonicalMessage {
                                    role: Role::Tool,
                                    content: tr_parts,
                                    reasoning_content: None,
                                    tool_calls: Vec::new(),
                                    tool_call_id: Some(tool_use_id),
                                    name: None,
                                });
                            }
                            Some("text") => {
                                let txt = blk.get("text").and_then(Value::as_str).unwrap_or("");
                                user_parts.push(CanonicalContentPart::Text(txt.to_string()));
                            }
                            Some("image") => {
                                user_parts.push(extract_image_part(blk)?);
                            }
                            _ => {}
                        }
                    }
                    messages.extend(tool_msgs);
                    if !user_parts.is_empty() {
                        messages.push(CanonicalMessage {
                            role: Role::User,
                            content: user_parts,
                            reasoning_content: None,
                            tool_calls: Vec::new(),
                            tool_call_id: None,
                            name: None,
                        });
                    }
                }
            } else {
                messages.push(CanonicalMessage {
                    role: Role::User,
                    content: extract_text_and_images(content)?,
                    reasoning_content: None,
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                    name: None,
                });
            }
        }
    }

    // 3. Tools (`input_schema` -> `parameters`).
    let mut tools = Vec::new();
    if let Some(raw_tools) = body.get("tools").and_then(Value::as_array) {
        for t in raw_tools {
            let Some(name) = t.get("name").and_then(Value::as_str).filter(|s| !s.is_empty()) else {
                continue;
            };
            let description = t
                .get("description")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let parameters = t
                .get("input_schema")
                .filter(|v| v.is_object())
                .cloned()
                .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
            tools.push(CanonicalTool {
                name: name.to_string(),
                description,
                parameters,
            });
        }
    }

    // 4. Thinking configuration (`disabled`, `enabled`, `adaptive`) + `output_config.effort`.
    let mut enable_thinking: Option<bool> = None;
    let mut reasoning_effort: Option<ReasoningEffort> = None;
    let mut thinking_budget: i32 = 0;
    let mut thinking_disabled = false;

    if let Some(thinking_cfg) = body.get("thinking").filter(|v| v.is_object()) {
        let ttype = thinking_cfg
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or("enabled")
            .to_lowercase();
        if ttype == "disabled" {
            enable_thinking = Some(false);
            reasoning_effort = Some(ReasoningEffort::Off);
            thinking_disabled = true;
        } else {
            enable_thinking = Some(true);
            thinking_budget = opt_i32(thinking_cfg, "budget_tokens", 0);
            reasoning_effort = Some(if thinking_budget > 0 && thinking_budget <= 1024 {
                ReasoningEffort::Low
            } else if thinking_budget > 8192 {
                ReasoningEffort::XHigh
            } else {
                ReasoningEffort::High
            });
        }
    }

    // Explicit effort override from Claude Code (`output_config.effort`).
    // Never re-enable thinking if `thinking.type == "disabled"` was explicitly set.
    if !thinking_disabled {
        if let Some(out_cfg) = body.get("output_config").filter(|v| v.is_object()) {
            let raw_effort = out_cfg
                .get("effort")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_lowercase();
            let mapped = match raw_effort.as_str() {
                "off" | "none" => Some(ReasoningEffort::Off),
                "low" => Some(ReasoningEffort::Low),
                "medium" => Some(ReasoningEffort::Medium),
                "high" => Some(ReasoningEffort::High),
                "xhigh" | "max" => Some(ReasoningEffort::XHigh),
                _ => None,
            };
            if let Some(eff) = mapped {
                reasoning_effort = Some(eff);
                if eff == ReasoningEffort::Off {
                    enable_thinking = Some(false);
                } else if enable_thinking.is_none() {
                    enable_thinking = Some(true);
                }
            }
        }
    }

    let model = body
        .get("model")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(default_model)
        .to_string();

    let stop_sequences = body
        .get("stop_sequences")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(ToString::to_string))
                .collect()
        })
        .unwrap_or_default();

    let mut req = CanonicalRequest::new(model, messages);
    req.tools = tools;
    req.tool_choice = body.get("tool_choice").filter(|v| !v.is_null()).cloned();
    req.stream = opt_bool(body, "stream", false);
    req.temperature = opt_f32(body, "temperature", 0.0);
    req.top_p = opt_f32_none(body, "top_p");
    req.top_k = opt_i32_none(body, "top_k");
    req.max_tokens = opt_i32(body, "max_tokens", 2048);
    req.enable_thinking = enable_thinking;
    req.reasoning_effort = reasoning_effort;
    req.thinking_budget = thinking_budget;
    req.stop_sequences = stop_sequences;
    Ok(req)
}

fn map_stop_reason(reason: FinishKind) -> &'static str {
    match reason {
        FinishKind::ToolUse => "tool_use",
        FinishKind::Length => "max_tokens",
        FinishKind::StopSequence => "stop_sequence",
        _ => "end_turn",
    }
}

async fn count_tokens(State(state): State<AppState>, raw_body: Bytes) -> Response {
    let body: Value = match serde_json::from_slice(&raw_body) {
        Ok(v) => v,
        Err(e) => return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", e.to_string()),
    };
    let creq = match parse_anthropic_request(&body, &state.model_name) {
        Ok(r) => r,
        Err(e) => return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", e.to_string()),
    };
    let codec = Arc::clone(&state.codec);
    match tokio::task::spawn_blocking(move || codec.count_tokens(&creq)).await {
        Ok(Ok(n_tokens)) => Json(json!({ "input_tokens": n_tokens })).into_response(),
        Ok(Err(e)) => anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", e.to_string()),
        Err(e) => anthropic_error(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OpenBlockKind {
    Thinking,
    Text,
    ToolUse,
}

async fn create_message(State(state): State<AppState>, raw_body: Bytes) -> Response {
    let body: Value = match serde_json::from_slice(&raw_body) {
        Ok(v) => v,
        Err(e) => return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", e.to_string()),
    };
    let creq = match parse_anthropic_request(&body, &state.model_name) {
        Ok(r) => r,
        Err(e) => return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", e.to_string()),
    };

    let codec_for_enc = Arc::clone(&state.codec);
    let creq_for_enc = creq.clone();
    let encoded_prompt = match tokio::task::spawn_blocking(move || codec_for_enc.encode_request(&creq_for_enc)).await {
        Ok(Ok(enc)) => enc,
        Ok(Err(e)) => return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", e.to_string()),
        Err(e) => return anthropic_error(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()),
    };

    let msg_id = short_hex_id("msg_", 24);
    let req_id_hdr = short_hex_id("req_", 20);

    if !creq.stream {
        let mut thinking_buf = String::new();
        let mut text_buf = String::new();
        let mut tool_calls: BTreeMap<usize, (String, String, String)> = BTreeMap::new();
        let mut finish: Option<(FinishKind, usize, usize, usize, Option<String>, String)> = None;

        let mut canon_stream = run_canonical_stream(
            Arc::clone(&state.engine),
            Arc::clone(&state.codec),
            creq.clone(),
            Some(encoded_prompt),
        );
        while let Some(delta) = canon_stream.next().await {
            match delta {
                CanonicalDelta::Thinking(t) => thinking_buf.push_str(&t),
                CanonicalDelta::Text(t) => text_buf.push_str(&t),
                CanonicalDelta::ToolCallStart { index, call_id, name } => {
                    tool_calls.insert(index, (call_id, name, String::new()));
                }
                CanonicalDelta::ToolArgsDelta { index, json_delta } => {
                    if let Some(entry) = tool_calls.get_mut(&index) {
                        entry.2.push_str(&json_delta);
                    }
                }
                CanonicalDelta::Finish {
                    reason,
                    prompt_tokens,
                    cached_tokens,
                    completion_tokens,
                    stop_sequence,
                    error_message,
                } => {
                    finish = Some((
                        reason,
                        prompt_tokens,
                        cached_tokens,
                        completion_tokens,
                        stop_sequence,
                        error_message,
                    ));
                }
                CanonicalDelta::PrefillUsage { .. } | CanonicalDelta::ToolCallEnd { .. } => {}
            }
        }

        if let Some((FinishKind::Error, _, _, _, _, err_msg)) = &finish {
            return anthropic_error(StatusCode::INTERNAL_SERVER_ERROR, "api_error", err_msg.clone());
        }

        let mut content_blocks: Vec<Value> = Vec::new();
        if !thinking_buf.is_empty() {
            let sig = sha256_prefix32(&thinking_buf);
            content_blocks.push(json!({
                "type": "thinking",
                "thinking": thinking_buf,
                "signature": sig,
            }));
        }
        if !text_buf.is_empty() || (thinking_buf.is_empty() && tool_calls.is_empty()) {
            content_blocks.push(json!({
                "type": "text",
                "text": text_buf,
            }));
        }
        for (_, (call_id, name, raw_args)) in tool_calls {
            let raw = if raw_args.is_empty() { "{}" } else { &raw_args };
            let parsed_input = match serde_json::from_str::<Value>(raw) {
                Ok(v) if v.is_object() => v,
                Ok(v) => json!({ "value": v }),
                Err(_) => json!({}),
            };
            content_blocks.push(json!({
                "type": "tool_use",
                "id": call_id,
                "name": name,
                "input": parsed_input,
            }));
        }

        let (reason, prompt_tokens, cached_tokens, completion_tokens, stop_sequence, _) =
            finish.unwrap_or((FinishKind::Stop, 0, 0, 0, None, String::new()));
        let uncached_in = prompt_tokens.saturating_sub(cached_tokens);

        let resp_body = json!({
            "id": msg_id,
            "type": "message",
            "role": "assistant",
            "model": creq.model,
            "content": content_blocks,
            "stop_reason": map_stop_reason(reason),
            "stop_sequence": stop_sequence,
            "usage": {
                "input_tokens": uncached_in,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": cached_tokens,
                "output_tokens": completion_tokens,
            },
        });
        let mut resp = Json(resp_body).into_response();
        if let Ok(hv) = HeaderValue::from_str(&req_id_hdr) {
            resp.headers_mut().insert("x-request-id", hv);
        }
        return resp;
    }

    // Streaming Anthropic SSE path.
    let req_t0 = Instant::now();
    let est_prompt = encoded_prompt.prompt_tokens();
    let engine = Arc::clone(&state.engine);
    let codec = Arc::clone(&state.codec);
    let req_id_for_hdr = req_id_hdr.clone();

    let sse_stream = stream! {
        let mut started = false;
        let mut ttft_ms = 0.0f64;
        let mut block_index: i64 = -1;
        let mut open_block_kind: Option<OpenBlockKind> = None;
        let mut thinking_hasher = Sha256::new();

        let mut fin_reason = FinishKind::Stop;
        let mut fin_prompt_tokens = est_prompt;
        let mut fin_cached_tokens = 0usize;
        let mut fin_completion_tokens = 0usize;
        let mut fin_stop_sequence: Option<String> = None;
        let mut fin_error_message = String::new();

        macro_rules! emit_message_start {
            ($pt:expr, $ct:expr) => {
                if !started {
                    started = true;
                    ttft_ms = req_t0.elapsed().as_secs_f64() * 1000.0;
                    let uncached = ($pt).saturating_sub($ct);
                    yield Ok::<String, Infallible>(format_named_sse(
                        "message_start",
                        &json!({
                            "type": "message_start",
                            "message": {
                                "id": msg_id,
                                "type": "message",
                                "role": "assistant",
                                "model": creq.model,
                                "content": [],
                                "stop_reason": Value::Null,
                                "stop_sequence": Value::Null,
                                "usage": {
                                    "input_tokens": uncached,
                                    "cache_creation_input_tokens": 0,
                                    "cache_read_input_tokens": $ct,
                                    "output_tokens": 0,
                                },
                            },
                        }),
                    ));
                    yield Ok::<String, Infallible>(format_named_sse(
                        "ping",
                        &json!({ "type": "ping" }),
                    ));
                }
            };
        }

        macro_rules! close_open_block {
            () => {
                if let Some(kind) = open_block_kind.take() {
                    if kind == OpenBlockKind::Thinking {
                        let sig = hex_prefix32(&thinking_hasher.finalize_reset());
                        yield Ok::<String, Infallible>(format_named_sse(
                            "content_block_delta",
                            &json!({
                                "type": "content_block_delta",
                                "index": block_index,
                                "delta": {
                                    "type": "signature_delta",
                                    "signature": sig,
                                },
                            }),
                        ));
                    }
                    yield Ok::<String, Infallible>(format_named_sse(
                        "content_block_stop",
                        &json!({
                            "type": "content_block_stop",
                            "index": block_index,
                        }),
                    ));
                }
            };
        }

        let mut canon_stream = run_canonical_stream(
            engine,
            Arc::clone(&codec),
            creq.clone(),
            Some(encoded_prompt),
        );

        while let Some(delta) = canon_stream.next().await {
            match delta {
                CanonicalDelta::PrefillUsage {
                    prompt_tokens,
                    cached_tokens,
                } => {
                    emit_message_start!(prompt_tokens, cached_tokens);
                }
                CanonicalDelta::Thinking(txt) => {
                    emit_message_start!(est_prompt, 0);
                    if open_block_kind != Some(OpenBlockKind::Thinking) {
                        close_open_block!();
                        block_index += 1;
                        open_block_kind = Some(OpenBlockKind::Thinking);
                        thinking_hasher = Sha256::new();
                        yield Ok(format_named_sse(
                            "content_block_start",
                            &json!({
                                "type": "content_block_start",
                                "index": block_index,
                                "content_block": { "type": "thinking", "thinking": "" },
                            }),
                        ));
                    }
                    thinking_hasher.update(txt.as_bytes());
                    yield Ok(format_named_sse(
                        "content_block_delta",
                        &json!({
                            "type": "content_block_delta",
                            "index": block_index,
                            "delta": { "type": "thinking_delta", "thinking": txt },
                        }),
                    ));
                }
                CanonicalDelta::Text(txt) => {
                    emit_message_start!(est_prompt, 0);
                    if open_block_kind != Some(OpenBlockKind::Text) {
                        close_open_block!();
                        block_index += 1;
                        open_block_kind = Some(OpenBlockKind::Text);
                        yield Ok(format_named_sse(
                            "content_block_start",
                            &json!({
                                "type": "content_block_start",
                                "index": block_index,
                                "content_block": { "type": "text", "text": "" },
                            }),
                        ));
                    }
                    yield Ok(format_named_sse(
                        "content_block_delta",
                        &json!({
                            "type": "content_block_delta",
                            "index": block_index,
                            "delta": { "type": "text_delta", "text": txt },
                        }),
                    ));
                }
                CanonicalDelta::ToolCallStart { call_id, name, .. } => {
                    emit_message_start!(est_prompt, 0);
                    close_open_block!();
                    block_index += 1;
                    open_block_kind = Some(OpenBlockKind::ToolUse);
                    yield Ok(format_named_sse(
                        "content_block_start",
                        &json!({
                            "type": "content_block_start",
                            "index": block_index,
                            "content_block": {
                                "type": "tool_use",
                                "id": call_id,
                                "name": name,
                                "input": {},
                            },
                        }),
                    ));
                }
                CanonicalDelta::ToolArgsDelta { json_delta, .. } => {
                    emit_message_start!(est_prompt, 0);
                    if open_block_kind == Some(OpenBlockKind::ToolUse) {
                        yield Ok(format_named_sse(
                            "content_block_delta",
                            &json!({
                                "type": "content_block_delta",
                                "index": block_index,
                                "delta": {
                                    "type": "input_json_delta",
                                    "partial_json": json_delta,
                                },
                            }),
                        ));
                    }
                }
                CanonicalDelta::ToolCallEnd { .. } => {
                    close_open_block!();
                }
                CanonicalDelta::Finish {
                    reason,
                    prompt_tokens,
                    cached_tokens,
                    completion_tokens,
                    stop_sequence,
                    error_message,
                } => {
                    fin_reason = reason;
                    fin_prompt_tokens = prompt_tokens;
                    fin_cached_tokens = cached_tokens;
                    fin_completion_tokens = completion_tokens;
                    fin_stop_sequence = stop_sequence;
                    fin_error_message = error_message;
                }
            }
        }

        if fin_reason == FinishKind::Aborted {
            return;
        }

        if !started {
            let _ = started;
            emit_message_start!(fin_prompt_tokens, fin_cached_tokens);
        }
        let _ = started;
        close_open_block!();

        if fin_reason == FinishKind::Error {
            yield Ok(format_named_sse(
                "error",
                &json!({
                    "type": "error",
                    "error": { "type": "api_error", "message": fin_error_message },
                }),
            ));
            return;
        }

        let uncached_in = fin_prompt_tokens.saturating_sub(fin_cached_tokens);
        let total_ms = req_t0.elapsed().as_secs_f64() * 1000.0;
        let hit_pct = 100.0 * (fin_cached_tokens as f64) / (fin_prompt_tokens.max(1) as f64);
        let (eff_top_p, eff_top_k) = codec.resolve_sampling_params(&creq);
        let eff_str = creq
            .reasoning_effort
            .map(ReasoningEffort::as_str)
            .unwrap_or("default");
        println!(
            "[EdgeNG /v1/messages] effort={} budget={} temp={:.2} top_p={:.2} top_k={} \
             tools={} in={} cached={} ({:.1}%) out={} stop={} ttft={:.1}ms total={:.1}ms",
            eff_str,
            creq.thinking_budget,
            creq.temperature,
            eff_top_p,
            eff_top_k,
            creq.tools.len(),
            fin_prompt_tokens,
            fin_cached_tokens,
            hit_pct,
            fin_completion_tokens,
            map_stop_reason(fin_reason),
            ttft_ms,
            total_ms,
        );

        yield Ok(format_named_sse(
            "message_delta",
            &json!({
                "type": "message_delta",
                "delta": {
                    "stop_reason": map_stop_reason(fin_reason),
                    "stop_sequence": fin_stop_sequence,
                },
                "usage": {
                    "input_tokens": uncached_in,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": fin_cached_tokens,
                    "output_tokens": fin_completion_tokens,
                },
            }),
        ));
        yield Ok(format_named_sse(
            "message_stop",
            &json!({ "type": "message_stop" }),
        ));
    };

    sse_response(sse_stream, &[("x-request-id", req_id_for_hdr)])
}

pub fn create_anthropic_router(state: AppState) -> Router<AppState> {
    Router::new()
        .route("/v1/messages/count_tokens", post(count_tokens))
        .route("/v1/messages", post(create_message))
        .with_state(state)
}
