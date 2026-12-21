//! OpenAI Chat Completions API adapter (`POST /v1/chat/completions`).

use std::collections::BTreeMap;
use std::convert::Infallible;
use std::sync::Arc;

use anyhow::{bail, Result};
use async_stream::stream;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use futures_util::StreamExt;
use serde_json::{json, Map, Value};

use crate::adapters::{
    opt_bool, opt_f32, opt_f32_none, opt_i32, opt_i32_none, opt_u64, short_hex_id, sse_response,
    unix_now_secs,
};
use crate::app::AppState;
use crate::ir::{
    CanonicalContentPart, CanonicalDelta, CanonicalImage, CanonicalMessage, CanonicalRequest,
    CanonicalTool, CanonicalToolCall, FinishKind, ImageSource, ReasoningEffort, Role,
};
use crate::runner::run_canonical_stream;

fn openai_error(status: StatusCode, message: impl Into<String>, err_type: &str) -> Response {
    (
        status,
        Json(json!({
            "error": {
                "message": message.into(),
                "type": err_type,
                "code": Value::Null,
            }
        })),
    )
        .into_response()
}

fn parse_image_url(url: &str) -> CanonicalImage {
    if let Some(rest) = url.strip_prefix("data:") {
        if let Some((header, b64)) = rest.split_once(";base64,") {
            let media_type = if header.is_empty() {
                "image/png"
            } else {
                header
            };
            return CanonicalImage {
                source: ImageSource::Base64(b64.to_string()),
                media_type: media_type.to_string(),
            };
        }
    }
    CanonicalImage {
        source: ImageSource::Url(url.to_string()),
        media_type: "image/png".to_string(),
    }
}

fn parse_content(content: Option<&Value>) -> Vec<CanonicalContentPart> {
    let Some(content) = content else {
        return Vec::new();
    };
    if content.is_null() {
        return Vec::new();
    }
    if let Some(s) = content.as_str() {
        return if s.is_empty() {
            Vec::new()
        } else {
            vec![CanonicalContentPart::Text(s.to_string())]
        };
    }
    let mut parts = Vec::new();
    if let Some(arr) = content.as_array() {
        for item in arr {
            if let Some(s) = item.as_str() {
                parts.push(CanonicalContentPart::Text(s.to_string()));
            } else if item.is_object() {
                match item.get("type").and_then(Value::as_str) {
                    Some("text") | Some("input_text") => {
                        let txt = item.get("text").and_then(Value::as_str).unwrap_or("");
                        parts.push(CanonicalContentPart::Text(txt.to_string()));
                    }
                    Some("image_url") => {
                        let url = match item.get("image_url") {
                            Some(Value::Object(obj)) => {
                                obj.get("url").and_then(Value::as_str).unwrap_or("")
                            }
                            Some(Value::String(s)) => s.as_str(),
                            _ => "",
                        };
                        parts.push(CanonicalContentPart::Image(parse_image_url(url)));
                    }
                    _ => {}
                }
            }
        }
    }
    parts
}

/// Convert an OpenAI `/v1/chat/completions` JSON payload into `CanonicalRequest`.
pub fn parse_openai_chat_request(body: &Value, default_model: &str) -> Result<CanonicalRequest> {
    if !body.is_object() {
        bail!("Request body must be a JSON object");
    }
    let mut messages = Vec::new();
    if let Some(raw_msgs) = body.get("messages").and_then(Value::as_array) {
        for m in raw_msgs {
            let role = Role::from_str_lossy(
                m.get("role").and_then(Value::as_str).unwrap_or("user"),
            );
            let mut tcalls = Vec::new();
            if let Some(raw_tcs) = m.get("tool_calls").and_then(Value::as_array) {
                for tc in raw_tcs {
                    if let Some(fn_obj) = tc.get("function").filter(|v| v.is_object()) {
                        let id = tc
                            .get("id")
                            .and_then(Value::as_str)
                            .map(ToString::to_string)
                            .unwrap_or_else(|| short_hex_id("call_", 16));
                        let name = fn_obj
                            .get("name")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        let arguments = fn_obj
                            .get("arguments")
                            .cloned()
                            .unwrap_or_else(|| Value::String("{}".to_string()));
                        tcalls.push(CanonicalToolCall {
                            id,
                            name,
                            arguments,
                        });
                    }
                }
            }
            let reasoning = m
                .get("reasoning_content")
                .filter(|v| !v.is_null())
                .or_else(|| m.get("reasoning").filter(|v| !v.is_null()))
                .and_then(Value::as_str)
                .map(ToString::to_string);
            let tool_call_id = m
                .get("tool_call_id")
                .and_then(Value::as_str)
                .map(ToString::to_string);
            let name = m
                .get("name")
                .and_then(Value::as_str)
                .map(ToString::to_string);

            messages.push(CanonicalMessage {
                role,
                content: parse_content(m.get("content")),
                reasoning_content: reasoning,
                tool_calls: tcalls,
                tool_call_id,
                name,
            });
        }
    }

    let mut tools = Vec::new();
    if let Some(raw_tools) = body.get("tools").and_then(Value::as_array) {
        for t in raw_tools {
            if !t.is_object() {
                continue;
            }
            let fn_obj = if t.get("type").and_then(Value::as_str) == Some("function") {
                t.get("function").unwrap_or(t)
            } else {
                t
            };
            let Some(name) = fn_obj
                .get("name")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            else {
                continue;
            };
            let description = fn_obj
                .get("description")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let parameters = fn_obj
                .get("parameters")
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

    let stop_sequences = match body.get("stop") {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|v| v.as_str().map(ToString::to_string))
            .collect(),
        _ => Vec::new(),
    };

    let max_tokens = opt_i32_none(body, "max_completion_tokens")
        .or_else(|| opt_i32_none(body, "max_tokens"))
        .unwrap_or(2048);

    let effort = match body.get("reasoning_effort").and_then(Value::as_str) {
        Some("xhigh") => Some(ReasoningEffort::XHigh),
        Some("high") | Some("medium") => Some(ReasoningEffort::High),
        Some("low") => Some(ReasoningEffort::Low),
        Some("off") => Some(ReasoningEffort::Off),
        _ => None,
    };

    let enable_thinking = body
        .get("enable_thinking")
        .and_then(Value::as_bool)
        .or_else(|| {
            body.get("chat_template_kwargs")
                .and_then(|v| v.get("enable_thinking"))
                .and_then(Value::as_bool)
        });

    let model = body
        .get("model")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(default_model)
        .to_string();

    let mut req = CanonicalRequest::new(model, messages);
    req.tools = tools;
    req.tool_choice = body.get("tool_choice").filter(|v| !v.is_null()).cloned();
    req.stream = opt_bool(body, "stream", false);
    req.temperature = opt_f32(body, "temperature", 0.0);
    req.top_p = opt_f32_none(body, "top_p");
    req.top_k = opt_i32_none(body, "top_k");
    req.max_tokens = max_tokens;
    req.enable_thinking = enable_thinking;
    req.reasoning_effort = effort;
    req.thinking_budget = opt_i32(body, "thinking_budget", 0);
    req.stop_sequences = stop_sequences;
    req.seed = opt_u64(body, "seed", 0);
    Ok(req)
}

fn map_finish_reason(reason: FinishKind) -> &'static str {
    match reason {
        FinishKind::ToolUse => "tool_calls",
        FinishKind::Length => "length",
        _ => "stop",
    }
}

async fn chat_completions(State(state): State<AppState>, raw_body: Bytes) -> Response {
    let body: Value = match serde_json::from_slice(&raw_body) {
        Ok(v) => v,
        Err(e) => {
            return openai_error(
                StatusCode::BAD_REQUEST,
                e.to_string(),
                "invalid_request_error",
            )
        }
    };
    let creq = match parse_openai_chat_request(&body, &state.model_name) {
        Ok(r) => r,
        Err(e) => {
            return openai_error(
                StatusCode::BAD_REQUEST,
                e.to_string(),
                "invalid_request_error",
            )
        }
    };

    let cmpl_id = short_hex_id("chatcmpl-", 24);
    let created = unix_now_secs();
    let include_usage = body
        .get("stream_options")
        .and_then(|v| v.get("include_usage"))
        .and_then(Value::as_bool)
        .unwrap_or(false);

    if !creq.stream {
        let mut thinking_buf = String::new();
        let mut text_buf = String::new();
        let mut tool_calls: BTreeMap<usize, (String, String, String)> = BTreeMap::new();
        let mut fin = (FinishKind::Stop, 0usize, 0usize, 0usize, String::new());

        let mut canon_stream = run_canonical_stream(
            Arc::clone(&state.engine),
            Arc::clone(&state.codec),
            creq.clone(),
            None,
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
                    error_message,
                    ..
                } => {
                    fin = (
                        reason,
                        prompt_tokens,
                        cached_tokens,
                        completion_tokens,
                        error_message,
                    );
                }
                CanonicalDelta::PrefillUsage { .. } | CanonicalDelta::ToolCallEnd { .. } => {}
            }
        }

        if fin.0 == FinishKind::Error {
            return openai_error(StatusCode::INTERNAL_SERVER_ERROR, fin.4, "server_error");
        }

        let mut msg = Map::new();
        msg.insert("role".to_string(), json!("assistant"));
        let content_val = if !text_buf.is_empty() || tool_calls.is_empty() {
            Value::String(text_buf)
        } else {
            Value::Null
        };
        msg.insert("content".to_string(), content_val);
        if !thinking_buf.is_empty() {
            msg.insert("reasoning_content".to_string(), Value::String(thinking_buf));
        }
        if !tool_calls.is_empty() {
            let tcs: Vec<Value> = tool_calls
                .into_values()
                .map(|(id, name, args)| {
                    let arg_str = if args.is_empty() { "{}".to_string() } else { args };
                    json!({
                        "id": id,
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": arg_str,
                        }
                    })
                })
                .collect();
            msg.insert("tool_calls".to_string(), Value::Array(tcs));
        }

        return Json(json!({
            "id": cmpl_id,
            "object": "chat.completion",
            "created": created,
            "model": creq.model,
            "choices": [
                {
                    "index": 0,
                    "message": Value::Object(msg),
                    "finish_reason": map_finish_reason(fin.0),
                }
            ],
            "usage": {
                "prompt_tokens": fin.1,
                "completion_tokens": fin.3,
                "total_tokens": fin.1 + fin.3,
                "prompt_tokens_details": { "cached_tokens": fin.2 },
            },
        }))
        .into_response();
    }

    let engine = Arc::clone(&state.engine);
    let codec = Arc::clone(&state.codec);
    let sse_stream = stream! {
        let make_chunk = |delta_obj: Value, finish_reason: Option<&str>, usage: Option<Value>| -> String {
            let is_empty_delta = delta_obj.as_object().map_or(true, |m| m.is_empty());
            let choices = if usage.is_some() && is_empty_delta && finish_reason.is_none() {
                json!([])
            } else {
                json!([{
                    "index": 0,
                    "delta": delta_obj,
                    "finish_reason": finish_reason,
                }])
            };
            let mut payload = Map::new();
            payload.insert("id".to_string(), json!(cmpl_id));
            payload.insert("object".to_string(), json!("chat.completion.chunk"));
            payload.insert("created".to_string(), json!(created));
            payload.insert("model".to_string(), json!(creq.model));
            payload.insert("choices".to_string(), choices);
            if let Some(u) = usage {
                payload.insert("usage".to_string(), u);
            }
            let s = serde_json::to_string(&Value::Object(payload)).unwrap_or_else(|_| "{}".to_string());
            format!("data: {s}\n\n")
        };

        yield Ok::<String, Infallible>(make_chunk(json!({ "role": "assistant", "content": "" }), None, None));

        let mut fin = (FinishKind::Stop, 0usize, 0usize, 0usize);
        let mut canon_stream = run_canonical_stream(engine, codec, creq.clone(), None);
        while let Some(delta) = canon_stream.next().await {
            match delta {
                CanonicalDelta::Thinking(t) => {
                    yield Ok(make_chunk(json!({ "reasoning_content": t }), None, None));
                }
                CanonicalDelta::Text(t) => {
                    yield Ok(make_chunk(json!({ "content": t }), None, None));
                }
                CanonicalDelta::ToolCallStart { index, call_id, name } => {
                    yield Ok(make_chunk(
                        json!({
                            "tool_calls": [{
                                "index": index,
                                "id": call_id,
                                "type": "function",
                                "function": { "name": name, "arguments": "" },
                            }]
                        }),
                        None,
                        None,
                    ));
                }
                CanonicalDelta::ToolArgsDelta { index, json_delta } => {
                    yield Ok(make_chunk(
                        json!({
                            "tool_calls": [{
                                "index": index,
                                "function": { "arguments": json_delta },
                            }]
                        }),
                        None,
                        None,
                    ));
                }
                CanonicalDelta::Finish {
                    reason,
                    prompt_tokens,
                    cached_tokens,
                    completion_tokens,
                    ..
                } => {
                    fin = (reason, prompt_tokens, cached_tokens, completion_tokens);
                }
                CanonicalDelta::PrefillUsage { .. } | CanonicalDelta::ToolCallEnd { .. } => {}
            }
        }

        if fin.0 == FinishKind::Aborted {
            return;
        }

        yield Ok(make_chunk(json!({}), Some(map_finish_reason(fin.0)), None));
        if include_usage {
            yield Ok(make_chunk(
                json!({}),
                None,
                Some(json!({
                    "prompt_tokens": fin.1,
                    "completion_tokens": fin.3,
                    "total_tokens": fin.1 + fin.3,
                    "prompt_tokens_details": { "cached_tokens": fin.2 },
                })),
            ));
        }
        yield Ok("data: [DONE]\n\n".to_string());
    };

    sse_response(sse_stream, &[])
}

pub fn create_openai_chat_router(state: AppState) -> Router<AppState> {
    Router::new()
        .route("/v1/chat/completions", post(chat_completions))
        .with_state(state)
}
