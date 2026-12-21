//! OpenAI Responses API adapter (`POST /v1/responses`).

use std::collections::{BTreeMap, HashMap};
use std::convert::Infallible;
use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex};

use anyhow::{bail, Result};
use async_stream::stream;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use futures_util::StreamExt;
use lru::LruCache;
use serde_json::{json, Value};

use crate::adapters::{
    format_named_sse, opt_bool, opt_f32, opt_f32_none, opt_i32_none, short_hex_id, sse_response,
    unix_now_secs,
};
use crate::app::AppState;
use crate::ir::{
    CanonicalContentPart, CanonicalDelta, CanonicalImage, CanonicalMessage, CanonicalRequest,
    CanonicalTool, CanonicalToolCall, FinishKind, ImageSource, ReasoningEffort, Role,
};
use crate::runner::run_canonical_stream;

fn responses_error(status: StatusCode, message: impl Into<String>, err_type: &str) -> Response {
    (
        status,
        Json(json!({
            "error": {
                "message": message.into(),
                "type": err_type,
            }
        })),
    )
        .into_response()
}

fn parse_input_image(url: &str) -> CanonicalImage {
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

fn parse_input_parts(content: Option<&Value>) -> Vec<CanonicalContentPart> {
    let Some(content) = content else {
        return Vec::new();
    };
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
                    Some("input_text") | Some("output_text") | Some("text") => {
                        let txt = item.get("text").and_then(Value::as_str).unwrap_or("");
                        parts.push(CanonicalContentPart::Text(txt.to_string()));
                    }
                    Some("input_image") | Some("image_url") => {
                        let raw_url = item.get("image_url").or_else(|| item.get("url"));
                        let url = match raw_url {
                            Some(Value::Object(obj)) => {
                                obj.get("url").and_then(Value::as_str).unwrap_or("")
                            }
                            Some(Value::String(s)) => s.as_str(),
                            _ => "",
                        };
                        parts.push(CanonicalContentPart::Image(parse_input_image(url)));
                    }
                    _ => {}
                }
            }
        }
    }
    parts
}

/// Thread-safe in-memory LRU store supporting `previous_response_id` chaining.
pub struct ResponseHistoryStore {
    cache: Mutex<LruCache<String, Vec<CanonicalMessage>>>,
}

impl ResponseHistoryStore {
    pub fn new(max_entries: usize) -> Self {
        let cap = NonZeroUsize::new(max_entries.max(1)).expect("non-zero");
        Self {
            cache: Mutex::new(LruCache::new(cap)),
        }
    }

    pub fn get(&self, resp_id: &str) -> Vec<CanonicalMessage> {
        let mut guard = self.cache.lock().expect("history mutex poisoned");
        guard.get(resp_id).cloned().unwrap_or_default()
    }

    pub fn put(&self, resp_id: String, messages: Vec<CanonicalMessage>) {
        let mut guard = self.cache.lock().expect("history mutex poisoned");
        guard.put(resp_id, messages);
    }
}

/// Convert an OpenAI `/v1/responses` JSON payload into `CanonicalRequest`.
pub fn parse_openai_responses_request(
    body: &Value,
    default_model: &str,
    history: &ResponseHistoryStore,
) -> Result<CanonicalRequest> {
    if !body.is_object() {
        bail!("Request body must be a JSON object");
    }
    let mut messages = Vec::new();
    if let Some(prev_id) = body
        .get("previous_response_id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        messages.extend(history.get(prev_id));
    }

    if let Some(instructions) = body
        .get("instructions")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        let sys_msg = CanonicalMessage::text(Role::System, instructions);
        if messages.first().map(|m| m.role) == Some(Role::System) {
            messages[0] = sys_msg;
        } else {
            messages.insert(0, sys_msg);
        }
    }

    if let Some(raw_input) = body.get("input") {
        if let Some(s) = raw_input.as_str() {
            messages.push(CanonicalMessage::text(Role::User, s));
        } else if let Some(arr) = raw_input.as_array() {
            for item in arr {
                if let Some(s) = item.as_str() {
                    messages.push(CanonicalMessage::text(Role::User, s));
                    continue;
                }
                if !item.is_object() {
                    continue;
                }
                match item.get("type").and_then(Value::as_str) {
                    Some("function_call_output") => {
                        let call_id = item
                            .get("call_id")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        let output = item
                            .get("output")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        messages.push(CanonicalMessage {
                            role: Role::Tool,
                            content: vec![CanonicalContentPart::Text(output)],
                            reasoning_content: None,
                            tool_calls: Vec::new(),
                            tool_call_id: Some(call_id),
                            name: None,
                        });
                    }
                    Some("function_call") => {
                        let call_id = item
                            .get("call_id")
                            .and_then(Value::as_str)
                            .map(ToString::to_string)
                            .unwrap_or_else(|| short_hex_id("call_", 16));
                        let name = item
                            .get("name")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        let arguments = item
                            .get("arguments")
                            .cloned()
                            .unwrap_or_else(|| Value::String("{}".to_string()));
                        messages.push(CanonicalMessage {
                            role: Role::Assistant,
                            content: Vec::new(),
                            reasoning_content: None,
                            tool_calls: vec![CanonicalToolCall {
                                id: call_id,
                                name,
                                arguments,
                            }],
                            tool_call_id: None,
                            name: None,
                        });
                    }
                    _ => {
                        let role = Role::from_str_lossy(
                            item.get("role").and_then(Value::as_str).unwrap_or("user"),
                        );
                        messages.push(CanonicalMessage {
                            role,
                            content: parse_input_parts(item.get("content")),
                            reasoning_content: None,
                            tool_calls: Vec::new(),
                            tool_call_id: None,
                            name: None,
                        });
                    }
                }
            }
        }
    }

    let mut tools = Vec::new();
    if let Some(raw_tools) = body.get("tools").and_then(Value::as_array) {
        for t in raw_tools {
            if !t.is_object() || t.get("type").and_then(Value::as_str) != Some("function") {
                continue;
            }
            let fn_obj = t
                .get("function")
                .filter(|v| v.is_object())
                .unwrap_or(t);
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

    let mut effort: Option<ReasoningEffort> = None;
    let mut enable_thinking: Option<bool> = None;
    if let Some(rcfg) = body.get("reasoning").filter(|v| v.is_object()) {
        match rcfg.get("effort").and_then(Value::as_str) {
            Some("xhigh") => effort = Some(ReasoningEffort::XHigh),
            Some("high") | Some("medium") => effort = Some(ReasoningEffort::High),
            Some("low") => effort = Some(ReasoningEffort::Low),
            Some("off") => {
                effort = Some(ReasoningEffort::Off);
                enable_thinking = Some(false);
            }
            _ => {}
        }
    }

    let model = body
        .get("model")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(default_model)
        .to_string();

    let max_tokens = opt_i32_none(body, "max_output_tokens")
        .or_else(|| opt_i32_none(body, "max_tokens"))
        .unwrap_or(2048);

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
    Ok(req)
}

#[derive(Clone)]
struct ResponsesState {
    app: AppState,
    history: Arc<ResponseHistoryStore>,
}

fn build_response_obj(
    resp_id: &str,
    created_at: i64,
    model: &str,
    status: &str,
    output_items: &[Value],
    prompt_tokens: usize,
    cached_tokens: usize,
    completion_tokens: usize,
) -> Value {
    let mut output_text = String::new();
    for item in output_items {
        if item.get("type").and_then(Value::as_str) == Some("message") {
            if let Some(arr) = item.get("content").and_then(Value::as_array) {
                for c in arr {
                    if c.get("type").and_then(Value::as_str) == Some("output_text") {
                        if let Some(t) = c.get("text").and_then(Value::as_str) {
                            output_text.push_str(t);
                        }
                    }
                }
            }
        }
    }
    json!({
        "id": resp_id,
        "object": "response",
        "created_at": created_at,
        "status": status,
        "model": model,
        "output": output_items,
        "output_text": output_text,
        "usage": {
            "input_tokens": prompt_tokens,
            "input_tokens_details": { "cached_tokens": cached_tokens },
            "output_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    })
}

fn save_turn(
    history: &ResponseHistoryStore,
    store_history: bool,
    resp_id: &str,
    prior_messages: &[CanonicalMessage],
    thinking_txt: &str,
    text_txt: &str,
    tool_calls_map: &BTreeMap<usize, (String, String, String)>,
) {
    if !store_history {
        return;
    }
    let tcs: Vec<CanonicalToolCall> = tool_calls_map
        .values()
        .map(|(id, name, args)| CanonicalToolCall {
            id: id.clone(),
            name: name.clone(),
            arguments: Value::String(if args.is_empty() {
                "{}".to_string()
            } else {
                args.clone()
            }),
        })
        .collect();
    let asst_msg = CanonicalMessage {
        role: Role::Assistant,
        content: if text_txt.is_empty() {
            Vec::new()
        } else {
            vec![CanonicalContentPart::Text(text_txt.to_string())]
        },
        reasoning_content: if thinking_txt.is_empty() {
            None
        } else {
            Some(thinking_txt.to_string())
        },
        tool_calls: tcs,
        tool_call_id: None,
        name: None,
    };
    let mut full = prior_messages.to_vec();
    full.push(asst_msg);
    history.put(resp_id.to_string(), full);
}

async fn create_response(State(rstate): State<ResponsesState>, raw_body: Bytes) -> Response {
    let body: Value = match serde_json::from_slice(&raw_body) {
        Ok(v) => v,
        Err(e) => {
            return responses_error(
                StatusCode::BAD_REQUEST,
                e.to_string(),
                "invalid_request_error",
            )
        }
    };
    let creq = match parse_openai_responses_request(&body, &rstate.app.model_name, &rstate.history)
    {
        Ok(r) => r,
        Err(e) => {
            return responses_error(
                StatusCode::BAD_REQUEST,
                e.to_string(),
                "invalid_request_error",
            )
        }
    };

    let resp_id = short_hex_id("resp_", 24);
    let created_at = unix_now_secs();
    let store_history = opt_bool(&body, "store", true);

    if !creq.stream {
        let mut thinking_buf = String::new();
        let mut text_buf = String::new();
        let mut tool_calls: BTreeMap<usize, (String, String, String)> = BTreeMap::new();
        let mut fin = (FinishKind::Stop, 0usize, 0usize, 0usize, String::new());

        let mut canon_stream = run_canonical_stream(
            Arc::clone(&rstate.app.engine),
            Arc::clone(&rstate.app.codec),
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
            return responses_error(StatusCode::INTERNAL_SERVER_ERROR, fin.4, "server_error");
        }

        let mut output_items = Vec::new();
        if !thinking_buf.is_empty() {
            output_items.push(json!({
                "id": short_hex_id("rs_", 20),
                "type": "reasoning",
                "summary": [{ "type": "summary_text", "text": thinking_buf }],
            }));
        }
        if !text_buf.is_empty() || tool_calls.is_empty() {
            output_items.push(json!({
                "id": short_hex_id("msg_", 20),
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{ "type": "output_text", "text": text_buf, "annotations": [] }],
            }));
        }
        for (_, (call_id, name, args)) in &tool_calls {
            let arg_str = if args.is_empty() { "{}" } else { args.as_str() };
            output_items.push(json!({
                "id": short_hex_id("fc_", 20),
                "type": "function_call",
                "call_id": call_id,
                "name": name,
                "arguments": arg_str,
                "status": "completed",
            }));
        }

        save_turn(
            &rstate.history,
            store_history,
            &resp_id,
            &creq.messages,
            &thinking_buf,
            &text_buf,
            &tool_calls,
        );
        let status = if fin.0 == FinishKind::Length {
            "incomplete"
        } else {
            "completed"
        };
        return Json(build_response_obj(
            &resp_id,
            created_at,
            &creq.model,
            status,
            &output_items,
            fin.1,
            fin.2,
            fin.3,
        ))
        .into_response();
    }

    let engine = Arc::clone(&rstate.app.engine);
    let codec = Arc::clone(&rstate.app.codec);
    let history = Arc::clone(&rstate.history);

    let sse_stream = stream! {
        let init_resp = build_response_obj(&resp_id, created_at, &creq.model, "in_progress", &[], 0, 0, 0);
        yield Ok::<String, Infallible>(format_named_sse(
            "response.created",
            &json!({ "type": "response.created", "response": init_resp }),
        ));
        let in_prog_resp = build_response_obj(&resp_id, created_at, &creq.model, "in_progress", &[], 0, 0, 0);
        yield Ok(format_named_sse(
            "response.in_progress",
            &json!({ "type": "response.in_progress", "response": in_prog_resp }),
        ));

        let mut output_items: Vec<Value> = Vec::new();
        let mut thinking_buf = String::new();
        let mut text_buf = String::new();
        let mut tool_calls: BTreeMap<usize, (String, String, String)> = BTreeMap::new();
        let mut rs_item_id: Option<String> = None;
        let mut rs_output_idx: usize = 0;
        let mut msg_item_id: Option<String> = None;
        let mut msg_output_idx: usize = 0;
        let mut active_fc: HashMap<usize, (String, usize)> = HashMap::new();
        let mut fin = (FinishKind::Stop, 0usize, 0usize, 0usize);

        let mut canon_stream = run_canonical_stream(engine, codec, creq.clone(), None);
        while let Some(delta) = canon_stream.next().await {
            match delta {
                CanonicalDelta::Thinking(t) => {
                    if rs_item_id.is_none() {
                        let id = short_hex_id("rs_", 20);
                        rs_output_idx = output_items.len();
                        let item = json!({ "id": id, "type": "reasoning", "summary": [] });
                        output_items.push(item.clone());
                        rs_item_id = Some(id);
                        yield Ok(format_named_sse(
                            "response.output_item.added",
                            &json!({
                                "type": "response.output_item.added",
                                "output_index": rs_output_idx,
                                "item": item,
                            }),
                        ));
                    }
                    thinking_buf.push_str(&t);
                    yield Ok(format_named_sse(
                        "response.reasoning_summary_text.delta",
                        &json!({
                            "type": "response.reasoning_summary_text.delta",
                            "item_id": rs_item_id.as_deref().unwrap_or(""),
                            "output_index": rs_output_idx,
                            "summary_index": 0,
                            "delta": t,
                        }),
                    ));
                }
                CanonicalDelta::Text(t) => {
                    if msg_item_id.is_none() {
                        let id = short_hex_id("msg_", 20);
                        msg_output_idx = output_items.len();
                        let item = json!({
                            "id": id,
                            "type": "message",
                            "role": "assistant",
                            "status": "in_progress",
                            "content": [],
                        });
                        output_items.push(item.clone());
                        msg_item_id = Some(id);
                        yield Ok(format_named_sse(
                            "response.output_item.added",
                            &json!({
                                "type": "response.output_item.added",
                                "output_index": msg_output_idx,
                                "item": item,
                            }),
                        ));
                    }
                    text_buf.push_str(&t);
                    yield Ok(format_named_sse(
                        "response.output_text.delta",
                        &json!({
                            "type": "response.output_text.delta",
                            "item_id": msg_item_id.as_deref().unwrap_or(""),
                            "output_index": msg_output_idx,
                            "content_index": 0,
                            "delta": t,
                        }),
                    ));
                }
                CanonicalDelta::ToolCallStart { index, call_id, name } => {
                    let fc_id = short_hex_id("fc_", 20);
                    let out_idx = output_items.len();
                    active_fc.insert(index, (fc_id.clone(), out_idx));
                    tool_calls.insert(index, (call_id.clone(), name.clone(), String::new()));
                    let item = json!({
                        "id": fc_id,
                        "type": "function_call",
                        "call_id": call_id,
                        "name": name,
                        "arguments": "",
                        "status": "in_progress",
                    });
                    output_items.push(item.clone());
                    yield Ok(format_named_sse(
                        "response.output_item.added",
                        &json!({
                            "type": "response.output_item.added",
                            "output_index": out_idx,
                            "item": item,
                        }),
                    ));
                }
                CanonicalDelta::ToolArgsDelta { index, json_delta } => {
                    if let Some((fc_id, out_idx)) = active_fc.get(&index) {
                        if let Some(entry) = tool_calls.get_mut(&index) {
                            entry.2.push_str(&json_delta);
                        }
                        yield Ok(format_named_sse(
                            "response.function_call_arguments.delta",
                            &json!({
                                "type": "response.function_call_arguments.delta",
                                "item_id": fc_id,
                                "output_index": *out_idx,
                                "delta": json_delta,
                            }),
                        ));
                    }
                }
                CanonicalDelta::ToolCallEnd { index } => {
                    if let Some((_, out_idx)) = active_fc.get(&index).cloned() {
                        let full_args = tool_calls
                            .get(&index)
                            .map(|e| if e.2.is_empty() { "{}" } else { e.2.as_str() })
                            .unwrap_or("{}");
                        if let Some(obj) = output_items[out_idx].as_object_mut() {
                            obj.insert("arguments".to_string(), json!(full_args));
                            obj.insert("status".to_string(), json!("completed"));
                        }
                        yield Ok(format_named_sse(
                            "response.output_item.done",
                            &json!({
                                "type": "response.output_item.done",
                                "output_index": out_idx,
                                "item": output_items[out_idx],
                            }),
                        ));
                    }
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
                CanonicalDelta::PrefillUsage { .. } => {}
            }
        }

        if fin.0 == FinishKind::Aborted {
            return;
        }

        if rs_item_id.is_some() {
            if let Some(obj) = output_items[rs_output_idx].as_object_mut() {
                obj.insert(
                    "summary".to_string(),
                    json!([{ "type": "summary_text", "text": thinking_buf }]),
                );
            }
            yield Ok(format_named_sse(
                "response.output_item.done",
                &json!({
                    "type": "response.output_item.done",
                    "output_index": rs_output_idx,
                    "item": output_items[rs_output_idx],
                }),
            ));
        }

        if msg_item_id.is_some() {
            if let Some(obj) = output_items[msg_output_idx].as_object_mut() {
                obj.insert("status".to_string(), json!("completed"));
                obj.insert(
                    "content".to_string(),
                    json!([{ "type": "output_text", "text": text_buf, "annotations": [] }]),
                );
            }
            yield Ok(format_named_sse(
                "response.output_item.done",
                &json!({
                    "type": "response.output_item.done",
                    "output_index": msg_output_idx,
                    "item": output_items[msg_output_idx],
                }),
            ));
        }

        save_turn(
            &history,
            store_history,
            &resp_id,
            &creq.messages,
            &thinking_buf,
            &text_buf,
            &tool_calls,
        );
        let status = if fin.0 == FinishKind::Length {
            "incomplete"
        } else {
            "completed"
        };
        let done_resp = build_response_obj(
            &resp_id,
            created_at,
            &creq.model,
            status,
            &output_items,
            fin.1,
            fin.2,
            fin.3,
        );
        yield Ok(format_named_sse(
            "response.completed",
            &json!({
                "type": "response.completed",
                "response": done_resp,
            }),
        ));
    };

    sse_response(sse_stream, &[])
}

pub fn create_openai_responses_router(state: AppState) -> Router<AppState> {
    let rstate = ResponsesState {
        app: state,
        history: Arc::new(ResponseHistoryStore::new(256)),
    };
    Router::new()
        .route("/v1/responses", post(create_response))
        .with_state(rstate)
}
