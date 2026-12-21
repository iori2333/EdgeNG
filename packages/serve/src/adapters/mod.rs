//! Protocol adapters translating HTTP/SSE requests to and from Canonical IR.

pub mod anthropic;
pub mod openai_chat;
pub mod openai_responses;

use std::time::{SystemTime, UNIX_EPOCH};

use axum::body::Body;
use axum::http::{header, HeaderName, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use futures_core::Stream;
use serde_json::Value;
use uuid::Uuid;

pub(crate) fn short_hex_id(prefix: &str, hex_len: usize) -> String {
    let hex = Uuid::new_v4().simple().to_string();
    format!("{prefix}{}", &hex[..hex_len.min(hex.len())])
}

pub(crate) fn unix_now_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

pub(crate) fn opt_f32(body: &Value, key: &str, default: f32) -> f32 {
    body.get(key)
        .and_then(Value::as_f64)
        .map(|v| v as f32)
        .unwrap_or(default)
}

pub(crate) fn opt_f32_none(body: &Value, key: &str) -> Option<f32> {
    body.get(key).and_then(Value::as_f64).map(|v| v as f32)
}

pub(crate) fn opt_i32(body: &Value, key: &str, default: i32) -> i32 {
    body.get(key)
        .and_then(|v| {
            v.as_i64()
                .or_else(|| v.as_f64().map(|f| f as i64))
        })
        .map(|v| v as i32)
        .unwrap_or(default)
}

pub(crate) fn opt_i32_none(body: &Value, key: &str) -> Option<i32> {
    body.get(key)
        .and_then(|v| {
            v.as_i64()
                .or_else(|| v.as_f64().map(|f| f as i64))
        })
        .map(|v| v as i32)
}

pub(crate) fn opt_u64(body: &Value, key: &str, default: u64) -> u64 {
    body.get(key)
        .and_then(|v| {
            v.as_u64()
                .or_else(|| v.as_i64().map(|i| i.max(0) as u64))
        })
        .unwrap_or(default)
}

pub(crate) fn opt_bool(body: &Value, key: &str, default: bool) -> bool {
    body.get(key).and_then(Value::as_bool).unwrap_or(default)
}

pub(crate) fn format_named_sse(event: &str, payload: &Value) -> String {
    let data = serde_json::to_string(payload).unwrap_or_else(|_| "{}".to_string());
    format!("event: {event}\ndata: {data}\n\n")
}

pub(crate) fn sse_response<S>(
    stream: S,
    extra_headers: &[(&'static str, String)],
) -> Response
where
    S: Stream<Item = Result<String, std::convert::Infallible>> + Send + 'static,
{
    let mut builder = Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream")
        .header(header::CACHE_CONTROL, "no-cache")
        .header(header::CONNECTION, "keep-alive");

    for (name, val) in extra_headers {
        if let (Ok(hn), Ok(hv)) = (
            HeaderName::from_bytes(name.as_bytes()),
            HeaderValue::from_str(val),
        ) {
            builder = builder.header(hn, hv);
        }
    }

    builder
        .body(Body::from_stream(stream))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}
