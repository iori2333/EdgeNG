//! Axum application assembly for EdgeNG multi-protocol serving.

use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::{DefaultBodyLimit, State};
use axum::http::StatusCode;
use axum::routing::get;
use axum::{Json, Router};
use serde_json::{json, Value};

use crate::adapters::anthropic::create_anthropic_router;
use crate::adapters::openai_chat::create_openai_chat_router;
use crate::adapters::openai_responses::create_openai_responses_router;
use crate::codec::ModelCodec;
use crate::engine::AsyncEngine;

const MAX_HTTP_BODY_BYTES: usize = 64 * 1024 * 1024;

#[derive(Clone)]
pub struct AppState {
    pub engine: Arc<dyn AsyncEngine>,
    pub codec: Arc<dyn ModelCodec>,
    pub model_name: String,
    pub created_ts: i64,
}

async fn health(State(state): State<AppState>) -> (StatusCode, Json<Value>) {
    let ready = state.engine.is_ready();
    let status = if ready {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    (
        status,
        Json(json!({
            "status": if ready { "ok" } else { "starting" },
            "model": state.model_name,
        })),
    )
}

async fn list_models(State(state): State<AppState>) -> Json<Value> {
    Json(json!({
        "object": "list",
        "data": [
            {
                "id": state.model_name,
                "object": "model",
                "created": state.created_ts,
                "owned_by": "edgeng",
            }
        ],
    }))
}

async fn metrics(State(state): State<AppState>) -> Json<Value> {
    let mut data = state.engine.get_metrics();
    if let Some(obj) = data.as_object_mut() {
        obj.insert("model".to_string(), json!(state.model_name));
        obj.insert("model_type".to_string(), json!(state.codec.model_type()));
    }
    Json(data)
}

/// Create the unified EdgeNG Axum router exposing all three LLM protocols.
pub fn create_app(
    engine: Arc<dyn AsyncEngine>,
    codec: Arc<dyn ModelCodec>,
    model_name: impl Into<String>,
) -> Router {
    let created_ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);

    let state = AppState {
        engine,
        codec,
        model_name: model_name.into(),
        created_ts,
    };

    Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(list_models))
        .route("/metrics", get(metrics))
        .merge(create_anthropic_router(state.clone()))
        .merge(create_openai_chat_router(state.clone()))
        .merge(create_openai_responses_router(state.clone()))
        .with_state(state)
        .layer(DefaultBodyLimit::max(MAX_HTTP_BODY_BYTES))
}
