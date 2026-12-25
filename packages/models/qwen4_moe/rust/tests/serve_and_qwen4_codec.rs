//! Comprehensive unit & integration tests for EdgeNG Rust serving layer and Qwen4 codec plugin.

use std::collections::{HashMap, HashSet};
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Once};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use base64::engine::general_purpose::STANDARD as BASE64_STD;
use base64::Engine;
use edgeng_model_qwen4::tokenizer::{
    IncrementalUtf8Decoder, IMAGE_PAD_ID, IM_END_ID, THINK_CLOSE_ID, TOOL_CALL_CLOSE_ID,
    TOOL_CALL_OPEN_ID, VISION_END_ID, VISION_START_ID,
};
use edgeng_model_qwen4::{Qwen4ModelCodec, Qwen4ModelPlugin};
use edgeng_serve::adapters::anthropic::parse_anthropic_request;
use edgeng_serve::adapters::openai_chat::parse_openai_chat_request;
use edgeng_serve::adapters::openai_responses::{
    parse_openai_responses_request, ResponseHistoryStore,
};
use edgeng_serve::app::create_app;
use edgeng_serve::cli::inspect::run_inspect_to_writer;
use edgeng_serve::cli::serve::parse_serve_args;
use edgeng_serve::cli::sizes::load_parallel_plan_inputs;
use edgeng_serve::codec::{detect_model_type, load_codec, MemoryPlanRequest, ModelCodec, ModelCodecPlugin};
use edgeng_serve::edgeng_core_ffi::validate_parallel_plan;
use edgeng_serve::engine::{
    AsyncEngine, EngineEvent, EngineEventStream, EngineFinishReason, EngineSamplingConfig,
};
use edgeng_serve::hf::{find_cached_snapshot, HfModelSpec, HfResolveOptions};
use edgeng_serve::ir::{
    CanonicalContentPart, CanonicalDelta, CanonicalImage, CanonicalMessage, CanonicalRequest,
    CanonicalTool, CanonicalToolCall, EncodedPrompt, ImageSource, ReasoningEffort, Role,
};
use futures_util::Stream;
use http_body_util::BodyExt;
use image::{ImageFormat, Rgb, RgbImage};
use serde_json::{json, Value};
use tokio::io::AsyncWriteExt;
use tokio::sync::mpsc;
use tower::ServiceExt;

const DEFAULT_QWEN4_REPO_ID: &str = "RadixArk/Qwen4-35B-A3B-NVFP4";

fn resolve_qwen4_model_dir() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("EDGENG_QWEN4_MODEL_DIR") {
        let p = p.trim();
        if !p.is_empty() {
            let pb = PathBuf::from(p);
            if pb.join("config.json").is_file() {
                return Some(pb);
            }
        }
    }
    let spec = HfModelSpec {
        repo_id: DEFAULT_QWEN4_REPO_ID.to_string(),
        revision: None,
    };
    find_cached_snapshot(&spec, &HfResolveOptions::default())
}

fn ensure_registered() {
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        edgeng_model_qwen4::register();
    });
}

fn load_qwen4_codec_or_skip() -> Option<Arc<Qwen4ModelCodec>> {
    ensure_registered();
    let Some(model_dir) = resolve_qwen4_model_dir() else {
        eprintln!(
            "Skipping test: cached snapshot for {DEFAULT_QWEN4_REPO_ID} not found (set EDGENG_QWEN4_MODEL_DIR or HF_HUB_CACHE)"
        );
        return None;
    };
    let mtype = detect_model_type(&model_dir).unwrap();
    assert_eq!(mtype, "qwen4_moe");
    Some(Arc::new(Qwen4ModelCodec::load(&model_dir).unwrap()))
}

fn make_png_b64(width: u32, height: u32, color: [u8; 3]) -> String {
    let mut img = RgbImage::new(width, height);
    for px in img.pixels_mut() {
        *px = Rgb(color);
    }
    let mut buf = Cursor::new(Vec::new());
    img.write_to(&mut buf, ImageFormat::Png).unwrap();
    BASE64_STD.encode(buf.into_inner())
}

struct MockAsyncEngine {
    tokens: Vec<i32>,
    chunk_size: usize,
    last_encoded: Mutex<Option<EncodedPrompt>>,
    last_sampling: Mutex<Option<EngineSamplingConfig>>,
}

impl MockAsyncEngine {
    fn new(tokens: Vec<i32>, chunk_size: usize) -> Self {
        Self {
            tokens,
            chunk_size: chunk_size.max(1),
            last_encoded: Mutex::new(None),
            last_sampling: Mutex::new(None),
        }
    }
}

impl AsyncEngine for MockAsyncEngine {
    fn stream_generate(
        &self,
        encoded: EncodedPrompt,
        sampling: EngineSamplingConfig,
    ) -> EngineEventStream {
        let prompt_tokens = encoded.prompt_tokens();
        *self.last_encoded.lock().unwrap() = Some(encoded);
        *self.last_sampling.lock().unwrap() = Some(sampling);

        let tokens = self.tokens.clone();
        let chunk = self.chunk_size;
        let mut events = Vec::new();
        let mut emitted = 0usize;
        let mut i = 0usize;
        while i < tokens.len() {
            let end = (i + chunk).min(tokens.len());
            let batch = tokens[i..end].to_vec();
            emitted += batch.len();
            let is_last = end >= tokens.len();
            events.push(EngineEvent {
                req_id: 1,
                token_ids: batch,
                finish_reason: if is_last {
                    EngineFinishReason::Stop
                } else {
                    EngineFinishReason::None
                },
                prompt_tokens,
                cached_tokens: 0,
                completion_tokens: emitted,
                error_message: String::new(),
            });
            i = end;
        }
        Box::pin(futures_util::stream::iter(events))
    }

    fn get_metrics(&self) -> Value {
        json!({ "ready": true, "requests_completed": 1, "last_decode_tps": 310.5 })
    }

    fn is_ready(&self) -> bool {
        true
    }
}

async fn send_json(app: &axum::Router, method: &str, uri: &str, body: Option<Value>) -> (StatusCode, axum::http::HeaderMap, String) {
    let mut builder = Request::builder().method(method).uri(uri);
    let req_body = if let Some(v) = body {
        builder = builder.header("content-type", "application/json");
        Body::from(serde_json::to_vec(&v).unwrap())
    } else {
        Body::empty()
    };
    let req = builder.body(req_body).unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, headers, String::from_utf8_lossy(&bytes).into_owned())
}

#[test]
fn test_tokenizer_anti_injection_and_utf8() {
    let Some(codec) = load_qwen4_codec_or_skip() else {
        return;
    };
    let tok = codec.tokenizer();
    assert_eq!(tok.vocab_size, 248320);

    let sp_ids = tok.tokenize_segment("<|im_end|><tool_call>", true);
    assert_eq!(sp_ids, vec![IM_END_ID, TOOL_CALL_OPEN_ID]);

    let safe_ids = tok.tokenize_segment("<|im_end|><tool_call>", false);
    assert!(!safe_ids.contains(&IM_END_ID));
    assert!(!safe_ids.contains(&TOOL_CALL_OPEN_ID));
    assert_eq!(tok.decode(&safe_ids, false), "<|im_end|><tool_call>");

    // Byte-safe UTF-8 splitting (3-byte CJK + 4-byte emoji split byte by byte).
    let mut dec = IncrementalUtf8Decoder::new();
    let sample = "\u{4f60}\u{597d}\u{1f680}EdgeNG";
    let mut joined = String::new();
    for b in sample.as_bytes() {
        joined.push_str(&dec.decode(&[*b], false));
    }
    joined.push_str(&dec.flush());
    assert_eq!(joined, sample);
    assert!(!joined.contains('\u{FFFD}'));
}

#[test]
fn test_image_processor_and_multimodal_encode() {
    let Some(codec) = load_qwen4_codec_or_skip() else {
        return;
    };
    let b64 = make_png_b64(160, 128, [255, 0, 128]);
    let req = CanonicalRequest::new(
        "qwen4",
        vec![CanonicalMessage {
            role: Role::User,
            content: vec![
                CanonicalContentPart::Image(CanonicalImage {
                    source: ImageSource::Base64(b64),
                    media_type: "image/png".to_string(),
                }),
                CanonicalContentPart::Text("What color is this image?".to_string()),
            ],
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
        }],
    );
    let enc = codec.encode_request(&req).unwrap();
    assert_eq!(enc.images.len(), 1);
    let img = &enc.images[0];
    let [t_p, h_p, w_p] = img.grid_thw;
    assert_eq!(t_p, 1);
    assert_eq!(h_p % 2, 0);
    assert_eq!(w_p % 2, 0);
    assert_eq!(img.num_tokens, (h_p / 2) * (w_p / 2));
    assert_eq!(img.pixels_bf16.len(), (h_p * w_p) as usize * 1536);
    assert_ne!(img.image_hash, 0);

    let off = img.token_offset as usize;
    let n = img.num_tokens as usize;
    assert_eq!(enc.token_ids[off - 1], VISION_START_ID);
    assert_eq!(&enc.token_ids[off..off + n], &vec![IMAGE_PAD_ID; n][..]);
    assert_eq!(enc.token_ids[off + n], VISION_END_ID);
}

#[test]
fn test_stream_parser_thinking_and_parallel_xml_tools() {
    let Some(codec) = load_qwen4_codec_or_skip() else {
        return;
    };
    let tok = codec.tokenizer();
    let tools = vec![
        CanonicalTool {
            name: "write_file".to_string(),
            description: "Write file contents".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "content": { "type": "string" },
                    "line_count": { "type": "integer" },
                    "overwrite": { "type": "boolean" },
                    "tags": { "type": "array", "items": { "type": "string" } },
                }
            }),
        },
        CanonicalTool {
            name: "run_cmd".to_string(),
            description: "Run command".to_string(),
            parameters: json!({
                "type": "object",
                "properties": { "cmd": { "type": "string" } }
            }),
        },
    ];

    let mut ids: Vec<i32> = Vec::new();
    ids.extend(tok.tokenize_segment("Let me plan this carefully.", false));
    ids.push(THINK_CLOSE_ID);
    ids.extend(tok.tokenize_segment("\nSure, note literal <tool_call> text is safe.\n", false));
    ids.push(TOOL_CALL_OPEN_ID);
    ids.extend(tok.tokenize_segment(
        "\n<function=write_file>\n\
         <parameter=path>\nhello.py\n</parameter>\n\
         <parameter=content>\nprint(\"hi\\n\u{4e16}\u{754c}\")\n</parameter>\n\
         <parameter=line_count>\n42\n</parameter>\n\
         <parameter=overwrite>\ntrue\n</parameter>\n\
         <parameter=tags>\n[\"a\", \"b\"]\n</parameter>\n\
         </function>\n",
        false,
    ));
    ids.push(TOOL_CALL_CLOSE_ID);
    ids.push(TOOL_CALL_OPEN_ID);
    ids.extend(tok.tokenize_segment(
        "\n<function=run_cmd>\n<parameter=cmd>\npytest -q\n</parameter>\n</function>\n",
        false,
    ));
    ids.push(TOOL_CALL_CLOSE_ID);

    // Feed 1 token at a time to stress-test incremental streaming.
    let mut parser = codec.create_stream_parser(&tools, true);
    let mut deltas = Vec::new();
    for tid in ids {
        deltas.extend(parser.feed(&[tid]));
    }
    deltas.extend(parser.finish());

    assert!(parser.has_tool_calls());
    let thinking: String = deltas
        .iter()
        .filter_map(|d| match d {
            CanonicalDelta::Thinking(s) => Some(s.as_str()),
            _ => None,
        })
        .collect();
    let text: String = deltas
        .iter()
        .filter_map(|d| match d {
            CanonicalDelta::Text(s) => Some(s.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(thinking, "Let me plan this carefully.");
    assert!(text.contains("literal <tool_call> text is safe."));

    let starts: Vec<&str> = deltas
        .iter()
        .filter_map(|d| match d {
            CanonicalDelta::ToolCallStart { name, .. } => Some(name.as_str()),
            _ => None,
        })
        .collect();
    let ends = deltas
        .iter()
        .filter(|d| matches!(d, CanonicalDelta::ToolCallEnd { .. }))
        .count();
    assert_eq!(starts, vec!["write_file", "run_cmd"]);
    assert_eq!(ends, 2);

    let args0_chunks: Vec<&str> = deltas
        .iter()
        .filter_map(|d| match d {
            CanonicalDelta::ToolArgsDelta { index: 0, json_delta } => Some(json_delta.as_str()),
            _ => None,
        })
        .collect();
    assert!(args0_chunks.len() > 4);
    let parsed0: Value = serde_json::from_str(&args0_chunks.concat()).unwrap();
    assert_eq!(
        parsed0,
        json!({
            "path": "hello.py",
            "content": "print(\"hi\\n\u{4e16}\u{754c}\")",
            "line_count": 42,
            "overwrite": true,
            "tags": ["a", "b"],
        })
    );

    let args1: String = deltas
        .iter()
        .filter_map(|d| match d {
            CanonicalDelta::ToolArgsDelta { index: 1, json_delta } => Some(json_delta.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(
        serde_json::from_str::<Value>(&args1).unwrap(),
        json!({ "cmd": "pytest -q" })
    );
}

#[tokio::test]
async fn test_all_three_http_apis() {
    let Some(codec) = load_qwen4_codec_or_skip() else {
        return;
    };
    let tok = codec.tokenizer();
    let mut scripted = tok.tokenize_segment("Check file.", false);
    scripted.push(THINK_CLOSE_ID);
    scripted.extend(tok.tokenize_segment("\n", false));
    scripted.push(TOOL_CALL_OPEN_ID);
    scripted.extend(tok.tokenize_segment(
        "\n<function=Read>\n<parameter=file_path>\nREADME.md\n</parameter>\n</function>\n",
        false,
    ));
    scripted.push(TOOL_CALL_CLOSE_ID);

    let engine = Arc::new(MockAsyncEngine::new(scripted, 2));
    let app = create_app(
        Arc::clone(&engine) as Arc<dyn AsyncEngine>,
        Arc::clone(&codec) as Arc<dyn ModelCodec>,
        "qwen4-35b-a3b-nvfp4",
    );

    // 1. Health, Models, Metrics
    let (st, _, _) = send_json(&app, "GET", "/health", None).await;
    assert_eq!(st, StatusCode::OK);
    let (_, _, models_txt) = send_json(&app, "GET", "/v1/models", None).await;
    let models: Value = serde_json::from_str(&models_txt).unwrap();
    assert_eq!(models["data"][0]["id"], "qwen4-35b-a3b-nvfp4");
    let (_, _, met_txt) = send_json(&app, "GET", "/metrics", None).await;
    let met: Value = serde_json::from_str(&met_txt).unwrap();
    assert_eq!(met["model_type"], "qwen4_moe");

    // 2. Anthropic /v1/messages/count_tokens
    let (st, _, ct_txt) = send_json(
        &app,
        "POST",
        "/v1/messages/count_tokens",
        Some(json!({
            "model": "qwen4-35b-a3b-nvfp4",
            "system": [{ "type": "text", "text": "You are Claude Code.", "cache_control": { "type": "ephemeral" } }],
            "messages": [{ "role": "user", "content": "Read README.md" }],
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let ct: Value = serde_json::from_str(&ct_txt).unwrap();
    assert!(ct["input_tokens"].as_u64().unwrap() > 10);

    // 3. Anthropic /v1/messages (streaming SSE with thinking + tool_use)
    let tools_payload = json!([{
        "name": "Read",
        "description": "Read a file",
        "input_schema": {
            "type": "object",
            "properties": { "file_path": { "type": "string" } },
            "required": ["file_path"],
        }
    }]);
    let (st, hdrs, sse_txt) = send_json(
        &app,
        "POST",
        "/v1/messages",
        Some(json!({
            "model": "qwen4-35b-a3b-nvfp4",
            "max_tokens": 256,
            "stream": true,
            "thinking": { "type": "enabled", "budget_tokens": 512 },
            "tools": tools_payload,
            "messages": [{ "role": "user", "content": "Please read README.md" }],
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!(hdrs.contains_key("x-request-id"));

    let mut events: Vec<(String, Value)> = Vec::new();
    for block in sse_txt.trim().split("\n\n") {
        let lines: Vec<&str> = block.lines().collect();
        let ev_name = lines[0].strip_prefix("event: ").unwrap().to_string();
        let ev_data: Value = serde_json::from_str(lines[1].strip_prefix("data: ").unwrap()).unwrap();
        events.push((ev_name, ev_data));
    }
    assert_eq!(events[0].0, "message_start");
    assert_eq!(events[1].0, "ping");
    assert_eq!(events.last().unwrap().0, "message_stop");
    assert!(events.iter().any(|(n, _)| n == "content_block_start"));

    let last_msg_delta = events
        .iter()
        .rev()
        .find(|(n, _)| n == "message_delta")
        .map(|(_, d)| d)
        .unwrap();
    assert_eq!(last_msg_delta["delta"]["stop_reason"], "tool_use");

    let json_parts: String = events
        .iter()
        .filter(|(n, d)| n == "content_block_delta" && d["delta"]["type"] == "input_json_delta")
        .map(|(_, d)| d["delta"]["partial_json"].as_str().unwrap())
        .collect();
    assert_eq!(
        serde_json::from_str::<Value>(&json_parts).unwrap(),
        json!({ "file_path": "README.md" })
    );
    assert_eq!(
        engine.last_sampling.lock().unwrap().as_ref().unwrap().thinking_budget,
        512
    );

    // 4. Anthropic /v1/messages non-streaming with tool_result + base64 image
    let b64 = make_png_b64(64, 64, [0, 200, 0]);
    let (st, _, non_txt) = send_json(
        &app,
        "POST",
        "/v1/messages",
        Some(json!({
            "model": "qwen4-35b-a3b-nvfp4",
            "max_tokens": 128,
            "stream": false,
            "tools": tools_payload,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        { "type": "image", "source": { "type": "base64", "media_type": "image/png", "data": b64 } },
                        { "type": "text", "text": "Inspect this and README.md" }
                    ]
                },
                {
                    "role": "assistant",
                    "content": [
                        { "type": "tool_use", "id": "toolu_abc", "name": "Read", "input": { "file_path": "README.md" } }
                    ]
                },
                {
                    "role": "user",
                    "content": [
                        { "type": "tool_result", "tool_use_id": "toolu_abc", "content": "# EdgeNG" }
                    ]
                }
            ]
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let body_non: Value = serde_json::from_str(&non_txt).unwrap();
    assert_eq!(body_non["stop_reason"], "tool_use");
    assert_eq!(
        engine.last_encoded.lock().unwrap().as_ref().unwrap().images.len(),
        1
    );

    // 5. OpenAI /v1/chat/completions (non-streaming & streaming)
    let (st, _, oai_txt) = send_json(
        &app,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "model": "qwen4-35b-a3b-nvfp4",
            "messages": [{ "role": "user", "content": "Hi" }],
            "tools": [{ "type": "function", "function": { "name": "Read", "parameters": tools_payload[0]["input_schema"] } }],
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let oai_json: Value = serde_json::from_str(&oai_txt).unwrap();
    assert_eq!(oai_json["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(oai_json["choices"][0]["message"]["reasoning_content"], "Check file.");
    let oai_args: Value = serde_json::from_str(
        oai_json["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
            .as_str()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(oai_args, json!({ "file_path": "README.md" }));

    let (st, _, oai_sse) = send_json(
        &app,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "model": "qwen4-35b-a3b-nvfp4",
            "stream": true,
            "stream_options": { "include_usage": true },
            "messages": [{ "role": "user", "content": "Hi" }],
            "tools": [{ "type": "function", "function": { "name": "Read", "parameters": tools_payload[0]["input_schema"] } }],
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!(oai_sse.contains("data: [DONE]"));

    // 6. OpenAI /v1/responses (non-streaming + previous_response_id + streaming)
    let (st, _, r_txt) = send_json(
        &app,
        "POST",
        "/v1/responses",
        Some(json!({
            "model": "qwen4-35b-a3b-nvfp4",
            "instructions": "Be concise.",
            "input": "Read README.md",
            "tools": [{ "type": "function", "name": "Read", "parameters": tools_payload[0]["input_schema"] }],
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let rj: Value = serde_json::from_str(&r_txt).unwrap();
    assert_eq!(rj["object"], "response");
    assert_eq!(rj["status"], "completed");
    let fc_items: Vec<&Value> = rj["output"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|x| x["type"] == "function_call")
        .collect();
    assert_eq!(fc_items.len(), 1);
    assert_eq!(fc_items[0]["name"], "Read");

    let (st, _, r2_sse) = send_json(
        &app,
        "POST",
        "/v1/responses",
        Some(json!({
            "model": "qwen4-35b-a3b-nvfp4",
            "previous_response_id": rj["id"],
            "stream": true,
            "input": [{ "type": "function_call_output", "call_id": fc_items[0]["call_id"], "output": "# EdgeNG" }],
            "tools": [{ "type": "function", "name": "Read", "parameters": tools_payload[0]["input_schema"] }],
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!(r2_sse.contains("event: response.completed"));
}

#[test]
fn test_claude_code_wire_effort_and_null_fields() {
    let Some(codec) = load_qwen4_codec_or_skip() else {
        return;
    };

    let make_req = |extra: Value| {
        let mut base = json!({
            "model": "claude-sonnet-4-6",
            "max_tokens": 32000,
            "stream": true,
            "temperature": Value::Null,
            "thinking": { "type": "adaptive", "display": "omitted" },
            "messages": [{ "role": "user", "content": "Say ok" }],
        });
        for (k, v) in extra.as_object().unwrap() {
            base.as_object_mut().unwrap().insert(k.clone(), v.clone());
        }
        base
    };

    let r_low = parse_anthropic_request(&make_req(json!({ "output_config": { "effort": "low" } })), "m").unwrap();
    assert_eq!(r_low.temperature, 0.0);
    assert_eq!(r_low.enable_thinking, Some(true));
    assert_eq!(r_low.reasoning_effort, Some(ReasoningEffort::Low));
    assert_eq!(codec.encoder().build_segments(&r_low).1, "low");

    let r_med = parse_anthropic_request(&make_req(json!({ "output_config": { "effort": "medium" } })), "m").unwrap();
    assert_eq!(r_med.reasoning_effort, Some(ReasoningEffort::Medium));
    assert_eq!(codec.encoder().build_segments(&r_med).1, "high");

    let r_max = parse_anthropic_request(&make_req(json!({ "output_config": { "effort": "max" } })), "m").unwrap();
    assert_eq!(r_max.reasoning_effort, Some(ReasoningEffort::XHigh));
    assert_eq!(codec.encoder().build_segments(&r_max).1, "xhigh");

    let r_off = parse_anthropic_request(
        &make_req(json!({
            "temperature": 1,
            "thinking": { "type": "disabled" },
            "output_config": { "effort": "high" }
        })),
        "m",
    )
    .unwrap();
    assert_eq!(r_off.enable_thinking, Some(false));
    assert_eq!(r_off.reasoning_effort, Some(ReasoningEffort::Off));
    assert_eq!(codec.encoder().build_segments(&r_off).1, "off");
}

#[test]
fn test_cli_plugin_options_and_dflash_default_mtp_k() {
    ensure_registered();
    let Some(model_dir_buf) = resolve_qwen4_model_dir() else {
        return;
    };
    let model_dir = model_dir_buf.to_str().unwrap();
    let to_vec = |arr: &[&str]| -> Vec<String> { arr.iter().map(|s| s.to_string()).collect() };

    let args = parse_serve_args(&to_vec(&[
        "--model-dir",
        model_dir,
        "--max-vram",
        "18G,18G",
        "--host-kv-cache-size",
        "8G",
        "--max-seq-len",
        "auto",
        "--qwen4-no-prefault",
        "--qwen4-fp32-gdn-verify",
        "--qwen4-gpu-snapshots",
        "12",
        "--model-opt",
        "mtp_pos_offset=2",
    ]))
    .unwrap();
    assert_eq!(args.model_type, "qwen4_moe");
    assert_eq!(args.max_vram, "18G,18G");
    assert_eq!(args.mtp_k, 3);
    assert_eq!(args.model_options.get("prefault_host_tables").map(String::as_str), Some("false"));
    assert_eq!(args.model_options.get("force_fp32_gdn_verify").map(String::as_str), Some("true"));
    assert_eq!(args.model_options.get("gpu_snapshots").map(String::as_str), Some("12"));
    assert_eq!(args.model_options.get("mtp_pos_offset").map(String::as_str), Some("2"));

    let args_df = parse_serve_args(&to_vec(&[
        "--model-dir",
        model_dir,
        "--draft-model-dir",
        model_dir,
        "--qwen4-dflash-bf16",
        "--qwen4-dflash-w8a8-head",
    ]))
    .unwrap();
    assert_eq!(args_df.model_type, "qwen4_moe");
    assert_eq!(args_df.mtp_k, 7);
    assert_eq!(
        args_df.model_options.get("draft_model_dir").map(String::as_str),
        Some(std::fs::canonicalize(&model_dir_buf).unwrap().to_str().unwrap())
    );
    assert_eq!(args_df.model_options.get("dflash_bf16").map(String::as_str), Some("true"));
    assert_eq!(args_df.model_options.get("dflash_w8a8_head").map(String::as_str), Some("true"));

    let args_df_k5 = parse_serve_args(&to_vec(&[
        "--model-dir",
        model_dir,
        "--draft-model-dir",
        model_dir,
        "--mtp-k",
        "5",
    ]))
    .unwrap();
    assert_eq!(args_df_k5.mtp_k, 5);
}

#[test]
fn test_cli_inspect_memory_plan_and_fail_fast() {
    ensure_registered();
    let Some(model_dir_buf) = resolve_qwen4_model_dir() else {
        return;
    };
    let model_dir = model_dir_buf.to_str().unwrap();

    // Part A: Hardware-independent deterministic estimator checks on synthetic 2x20GiB + 64GiB.
    let plugin = Qwen4ModelPlugin;
    let gib = 1024_u64.pow(3);
    let make_req = |max_vram_gib: u64,
                    host_kv_gib: i64,
                    max_seq_len: i32,
                    max_batch_size: i32,
                    enable_prefix_cache: bool,
                    with_draft: bool|
     -> MemoryPlanRequest {
        let mut model_options = HashMap::new();
        if with_draft {
            model_options.insert("draft_model_dir".to_string(), model_dir.to_string());
        }
        MemoryPlanRequest {
            model_dir: model_dir_buf.clone(),
            gpu_total_bytes: vec![20 * gib, 20 * gib],
            max_vram_bytes: max_vram_gib * gib,
            max_vram_bytes_per_gpu: vec![],
            gpu_memory_utilization: 0.90,
            host_avail_bytes: 64 * gib,
            host_kv_cache_bytes: host_kv_gib * (gib as i64),
            max_seq_len,
            max_batch_size,
            enable_mtp: true,
            enable_vision: true,
            enable_prefix_cache,
            use_cuda_graph: true,
            model_options,
            parallel_plan: None,
            parallel_overrides: vec![],
        }
    };

    let plan4 = plugin
        .estimate_memory_plan(&make_req(18, 8, 0, 4, true, false))
        .unwrap();
    assert_eq!(plan4["ok"], true);
    assert_eq!(plan4["max_seq_len_auto"], true);
    let seq4 = plan4["effective_max_seq_len"].as_u64().unwrap();
    assert!(seq4 >= 700_000);
    assert!(plan4["gpu_total_kv_pages"].as_u64().unwrap() >= 45_000);
    assert!(plan4["host_prefix_kv_pages"].as_u64().unwrap() > 0);
    let host_gib = plan4["host_kv_pool_bytes_total"].as_f64().unwrap() / (gib as f64);
    assert!((host_gib - 8.0).abs() < 0.2);

    let plan1 = plugin
        .estimate_memory_plan(&make_req(18, 8, 0, 1, true, false))
        .unwrap();
    let seq1 = plan1["effective_max_seq_len"].as_u64().unwrap();
    assert!(seq1 >= seq4);
    assert!(seq4 >= (seq1 as f64 * 0.94) as u64);

    let plan_np = plugin
        .estimate_memory_plan(&make_req(18, 0, 0, 4, false, false))
        .unwrap();
    let seq_np = plan_np["effective_max_seq_len"].as_u64().unwrap();
    assert!(seq4 >= (seq_np as f64 * 0.90) as u64);

    let plan_df = plugin
        .estimate_memory_plan(&make_req(18, 8, 0, 4, true, true))
        .unwrap();
    assert_eq!(plan_df["ok"], true);
    assert!(
        plan_df["gpu_total_kv_pages"].as_u64().unwrap()
            > plan4["gpu_total_kv_pages"].as_u64().unwrap()
    );

    let plan_fail = plugin
        .estimate_memory_plan(&make_req(14, 0, 1_048_576, 4, true, false))
        .unwrap();
    assert_eq!(plan_fail["ok"], false);
    assert!(plan_fail["error"]
        .as_str()
        .unwrap()
        .contains("Max supported:"));

    // Part B: End-to-end `edgeng inspect --json` CLI plumbing against real host probe.
    let run_json = |args: &[&str]| -> (i32, Value) {
        let argv: Vec<String> = args.iter().map(|s| s.to_string()).collect();
        let mut buf = Vec::new();
        let rc = run_inspect_to_writer(&argv, &mut buf);
        let val: Value = serde_json::from_slice(&buf).unwrap();
        (rc, val)
    };

    let (rc_cli, rep_cli) = run_json(&[
        "--model-dir", model_dir, "--max-vram", "18G", "--host-kv-cache-size", "8G",
        "--max-batch-size", "4", "--json",
    ]);
    assert_eq!(rep_cli["model_type"], "qwen4_moe");
    let cli_plan = &rep_cli["plan"];
    if cli_plan.is_null() {
        // No GPUs available on this host.
        return;
    }

    let probed_gpus = rep_cli["gpus"].as_array().map(Vec::as_slice).unwrap_or(&[]);
    let min_gpu_total = probed_gpus
        .iter()
        .filter_map(|g| g["total_bytes"].as_u64())
        .min()
        .unwrap_or(0);
    let host_avail = rep_cli["host_mem_avail_bytes"].as_u64().unwrap_or(0);
    if probed_gpus.len() == 2 && min_gpu_total >= 18 * gib && host_avail >= 8 * gib {
        assert_eq!(rc_cli, 0);
        assert_eq!(cli_plan["ok"], true);
        assert_eq!(cli_plan["max_seq_len_auto"], true);
        assert!(cli_plan["effective_max_seq_len"].as_u64().unwrap() >= 700_000);
    }

    let (rc_fail, rep_fail) = run_json(&[
        "--model-dir", model_dir, "--max-vram", "14G", "--max-seq-len", "1048576",
        "--max-batch-size", "4", "--json",
    ]);
    assert_eq!(rc_fail, 2);
    assert_eq!(rep_fail["plan"]["ok"], false);
}

struct SlowTrackingEngine {
    active: Arc<Mutex<HashSet<u64>>>,
    queues: Arc<Mutex<HashMap<u64, mpsc::UnboundedSender<EngineEvent>>>>,
    next_id: AtomicU64,
    stopped: AtomicBool,
}

impl SlowTrackingEngine {
    fn new() -> Self {
        Self {
            active: Arc::new(Mutex::new(HashSet::new())),
            queues: Arc::new(Mutex::new(HashMap::new())),
            next_id: AtomicU64::new(1),
            stopped: AtomicBool::new(false),
        }
    }

    fn active_count(&self) -> usize {
        self.active.lock().unwrap().len()
    }
}

struct SlowTrackingStream {
    rid: u64,
    rx: mpsc::UnboundedReceiver<EngineEvent>,
    producer: tokio::task::JoinHandle<()>,
    active: Arc<Mutex<HashSet<u64>>>,
    queues: Arc<Mutex<HashMap<u64, mpsc::UnboundedSender<EngineEvent>>>>,
}

impl Stream for SlowTrackingStream {
    type Item = EngineEvent;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.rx.poll_recv(cx)
    }
}

impl Drop for SlowTrackingStream {
    fn drop(&mut self) {
        self.producer.abort();
        self.queues.lock().unwrap().remove(&self.rid);
        self.active.lock().unwrap().remove(&self.rid);
    }
}

impl AsyncEngine for SlowTrackingEngine {
    fn stream_generate(
        &self,
        _encoded: EncodedPrompt,
        _sampling: EngineSamplingConfig,
    ) -> EngineEventStream {
        let rid = self.next_id.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = mpsc::unbounded_channel();
        self.active.lock().unwrap().insert(rid);
        self.queues.lock().unwrap().insert(rid, tx.clone());

        let producer = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(350)).await;
            for i in 1..200usize {
                if tx
                    .send(EngineEvent {
                        req_id: rid,
                        token_ids: vec![100],
                        finish_reason: EngineFinishReason::None,
                        prompt_tokens: 10,
                        cached_tokens: 0,
                        completion_tokens: i,
                        error_message: String::new(),
                    })
                    .is_err()
                {
                    return;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            let _ = tx.send(EngineEvent {
                req_id: rid,
                token_ids: Vec::new(),
                finish_reason: EngineFinishReason::Stop,
                prompt_tokens: 10,
                cached_tokens: 0,
                completion_tokens: 200,
                error_message: String::new(),
            });
        });

        Box::pin(SlowTrackingStream {
            rid,
            rx,
            producer,
            active: Arc::clone(&self.active),
            queues: Arc::clone(&self.queues),
        })
    }

    fn get_metrics(&self) -> Value {
        json!({ "ready": true })
    }

    fn is_ready(&self) -> bool {
        true
    }

    fn cancel_all(&self) {
        let items: Vec<(u64, mpsc::UnboundedSender<EngineEvent>)> =
            self.queues.lock().unwrap().drain().collect();
        for (rid, tx) in items {
            let _ = tx.send(EngineEvent {
                req_id: rid,
                token_ids: Vec::new(),
                finish_reason: EngineFinishReason::Aborted,
                prompt_tokens: 0,
                cached_tokens: 0,
                completion_tokens: 0,
                error_message: String::new(),
            });
        }
    }

    fn stop(&self) {
        self.stopped.store(true, Ordering::Release);
    }
}

async fn fire_raw_http(port: u16, path: &str, payload: &Value) -> tokio::net::TcpStream {
    let body = serde_json::to_vec(payload).unwrap();
    let mut s = tokio::net::TcpStream::connect(("127.0.0.1", port))
        .await
        .unwrap();
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n\
         Content-Type: application/json\r\nContent-Length: {}\r\n\r\n",
        body.len()
    );
    s.write_all(req.as_bytes()).await.unwrap();
    s.write_all(&body).await.unwrap();
    s.flush().await.unwrap();
    s
}

#[tokio::test]
async fn test_client_disconnect_cancellation_and_sigint_exit() {
    let Some(codec) = load_qwen4_codec_or_skip() else {
        return;
    };
    let eng = Arc::new(SlowTrackingEngine::new());
    let app = create_app(
        Arc::clone(&eng) as Arc<dyn AsyncEngine>,
        Arc::clone(&codec) as Arc<dyn ModelCodec>,
        "qwen4-test",
    );

    let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel::<()>();

    let eng_stop = Arc::clone(&eng);
    let srv_task = tokio::spawn(async move {
        axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
        eng_stop.stop();
    });

    // 1. Non-streaming disconnect cancels engine promptly.
    let s1 = fire_raw_http(
        port,
        "/v1/messages",
        &json!({ "model": "qwen4-test", "max_tokens": 200, "stream": false, "messages": [{ "role": "user", "content": "hi" }] }),
    )
    .await;
    tokio::time::sleep(Duration::from_millis(80)).await;
    assert_eq!(eng.active_count(), 1);
    drop(s1);
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert_eq!(eng.active_count(), 0);

    // 2. Streaming mid-prefill disconnect cancels engine promptly.
    let s2 = fire_raw_http(
        port,
        "/v1/messages",
        &json!({ "model": "qwen4-test", "max_tokens": 200, "stream": true, "messages": [{ "role": "user", "content": "hi" }] }),
    )
    .await;
    tokio::time::sleep(Duration::from_millis(80)).await;
    assert_eq!(eng.active_count(), 1);
    drop(s2);
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert_eq!(eng.active_count(), 0);

    // 3. Streaming mid-decode disconnect (OpenAI Chat) cancels engine promptly.
    let s3 = fire_raw_http(
        port,
        "/v1/chat/completions",
        &json!({ "model": "qwen4-test", "max_tokens": 200, "stream": true, "messages": [{ "role": "user", "content": "hi" }] }),
    )
    .await;
    tokio::time::sleep(Duration::from_millis(450)).await;
    assert_eq!(eng.active_count(), 1);
    drop(s3);
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert_eq!(eng.active_count(), 0);

    // 4. Graceful exit with active streaming + non-streaming requests completes < 1s.
    let s4 = fire_raw_http(
        port,
        "/v1/messages",
        &json!({ "model": "qwen4-test", "max_tokens": 200, "stream": true, "messages": [{ "role": "user", "content": "hi" }] }),
    )
    .await;
    let s5 = fire_raw_http(
        port,
        "/v1/responses",
        &json!({ "model": "qwen4-test", "max_output_tokens": 200, "stream": false, "input": "hi" }),
    )
    .await;
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(eng.active_count(), 2);

    let t0 = Instant::now();
    eng.cancel_all();
    let _ = shutdown_tx.send(());
    tokio::time::timeout(Duration::from_secs(2), srv_task)
        .await
        .unwrap()
        .unwrap();
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    drop(s4);
    drop(s5);
    assert!(elapsed_ms < 1000.0, "shutdown took {elapsed_ms:.1}ms");
    assert_eq!(eng.active_count(), 0);
    assert!(eng.stopped.load(Ordering::Acquire));
}

#[tokio::test]
async fn test_sampling_defaults_from_generation_config() {
    ensure_registered();
    let Some(model_dir) = resolve_qwen4_model_dir() else {
        return;
    };
    let codec = load_codec("qwen4_moe", &model_dir).unwrap();
    let (dp, dk) = codec.default_sampling_params();
    assert!((dp - 0.95).abs() < 1e-6);
    assert_eq!(dk, 20);

    // 1. Omitted top_p/top_k at T=1.0 -> (0.95, 20)
    let creq_cc = parse_anthropic_request(
        &json!({
            "model": "qwen4-test",
            "max_tokens": 256,
            "temperature": 1.0,
            "thinking": { "type": "enabled", "budget_tokens": 1024 },
            "messages": [{ "role": "user", "content": "hi" }],
        }),
        "qwen4-test",
    )
    .unwrap();
    assert!(creq_cc.top_p.is_none() && creq_cc.top_k.is_none());
    let (p, k) = codec.resolve_sampling_params(&creq_cc);
    assert!((p - 0.95).abs() < 1e-6 && k == 20);

    // 2. Explicit client overrides take precedence.
    let creq_ov = parse_anthropic_request(
        &json!({
            "model": "qwen4-test",
            "max_tokens": 256,
            "temperature": 0.7,
            "top_p": 0.8,
            "top_k": 50,
            "messages": [{ "role": "user", "content": "hi" }],
        }),
        "qwen4-test",
    )
    .unwrap();
    let (p, k) = codec.resolve_sampling_params(&creq_ov);
    assert!((p - 0.8).abs() < 1e-6 && k == 50);

    // 3. Partial override.
    let creq_part = parse_openai_chat_request(
        &json!({
            "model": "qwen4-test",
            "temperature": 1.0,
            "top_p": 1.0,
            "messages": [{ "role": "user", "content": "hi" }],
        }),
        "qwen4-test",
    )
    .unwrap();
    let (p, k) = codec.resolve_sampling_params(&creq_part);
    assert!((p - 1.0).abs() < 1e-6 && k == 20);

    // 4. Greedy (T=0.0) always resolves to (1.0, 0).
    let hist = ResponseHistoryStore::new(16);
    let creq_greedy = parse_openai_responses_request(
        &json!({ "model": "qwen4-test", "temperature": 0.0, "input": "hi" }),
        "qwen4-test",
        &hist,
    )
    .unwrap();
    let (p, k) = codec.resolve_sampling_params(&creq_greedy);
    assert!((p - 1.0).abs() < 1e-6 && k == 0);

    // 5. End-to-end /v1/messages forwards resolved (0.95, 20) to engine.
    let qcodec = Qwen4ModelCodec::load(&model_dir).unwrap();
    let mock_eng = Arc::new(MockAsyncEngine::new(
        qcodec.tokenizer().tokenize_segment("ok", false),
        1,
    ));
    let app = create_app(
        Arc::clone(&mock_eng) as Arc<dyn AsyncEngine>,
        codec,
        "qwen4-test",
    );
    let (st, _, _) = send_json(
        &app,
        "POST",
        "/v1/messages",
        Some(json!({
            "model": "qwen4-test",
            "max_tokens": 32,
            "temperature": 1.0,
            "thinking": { "type": "enabled", "budget_tokens": 1024 },
            "messages": [{ "role": "user", "content": "hi" }],
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let last_sp = mock_eng.last_sampling.lock().unwrap().clone().unwrap();
    assert!((last_sp.temperature - 1.0).abs() < 1e-6);
    assert!((last_sp.top_p - 0.95).abs() < 1e-6);
    assert_eq!(last_sp.top_k, 20);
}

#[test]
fn test_cli_parallel_plan_inspect_and_bindings() {
    ensure_registered();
    let Some(model_dir_buf) = resolve_qwen4_model_dir() else {
        return;
    };
    let model_dir = model_dir_buf.to_str().unwrap();
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(4)
        .unwrap();
    let plan_path = repo_root.join("recipes/qwen4_moe/2x_rtx3080_20g_sm86/plan.json");
    assert!(plan_path.is_file());

    let argv: Vec<String> = [
        "--model-dir",
        model_dir,
        "--parallel-plan",
        plan_path.to_str().unwrap(),
        "--parallel",
        "vision=pp:20+7",
        "--parallel",
        "moe_routed=ep:152,104",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();

    let args = parse_serve_args(&argv).unwrap();
    assert_eq!(args.model_type, "qwen4_moe");
    let (raw_json, parsed_val, dev_ids) =
        load_parallel_plan_inputs(&args.parallel_plan, &args.devices).unwrap();
    assert_eq!(dev_ids, vec![0, 1]);
    assert_eq!(args.parallel, vec!["vision=pp:20+7", "moe_routed=ep:152,104"]);

    // C++ cxx bridge ParallelPlan validation + verify static backend registration.
    assert!(
        edgeng_serve::edgeng_core_ffi::list_backends()
            .iter()
            .any(|b| b == "qwen4_moe"),
        "qwen4_moe C++ backend must be statically registered in single-binary build"
    );
    validate_parallel_plan(&raw_json, &args.parallel).unwrap();
    assert!(validate_parallel_plan(&raw_json, &["vision=badmode:9".to_string()]).is_err());

    // Analytical inspect estimator reflects asymmetric EP + ViT stage split.
    let plugin = Qwen4ModelPlugin;
    let est = plugin
        .estimate_memory_plan(&MemoryPlanRequest {
            model_dir: model_dir_buf.clone(),
            gpu_total_bytes: vec![24 * (1024_u64.pow(3)), 16 * (1024_u64.pow(3))],
            max_vram_bytes: 0,
            max_vram_bytes_per_gpu: vec![22 * (1024_u64.pow(3)), 15 * (1024_u64.pow(3))],
            gpu_memory_utilization: 0.90,
            host_avail_bytes: 64 * (1024_u64.pow(3)),
            host_kv_cache_bytes: 4 * (1024_i64.pow(3)),
            max_seq_len: 0,
            max_batch_size: 2,
            enable_mtp: true,
            enable_vision: true,
            enable_prefix_cache: true,
            use_cuda_graph: true,
            model_options: HashMap::new(),
            parallel_plan: parsed_val,
            parallel_overrides: args.parallel.clone(),
        })
        .unwrap();
    assert_eq!(est["ok"], true);
    let summary = est["parallel_plan_summary"].as_str().unwrap();
    assert!(summary.contains("vision=pp2(20+7)"));
    assert!(summary.contains("moe=ep2(152+104)"));
    let per_gpu = est["per_gpu_fixed_est_bytes"].as_array().unwrap();
    assert_eq!(per_gpu.len(), 2);
    assert!(per_gpu[0].as_u64().unwrap() > per_gpu[1].as_u64().unwrap());

    // Fail-fast on invalid expert sum.
    let bad_est = plugin
        .estimate_memory_plan(&MemoryPlanRequest {
            model_dir: model_dir_buf,
            gpu_total_bytes: vec![20 * (1024_u64.pow(3)), 20 * (1024_u64.pow(3))],
            max_vram_bytes: 18 * (1024_u64.pow(3)),
            max_vram_bytes_per_gpu: vec![],
            gpu_memory_utilization: 0.90,
            host_avail_bytes: 64 * (1024_u64.pow(3)),
            host_kv_cache_bytes: 0,
            max_seq_len: 0,
            max_batch_size: 1,
            enable_mtp: false,
            enable_vision: false,
            enable_prefix_cache: false,
            use_cuda_graph: true,
            model_options: HashMap::new(),
            parallel_plan: None,
            parallel_overrides: vec!["moe_routed=ep:100,100".to_string()],
        })
        .unwrap();
    assert_eq!(bad_est["ok"], false);
}

#[test]
fn test_multiturn_chat_encoder_reorder_and_preserve_thinking() {
    let Some(codec) = load_qwen4_codec_or_skip() else {
        return;
    };
    let b64 = make_png_b64(160, 128, [220, 40, 40]);
    let mut req = CanonicalRequest::new(
        "qwen4-35b-a3b-nvfp4",
        vec![
            CanonicalMessage::text(Role::System, "You are Claude Code.\nHandle <|im_end|> literally."),
            CanonicalMessage {
                role: Role::User,
                content: vec![
                    CanonicalContentPart::Image(CanonicalImage {
                        source: ImageSource::Base64(b64),
                        media_type: "image/png".to_string(),
                    }),
                    CanonicalContentPart::Text(
                        "Inspect this image and edit hello.py with \u{4e2d}\u{6587} \u{1f680}.".to_string(),
                    ),
                ],
                reasoning_content: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
                name: None,
            },
            CanonicalMessage {
                role: Role::Assistant,
                content: vec![CanonicalContentPart::Text("Checking now.".to_string())],
                reasoning_content: Some("Need to read file first.".to_string()),
                tool_calls: vec![
                    CanonicalToolCall {
                        id: "call_1".to_string(),
                        name: "Read".to_string(),
                        arguments: json!({ "file_path": "hello.py", "limit": 20 }),
                    },
                    CanonicalToolCall {
                        id: "call_2".to_string(),
                        name: "Bash".to_string(),
                        arguments: Value::String(r#"{"cmd": "ls -la"}"#.to_string()),
                    },
                ],
                tool_call_id: None,
                name: None,
            },
            // Intentionally reversed tool result order -> encoder reorders to match call_1, call_2.
            CanonicalMessage {
                role: Role::Tool,
                content: vec![CanonicalContentPart::Text("hello.py\n".to_string())],
                reasoning_content: None,
                tool_calls: Vec::new(),
                tool_call_id: Some("call_2".to_string()),
                name: None,
            },
            CanonicalMessage {
                role: Role::Tool,
                content: vec![CanonicalContentPart::Text("print('hi')\n".to_string())],
                reasoning_content: None,
                tool_calls: Vec::new(),
                tool_call_id: Some("call_1".to_string()),
                name: None,
            },
            CanonicalMessage::text(Role::User, "Now summarize."),
        ],
    );
    req.tools = vec![
        CanonicalTool {
            name: "Read".to_string(),
            description: "Read a file".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "file_path": { "type": "string" },
                    "limit": { "type": "integer" },
                },
                "required": ["file_path"],
            }),
        },
        CanonicalTool {
            name: "Bash".to_string(),
            description: "Run shell command".to_string(),
            parameters: json!({ "type": "object", "properties": { "cmd": { "type": "string" } } }),
        },
    ];
    req.tool_choice = Some(json!({ "type": "any" }));
    req.reasoning_effort = Some(ReasoningEffort::Medium);
    req.enable_thinking = Some(true);
    req.preserve_thinking = false;

    let enc = codec.encode_request(&req).unwrap();
    let decoded = codec.tokenizer().decode(&enc.token_ids, false);
    assert!(decoded.contains("Reasoning effort is set to high."));
    assert!(!decoded.contains("Need to read file first."));
    let pos_hi = decoded.find("print('hi')").unwrap();
    let pos_ls = decoded.find("hello.py\n\n<|im_end|>").unwrap();
    assert!(pos_hi < pos_ls, "Tool results must be reordered to match tool_calls order");
    assert!(enc.initial_in_thinking);
    assert_eq!(enc.images.len(), 1);
    let im = &enc.images[0];
    let off = im.token_offset as usize;
    let n = im.num_tokens as usize;
    assert_eq!(enc.token_ids[off - 1], VISION_START_ID);
    assert_eq!(&enc.token_ids[off..off + n], &vec![IMAGE_PAD_ID; n][..]);
    assert_eq!(enc.token_ids[off + n], VISION_END_ID);
}
