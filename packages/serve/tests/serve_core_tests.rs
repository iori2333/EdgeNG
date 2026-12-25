//! Model-agnostic unit and integration tests for `edgeng-serve`.

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use axum::extract::{Path as AxumPath, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use edgeng_serve::cli::serve::build_serve_command;
use edgeng_serve::cli::sizes::{
    parse_byte_size, parse_kv_options, parse_max_seq_len, parse_max_vram,
};
use edgeng_serve::hf::{
    default_model_name_from_input, parse_model_source, resolve_model_source, HfModelSpec,
    HfResolveMode, HfResolveOptions, ModelSource,
};
use serde_json::json;

#[test]
fn test_cli_size_parsers_and_model_agnostic_help() {
    assert_eq!(parse_byte_size("18G", false).unwrap(), 18 * (1024_i64.pow(3)));
    assert_eq!(
        parse_byte_size("17.5GiB", false).unwrap(),
        (17.5 * (1024_u64.pow(3) as f64)) as i64
    );
    assert_eq!(
        parse_byte_size("4096M", false).unwrap(),
        4096 * (1024_i64.pow(2))
    );
    assert_eq!(parse_byte_size("8GB", false).unwrap(), 8 * 1_000_000_000);
    assert_eq!(parse_byte_size("0", false).unwrap(), 0);
    assert_eq!(parse_byte_size("off", false).unwrap(), 0);
    assert_eq!(parse_byte_size("auto", true).unwrap(), -1);
    assert!(parse_byte_size("auto", false).is_err());
    assert!(parse_byte_size("18XB", false).is_err());

    assert_eq!(parse_max_vram("").unwrap(), (0, vec![]));
    assert_eq!(parse_max_vram("auto").unwrap(), (0, vec![]));
    assert_eq!(
        parse_max_vram("18G").unwrap(),
        (18 * (1024_u64.pow(3)), vec![])
    );
    assert_eq!(
        parse_max_vram("18G,17.5G").unwrap(),
        (
            0,
            vec![
                18 * (1024_u64.pow(3)),
                (17.5 * (1024_u64.pow(3) as f64)) as u64,
            ]
        )
    );

    assert_eq!(parse_max_seq_len("auto").unwrap(), 0);
    assert_eq!(parse_max_seq_len("0").unwrap(), 0);
    assert_eq!(parse_max_seq_len("65536").unwrap(), 65536);
    assert_eq!(parse_max_seq_len("128k").unwrap(), 131072);
    assert!(parse_max_seq_len("128").is_err());

    let kv = parse_kv_options(&["k1=v1".to_string(), "k2 = v2".to_string()]).unwrap();
    assert_eq!(kv.get("k1").map(String::as_str), Some("v1"));
    assert_eq!(kv.get("k2").map(String::as_str), Some("v2"));
    assert!(parse_kv_options(&["bad_opt".to_string()]).is_err());

    // Core `edgeng serve` parser without a model plugin exposes zero qwen4 flags.
    let mut cmd = build_serve_command(None, None);
    let help = cmd.render_help().to_string();
    assert!(help.contains("Device & Memory Budget:"));
    assert!(help.contains("Runtime & Scheduling:"));
    assert!(help.contains("--max-vram"));
    assert!(help.contains("--host-kv-cache-size"));
    assert!(help.contains("--hf-revision"));
    assert!(!help.to_lowercase().contains("qwen4"));
}

#[test]
fn test_cli_serve_warmup_flag() {
    let cmd = build_serve_command(None, None);
    let m_def = cmd
        .clone()
        .try_get_matches_from(["edgeng serve", "--model-dir", "/tmp/model"])
        .unwrap();
    assert!(!m_def.get_flag("no_warmup"));

    let m_skip = cmd
        .try_get_matches_from(["edgeng serve", "--model-dir", "/tmp/model", "--no-warmup"])
        .unwrap();
    assert!(m_skip.get_flag("no_warmup"));
}

#[test]
fn test_hf_model_source_parsing() {
    // Valid HF repo IDs (bare, with revision, and hf:// prefix).
    assert_eq!(
        parse_model_source("RadixArk/Qwen4-35B-A3B-NVFP4"),
        ModelSource::HuggingFace(HfModelSpec {
            repo_id: "RadixArk/Qwen4-35B-A3B-NVFP4".to_string(),
            revision: None,
        })
    );
    assert_eq!(
        parse_model_source("RadixArk/Qwen4-35B-A3B-NVFP4@main"),
        ModelSource::HuggingFace(HfModelSpec {
            repo_id: "RadixArk/Qwen4-35B-A3B-NVFP4".to_string(),
            revision: Some("main".to_string()),
        })
    );
    assert_eq!(
        parse_model_source("hf://RadixArk/Qwen4-35B-A3B-Dflash2@v1.0"),
        ModelSource::HuggingFace(HfModelSpec {
            repo_id: "RadixArk/Qwen4-35B-A3B-Dflash2".to_string(),
            revision: Some("v1.0".to_string()),
        })
    );

    // Explicit paths and existing directories stay local.
    assert!(matches!(
        parse_model_source("/tmp/nonexistent/model"),
        ModelSource::Local(_)
    ));
    assert!(matches!(
        parse_model_source("./relative/model"),
        ModelSource::Local(_)
    ));
    assert!(matches!(
        parse_model_source("../parent/model"),
        ModelSource::Local(_)
    ));
    assert!(matches!(
        parse_model_source("owner/repo/extra"),
        ModelSource::Local(_)
    ));
    assert!(matches!(parse_model_source("/tmp"), ModelSource::Local(_)));

    // Default model name uses repo basename for HF IDs rather than commit SHA.
    assert_eq!(
        default_model_name_from_input(
            "RadixArk/Qwen4-35B-A3B-NVFP4",
            &PathBuf::from("/cache/snapshots/0123456789abcdef0123456789abcdef01234567")
        ),
        "Qwen4-35B-A3B-NVFP4"
    );
    assert_eq!(
        default_model_name_from_input(
            "/data/my-local-model",
            &PathBuf::from("/data/my-local-model")
        ),
        "my-local-model"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_hf_download_config_only_and_full_weights_with_cache_reuse() {
    let api_hits = Arc::new(AtomicUsize::new(0));
    let weight_hits = Arc::new(AtomicUsize::new(0));
    let sha = "0123456789abcdef0123456789abcdef01234567";

    let api_hits_c = Arc::clone(&api_hits);
    let weight_hits_c = Arc::clone(&weight_hits);

    let app = Router::new()
        .route(
            "/api/models/{org}/{repo}/revision/{rev}",
            get(move |State((api_c, _)): State<(Arc<AtomicUsize>, Arc<AtomicUsize>)>| async move {
                api_c.fetch_add(1, Ordering::Relaxed);
                Json(json!({
                    "sha": sha,
                    "siblings": [
                        { "rfilename": "config.json" },
                        { "rfilename": "model.safetensors" },
                        { "rfilename": "pytorch_model.bin" },
                        { "rfilename": "README.md" },
                    ]
                }))
            }),
        )
        .route(
            "/{org}/{repo}/resolve/{rev}/{file}",
            get(
                move |State((_, w_c)): State<(Arc<AtomicUsize>, Arc<AtomicUsize>)>,
                      AxumPath((_, _, _, file)): AxumPath<(String, String, String, String)>,
                      headers: HeaderMap| async move {
                    let (bytes, etag): (Vec<u8>, &str) = match file.as_str() {
                        "config.json" => (
                            br#"{"model_type":"demo_model"}"#.to_vec(),
                            "\"etag-config-1\"",
                        ),
                        "model.safetensors" => {
                            w_c.fetch_add(1, Ordering::Relaxed);
                            (b"FAKE_SAFETENSORS_PAYLOAD_0123456789".to_vec(), "\"etag-weights-1\"")
                        }
                        _ => return StatusCode::NOT_FOUND.into_response(),
                    };

                    if let Some(range_hdr) = headers.get(header::RANGE).and_then(|v| v.to_str().ok())
                    {
                        if let Some(start_str) =
                            range_hdr.strip_prefix("bytes=").and_then(|s| s.strip_suffix('-'))
                        {
                            if let Ok(start) = start_str.parse::<usize>() {
                                if start < bytes.len() {
                                    return Response::builder()
                                        .status(StatusCode::PARTIAL_CONTENT)
                                        .header(header::ETAG, etag)
                                        .header(header::CONTENT_LENGTH, bytes.len() - start)
                                        .body(axum::body::Body::from(bytes[start..].to_vec()))
                                        .unwrap();
                                }
                            }
                        }
                    }

                    Response::builder()
                        .status(StatusCode::OK)
                        .header(header::ETAG, etag)
                        .header(header::CONTENT_LENGTH, bytes.len())
                        .body(axum::body::Body::from(bytes))
                        .unwrap()
                },
            ),
        )
        .with_state((api_hits_c, weight_hits_c));

    let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let srv = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let tmp_cache = std::env::temp_dir().join(format!(
        "edgeng_hf_test_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_cache);
    std::fs::create_dir_all(&tmp_cache).unwrap();

    let opts = HfResolveOptions {
        endpoint: Some(format!("http://127.0.0.1:{port}")),
        cache_dir: Some(tmp_cache.clone()),
        ..Default::default()
    };

    // 1. ConfigOnly (used by `edgeng inspect`) fetches ONLY config.json, NOT weights.
    let snap_cfg = resolve_model_source("demo/toy-model", HfResolveMode::ConfigOnly, &opts).unwrap();
    assert!(snap_cfg.join("config.json").is_file());
    assert!(!snap_cfg.join("model.safetensors").exists());
    assert!(!snap_cfg.join("README.md").exists());
    assert_eq!(weight_hits.load(Ordering::Relaxed), 0);

    // 2. Second ConfigOnly hits local cache with ZERO additional API calls.
    let hits_before = api_hits.load(Ordering::Relaxed);
    let snap_cfg2 = resolve_model_source("demo/toy-model", HfResolveMode::ConfigOnly, &opts).unwrap();
    assert_eq!(snap_cfg, snap_cfg2);
    assert_eq!(api_hits.load(Ordering::Relaxed), hits_before);

    // 3. FullWeights downloads model.safetensors (skipping README.md & legacy pytorch_model.bin).
    let snap_full =
        resolve_model_source("demo/toy-model", HfResolveMode::FullWeights, &opts).unwrap();
    assert_eq!(snap_full, snap_cfg);
    assert!(snap_full.join("model.safetensors").is_file());
    assert!(!snap_full.join("pytorch_model.bin").exists());
    assert!(!snap_full.join("README.md").exists());
    assert_eq!(
        std::fs::read(snap_full.join("model.safetensors")).unwrap(),
        b"FAKE_SAFETENSORS_PAYLOAD_0123456789"
    );

    // 4. Subsequent FullWeights reuses cached snapshot with ZERO network requests.
    let api_before_reuse = api_hits.load(Ordering::Relaxed);
    let snap_reuse =
        resolve_model_source("demo/toy-model", HfResolveMode::FullWeights, &opts).unwrap();
    assert_eq!(snap_reuse, snap_full);
    assert_eq!(api_hits.load(Ordering::Relaxed), api_before_reuse);

    // 5. Passing the resolved local snapshot path directly works with zero network traffic.
    let local_res = resolve_model_source(
        snap_full.to_str().unwrap(),
        HfResolveMode::FullWeights,
        &HfResolveOptions::default(),
    )
    .unwrap();
    assert_eq!(local_res, snap_full);

    srv.abort();
    let _ = std::fs::remove_dir_all(&tmp_cache);
}

