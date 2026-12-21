//! Pure-Rust low-concurrency (C = 1..4) E2E HTTP benchmark and Prefix Cache validator.

use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use clap::{Arg, Command};
use futures_util::future::try_join_all;
use futures_util::StreamExt;
use serde_json::{json, Value};

const USER_PROMPTS: [&str; 4] = [
    "Summarize in 4 short bullet points how EdgeNG minimizes PCIe communication latency on dual RTX 3080.",
    "Explain in 4 short bullet points how EdgeNG fits Qwen4-35B-A3B-NVFP4 into 2x20GB VRAM while supporting long context.",
    "List 4 key CUDA sm_86 kernel optimizations used in EdgeNG for GDN and Sparse Attention.",
    "Describe in 4 short bullet points how EdgeNG integrates Rust serving with C++ without host stalls.",
];

fn build_shared_system_prompt(target_words: usize) -> String {
    let header = "You are an expert C++20 and CUDA performance engineer working on EdgeNG, \
        a consumer-GPU LLM inference engine targeting sm_86 (RTX 3080 20GB). \
        Answer questions accurately and concisely based on the workspace context below.\n\n";
    let chunk = "### Architecture Module Notes\n\
        - packages/core/: StaticArena, UnifiedStatePool (GPU+Host paged KV and GDN snapshots), \
        SpeculativeScheduler, CudaGraphPool (CUDA 13.5 conditional WHILE graphs), \
        WorkerGroup (1-thread-per-GPU), SafetensorsArchive (zero-copy mmap), AsyncServingEngine (Linux eventfd).\n\
        - packages/kernels/sm86/: NVFP4->INT8 Tensor Core persistent MoE kernel, \
        W8A8 INT8 Linear (long-K GEMV, short-K MMA, tiled prefill), \
        Gated DeltaNet (30L Chunk-32 WY prefill + BF16/FP32 read-only verify + fast commit), \
        Sparse Indexer + INT8 KV FlashDecode (10L QSA Top-512 active blocks), \
        mHC Hyper-Connection fused post+pre-mix and TP2 Top-K rejection sampler.\n\
        - packages/comm/pcie_dual/: Zero-NCCL dual-GPU AllReduce over pinned host_mapped_shm \
        with split-phase compute/communication overlap.\n\
        - packages/models/qwen4_moe/: 40-layer hybrid Qwen4-35B-A3B-NVFP4 runner, \
        20.48GB Host RAM mmap PLE N-gram table, 1-layer MTP speculative draft with INT4-G64 LMHead, \
        27-layer CUDA/cuBLAS ViT vision encoder with 3D MRoPE, and two-tier GPU+Host Prefix Cache.\n\n";

    let mut out = String::from(header);
    let mut wcount = header.split_whitespace().count();
    let mut sec = 1usize;
    while wcount < target_words {
        let block = format!("## Section {sec}\n{chunk}");
        wcount += block.split_whitespace().count();
        out.push_str(&block);
        sec += 1;
    }
    out
}

#[derive(Debug, Clone)]
struct RequestResult {
    req_idx: usize,
    prompt_tokens: usize,
    cached_tokens: usize,
    output_tokens: usize,
    ttft_ms: f64,
    e2e_ms: f64,
    tpot_ms: f64,
    decode_tps: f64,
    text: String,
}

async fn send_anthropic_stream(
    client: &reqwest::Client,
    base_url: &str,
    model: &str,
    system_text: &str,
    messages: &[Value],
    max_tokens: i32,
    req_idx: usize,
    thinking_enabled: bool,
) -> Result<RequestResult> {
    let thinking = if thinking_enabled {
        json!({ "type": "enabled", "budget_tokens": 128 })
    } else {
        json!({ "type": "disabled" })
    };
    let payload = json!({
        "model": model,
        "max_tokens": max_tokens,
        "stream": true,
        "temperature": 0.0,
        "system": [{
            "type": "text",
            "text": system_text,
            "cache_control": { "type": "ephemeral" }
        }],
        "thinking": thinking,
        "messages": messages,
    });

    let url = format!("{}/v1/messages", base_url.trim_end_matches('/'));
    let t0 = Instant::now();
    let resp = client
        .post(&url)
        .json(&payload)
        .send()
        .await
        .with_context(|| format!("POST {url} failed"))?;
    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        bail!("HTTP {status}: {body}");
    }

    let mut first_tok_t: Option<Instant> = None;
    let mut text_out = String::new();
    let mut prompt_tokens = 0usize;
    let mut cached_tokens = 0usize;
    let mut output_tokens = 0usize;

    let mut ev_name = String::new();
    let mut line_buf = String::new();
    let mut byte_stream = resp.bytes_stream();

    while let Some(chunk) = byte_stream.next().await {
        let chunk = chunk?;
        line_buf.push_str(&String::from_utf8_lossy(&chunk));
        while let Some(pos) = line_buf.find('\n') {
            let line = line_buf[..pos].trim_end_matches('\r').to_string();
            line_buf.drain(..=pos);
            if let Some(ev) = line.strip_prefix("event: ") {
                ev_name = ev.trim().to_string();
            } else if let Some(raw_data) = line.strip_prefix("data: ") {
                let Ok(data) = serde_json::from_str::<Value>(raw_data) else {
                    continue;
                };
                if ev_name == "message_start" {
                    if let Some(u) = data.get("message").and_then(|m| m.get("usage")) {
                        cached_tokens = u
                            .get("cache_read_input_tokens")
                            .and_then(Value::as_u64)
                            .unwrap_or(0) as usize;
                        let uncached = u
                            .get("input_tokens")
                            .and_then(Value::as_u64)
                            .unwrap_or(0) as usize;
                        prompt_tokens = uncached + cached_tokens;
                    }
                } else if ev_name == "content_block_delta" {
                    if let Some(d) = data.get("delta") {
                        let dtype = d.get("type").and_then(Value::as_str).unwrap_or("");
                        if matches!(dtype, "text_delta" | "thinking_delta" | "input_json_delta") {
                            if first_tok_t.is_none() {
                                first_tok_t = Some(Instant::now());
                            }
                            if dtype == "text_delta" {
                                if let Some(t) = d.get("text").and_then(Value::as_str) {
                                    text_out.push_str(t);
                                }
                            }
                        }
                    }
                } else if ev_name == "message_delta" {
                    if let Some(u) = data.get("usage") {
                        if let Some(c) = u.get("cache_read_input_tokens").and_then(Value::as_u64) {
                            cached_tokens = c as usize;
                        }
                        if let Some(inp) = u.get("input_tokens").and_then(Value::as_u64) {
                            prompt_tokens = inp as usize + cached_tokens;
                        }
                        output_tokens = u
                            .get("output_tokens")
                            .and_then(Value::as_u64)
                            .unwrap_or(0) as usize;
                    }
                }
            }
        }
    }

    let e2e_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let ttft_ms = first_tok_t
        .map(|t| t.duration_since(t0).as_secs_f64() * 1000.0)
        .unwrap_or(e2e_ms);
    let decode_ms = (e2e_ms - ttft_ms).max(0.001);
    let gen_after_first = output_tokens.saturating_sub(1).max(1) as f64;
    let tpot_ms = decode_ms / gen_after_first;
    let decode_tps = (gen_after_first * 1000.0) / decode_ms;

    Ok(RequestResult {
        req_idx,
        prompt_tokens,
        cached_tokens,
        output_tokens,
        ttft_ms,
        e2e_ms,
        tpot_ms,
        decode_tps,
        text: text_out,
    })
}

async fn run_concurrency_wave(
    client: &reqwest::Client,
    base_url: &str,
    model: &str,
    system_prompts: &[String],
    user_prompts: &[String],
    max_tokens: i32,
    label: &str,
) -> Result<Vec<RequestResult>> {
    let t0 = Instant::now();
    let futs = user_prompts.iter().enumerate().map(|(i, up)| {
        let sys = &system_prompts[i];
        let msgs = vec![json!({ "role": "user", "content": up })];
        async move {
            send_anthropic_stream(client, base_url, model, sys, &msgs, max_tokens, i, false).await
        }
    });
    let results = try_join_all(futs).await?;
    let wall_s = t0.elapsed().as_secs_f64().max(1e-6);

    let n = results.len() as f64;
    let ttft_mean = results.iter().map(|r| r.ttft_ms).sum::<f64>() / n;
    let ttft_max = results.iter().map(|r| r.ttft_ms).fold(0.0f64, f64::max);
    let tpot_mean = results.iter().map(|r| r.tpot_ms).sum::<f64>() / n;
    let e2e_mean = results.iter().map(|r| r.e2e_ms).sum::<f64>() / n;
    let e2e_max = results.iter().map(|r| r.e2e_ms).fold(0.0f64, f64::max);
    let total_out: usize = results.iter().map(|r| r.output_tokens).sum();
    let total_in: usize = results.iter().map(|r| r.prompt_tokens).sum();
    let total_cached: usize = results.iter().map(|r| r.cached_tokens).sum();
    let agg_out_tps = total_out as f64 / wall_s;

    println!(
        "[{label}] C={} | wall={:.1}ms | TTFT(mean/max)={ttft_mean:.1}/{ttft_max:.1}ms | \
         TPOT(mean)={tpot_mean:.2}ms ({:.1} tok/s/req) | E2E(mean/max)={e2e_mean:.1}/{e2e_max:.1}ms | \
         cached={total_cached}/{total_in} ({:.1}%) | agg_out={agg_out_tps:.1} tok/s",
        results.len(),
        wall_s * 1000.0,
        1000.0 / tpot_mean.max(1e-6),
        100.0 * total_cached as f64 / total_in.max(1) as f64,
    );
    Ok(results)
}

async fn run_benchmark(base_url: &str, model: &str, max_tokens: i32) -> Result<()> {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(180))
        .build()?;

    let base = base_url.trim_end_matches('/');
    let health: Value = client.get(format!("{base}/health")).send().await?.json().await?;
    let m_start: Value = client.get(format!("{base}/metrics")).send().await?.json().await?;
    println!("=== EdgeNG Low-Concurrency E2E Benchmark ({base_url}) ===");
    println!("Health: {health} | Initial Metrics: {m_start}");

    // Warm up CUDA graphs with a tiny request first so measurements are steady-state.
    let _ = send_anthropic_stream(
        &client,
        base,
        model,
        "You are concise.",
        &[json!({ "role": "user", "content": "Say ok." })],
        16,
        0,
        false,
    )
    .await?;

    // 1. Exactness Gate: Cold vs Prefix-Cached Greedy Generation (3.5K)
    let sys_3k5 = build_shared_system_prompt(2300);
    println!("\n--- [1] Prefix Cache Exactness Gate (3.5K Shared System+Repo Context) ---");
    let r_cold = send_anthropic_stream(
        &client,
        base,
        model,
        &sys_3k5,
        &[json!({ "role": "user", "content": USER_PROMPTS[0] })],
        96,
        0,
        false,
    )
    .await?;
    let r_other = send_anthropic_stream(
        &client,
        base,
        model,
        &sys_3k5,
        &[json!({ "role": "user", "content": USER_PROMPTS[1] })],
        64,
        0,
        false,
    )
    .await?;
    let r_cached = send_anthropic_stream(
        &client,
        base,
        model,
        &sys_3k5,
        &[json!({ "role": "user", "content": USER_PROMPTS[0] })],
        96,
        0,
        false,
    )
    .await?;
    let exact_3k5 = r_cold.text == r_cached.text;
    println!(
        "  Cold  : in={} cached={} TTFT={:.1}ms out={} ({:.1} tok/s)",
        r_cold.prompt_tokens, r_cold.cached_tokens, r_cold.ttft_ms, r_cold.output_tokens, r_cold.decode_tps
    );
    println!(
        "  Other : in={} cached={} TTFT={:.1}ms out={} ({:.1} tok/s)",
        r_other.prompt_tokens, r_other.cached_tokens, r_other.ttft_ms, r_other.output_tokens, r_other.decode_tps
    );
    println!(
        "  Cached: in={} cached={} TTFT={:.1}ms out={} ({:.1} tok/s) | TTFT speedup={:.1}x | exact_match={exact_3k5}",
        r_cached.prompt_tokens,
        r_cached.cached_tokens,
        r_cached.ttft_ms,
        r_cached.output_tokens,
        r_cached.decode_tps,
        r_cold.ttft_ms / r_cached.ttft_ms.max(0.1),
    );
    if !exact_3k5 {
        let cold_snip: String = r_cold.text.chars().take(200).collect();
        let cached_snip: String = r_cached.text.chars().take(200).collect();
        println!("  [WARN] Diff!\n  Cold  : {cold_snip:?}\n  Cached: {cached_snip:?}");
    }

    // 2. 6K Sparse-Attention Prefix Exactness Gate (>2048 indexer threshold)
    let sys_6k = build_shared_system_prompt(4100);
    println!("\n--- [2] Long-Context Sparse Prefix Cache Gate (~6K > 2048 Indexer) ---");
    let r6_cold = send_anthropic_stream(
        &client,
        base,
        model,
        &sys_6k,
        &[json!({ "role": "user", "content": USER_PROMPTS[2] })],
        64,
        0,
        false,
    )
    .await?;
    let _r6_other = send_anthropic_stream(
        &client,
        base,
        model,
        &sys_6k,
        &[json!({ "role": "user", "content": USER_PROMPTS[3] })],
        32,
        0,
        false,
    )
    .await?;
    let r6_cached = send_anthropic_stream(
        &client,
        base,
        model,
        &sys_6k,
        &[json!({ "role": "user", "content": USER_PROMPTS[2] })],
        64,
        0,
        false,
    )
    .await?;
    let exact_6k = r6_cold.text == r6_cached.text;
    println!(
        "  6K Cold  : in={} cached={} TTFT={:.1}ms",
        r6_cold.prompt_tokens, r6_cold.cached_tokens, r6_cold.ttft_ms
    );
    println!(
        "  6K Cached: in={} cached={} TTFT={:.1}ms | TTFT speedup={:.1}x | exact_match={exact_6k}",
        r6_cached.prompt_tokens,
        r6_cached.cached_tokens,
        r6_cached.ttft_ms,
        r6_cold.ttft_ms / r6_cached.ttft_ms.max(0.1),
    );

    // 3. Multi-Turn Agent Continuation (Turn 1 -> Turn 2 -> Turn 3)
    println!("\n--- [3] Multi-Turn Agent Continuation (Growing Prefix Hit) ---");
    let mt_sys = format!("{}\n[Session: multi-turn-demo]", build_shared_system_prompt(2350));
    let mut msgs = vec![json!({ "role": "user", "content": USER_PROMPTS[0] })];
    for turn in 1..=3usize {
        let rt = send_anthropic_stream(&client, base, model, &mt_sys, &msgs, 80, 0, false).await?;
        println!(
            "  Turn {turn}: in={} cached={} ({:.1}%) TTFT={:.1}ms out={} ({:.1} tok/s)",
            rt.prompt_tokens,
            rt.cached_tokens,
            100.0 * rt.cached_tokens as f64 / rt.prompt_tokens.max(1) as f64,
            rt.ttft_ms,
            rt.output_tokens,
            rt.decode_tps,
        );
        msgs.push(json!({ "role": "assistant", "content": rt.text }));
        msgs.push(json!({
            "role": "user",
            "content": format!("Follow-up {turn}: {}", USER_PROMPTS[turn % USER_PROMPTS.len()]),
        }));
    }

    // 4. Low-Concurrency C = 1, 2, 4 E2E Benchmark (Warm Shared 3.5K Prefix)
    println!(
        "\n--- [4] Low-Concurrency C=1, 2, 4 Benchmark (Shared 3.5K Prefix, out={max_tokens}) ---"
    );
    let shared_sys = format!("{}\n[Session: concurrency-bench]", build_shared_system_prompt(2320));
    let _ = send_anthropic_stream(
        &client,
        base,
        model,
        &shared_sys,
        &[json!({ "role": "user", "content": "Prime cache." })],
        8,
        0,
        false,
    )
    .await?;
    for wc in [2usize, 4] {
        let client_ref = &client;
        let futs = (0..wc).map(|i| {
            let sys = &shared_sys;
            let msgs = vec![json!({ "role": "user", "content": format!("Warmup C={wc} req {i}") })];
            async move {
                send_anthropic_stream(client_ref, base, model, sys, &msgs, 12, i, false).await
            }
        });
        let _ = try_join_all(futs).await?;
    }

    for c in [1usize, 2, 4] {
        let syss = vec![shared_sys.clone(); c];
        let usrs: Vec<String> = (0..c)
            .map(|i| format!("[Wave C={c} Req {i}] {}", USER_PROMPTS[i]))
            .collect();
        let res = run_concurrency_wave(
            &client,
            base,
            model,
            &syss,
            &usrs,
            max_tokens,
            &format!("WarmPrefix-C{c}"),
        )
        .await?;
        if c == 4 {
            println!("  [C=4 Output Coherence Sanity Check]:");
            for r in &res {
                let snippet: String = r.text.replace('\n', " ").chars().take(95).collect();
                println!(
                    "    Req {} (in={}, cached={}, out={}): {snippet:?}",
                    r.req_idx, r.prompt_tokens, r.cached_tokens, r.output_tokens
                );
            }
        }
    }

    // 5. Cold-Prefix C = 1, 2, 4 (unique system prefix per request)
    println!(
        "\n--- [5] Low-Concurrency C=1, 2, 4 Benchmark (Cold Unique 3.5K Prefix, out={max_tokens}) ---"
    );
    for c in [1usize, 2, 4] {
        let syss: Vec<String> = (0..c)
            .map(|i| format!("[UniqueCold C={c} Req {i}]\n{sys_3k5}"))
            .collect();
        let usrs: Vec<String> = (0..c).map(|i| USER_PROMPTS[i].to_string()).collect();
        let _ = run_concurrency_wave(
            &client,
            base,
            model,
            &syss,
            &usrs,
            max_tokens,
            &format!("ColdPrefix-C{c}"),
        )
        .await?;
    }

    let m_end: Value = client.get(format!("{base}/metrics")).send().await?.json().await?;
    println!("\n=== Final Server /metrics ===");
    println!("{}", serde_json::to_string_pretty(&m_end)?);
    Ok(())
}

pub fn run_bench(argv: &[String]) -> i32 {
    let cmd = Command::new("edgeng bench")
        .about("EdgeNG Low-Concurrency E2E Benchmark")
        .disable_version_flag(true)
        .arg(
            Arg::new("base_url")
                .long("base-url")
                .default_value("http://127.0.0.1:18090")
                .help("Target EdgeNG server base URL"),
        )
        .arg(
            Arg::new("model")
                .long("model")
                .default_value("qwen4-35b-a3b-nvfp4")
                .help("Model ID to request"),
        )
        .arg(
            Arg::new("max_tokens")
                .long("max-tokens")
                .default_value("128")
                .value_parser(clap::value_parser!(i32))
                .help("Max output tokens per concurrency wave request"),
        );

    let mut full_argv = Vec::with_capacity(argv.len() + 1);
    full_argv.push("edgeng bench".to_string());
    full_argv.extend_from_slice(argv);

    let matches = match cmd.try_get_matches_from(&full_argv) {
        Ok(m) => m,
        Err(e) => {
            let _ = e.print();
            return e.exit_code();
        }
    };

    let base_url = matches
        .get_one::<String>("base_url")
        .cloned()
        .unwrap_or_else(|| "http://127.0.0.1:18090".to_string());
    let model = matches
        .get_one::<String>("model")
        .cloned()
        .unwrap_or_else(|| "qwen4-35b-a3b-nvfp4".to_string());
    let max_tokens = *matches.get_one::<i32>("max_tokens").unwrap_or(&128);

    let rt = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(r) => r,
        Err(e) => {
            eprintln!("error: failed to start Tokio runtime: {e}");
            return 1;
        }
    };

    match rt.block_on(run_benchmark(&base_url, &model, max_tokens)) {
        Ok(()) => 0,
        Err(err) => {
            eprintln!("error: {err:#}");
            1
        }
    }
}
