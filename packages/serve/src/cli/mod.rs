//! Grouped, plugin-aware CLI for EdgeNG (`edgeng serve | inspect | bench`).

pub mod inspect;
pub mod probe;
pub mod serve;
pub mod sizes;

use std::process::ExitCode;

use crate::bench::run_bench;

fn print_root_help() {
    print!(
        "usage: edgeng <command> [options]\n\n\
EdgeNG consumer-GPU LLM inference engine.\n\n\
Commands:\n\
  serve     Launch the HTTP/SSE inference server (OpenAI & Anthropic APIs)\n\
  inspect   Inspect GPUs, Host RAM, and estimated KV Cache Pool / auto max_seq_len\n\
  bench     Run the low-concurrency end-to-end throughput & prefix cache benchmark\n\n\
Examples:\n\
  edgeng inspect --model-dir /path/to/model --max-vram 18G --host-kv-cache-size 8G\n\
  edgeng inspect --model org/model-name --max-vram 18G\n\
  edgeng serve --model-dir /path/to/model --max-vram 18G --host-kv-cache-size 8G\n\
  edgeng serve --model org/model-name --max-vram 18G\n\
  edgeng serve --model-dir /path/to/model --help   # includes model-specific flags\n\
  edgeng bench --base-url http://127.0.0.1:8000 --model qwen4-35b-a3b-nvfp4\n"
    );
}

pub fn run_cli() -> ExitCode {
    let raw_argv: Vec<String> = std::env::args().skip(1).collect();
    let code = run_cli_from_args(&raw_argv);
    ExitCode::from(code.clamp(0, 255) as u8)
}

pub fn run_cli_from_args(raw_argv: &[String]) -> i32 {
    if raw_argv.is_empty() || raw_argv[0] == "-h" || raw_argv[0] == "--help" {
        print_root_help();
        return 0;
    }
    if raw_argv[0] == "-V" || raw_argv[0] == "--version" {
        let mut backends = edgeng_core_ffi::list_backends();
        backends.sort();
        let codecs = crate::codec::list_codec_plugins();
        let models = if backends.is_empty() {
            codecs
        } else {
            backends
        };
        let models_str = if models.is_empty() {
            "none".to_string()
        } else {
            models.join(",")
        };
        let cuda_archs = edgeng_core_ffi::compiled_cuda_archs()
            .split(';')
            .filter(|s| !s.is_empty())
            .map(|s| format!("sm_{s}"))
            .collect::<Vec<_>>()
            .join(",");
        println!(
            "edgeng {} (models: {models_str}; cuda_archs: {cuda_archs})",
            env!("CARGO_PKG_VERSION")
        );
        return 0;
    }

    let cmd = raw_argv[0].as_str();
    let (sub_cmd, sub_argv): (&str, &[String]) = match cmd {
        "serve" | "inspect" | "bench" => (cmd, &raw_argv[1..]),
        s if s.starts_with('-') => {
            // Backward compatibility: `edgeng --model-dir ...` routes to `serve`.
            ("serve", raw_argv)
        }
        other => {
            eprintln!("error: unknown command {other:?} (expected one of: serve, inspect, bench)");
            return 2;
        }
    };

    match sub_cmd {
        "serve" => serve::run_serve(sub_argv),
        "inspect" => inspect::run_inspect(sub_argv),
        "bench" => run_bench(sub_argv),
        _ => 2,
    }
}
