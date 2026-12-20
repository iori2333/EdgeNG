"""Command-line launcher for the EdgeNG serving server."""

from __future__ import annotations

import argparse
from pathlib import Path

import uvicorn

from edgeng_serve.app import create_app
from edgeng_serve.async_engine import NativeAsyncEngine
from edgeng_serve.codec_base import detect_model_type, load_codec


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="EdgeNG LLM Inference Server")
    p.add_argument("--model-dir", required=True, help="Path to model checkpoint directory")
    p.add_argument("--model-name", default="", help="Public model ID served on /v1/models")
    p.add_argument("--model-type", default="", help="Override model_type plugin name")
    p.add_argument("--plugin-so", default="", help="Optional path to libedgeng_model_*.so")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--devices", default="0,1", help="Comma-separated CUDA device IDs")
    p.add_argument("--max-seq-len", type=int, default=65536)
    p.add_argument("--max-batch-size", type=int, default=4)
    p.add_argument("--mtp-k", type=int, default=3)
    p.add_argument("--no-mtp", action="store_true")
    p.add_argument("--no-vision", action="store_true")
    p.add_argument("--no-prefix-cache", action="store_true")
    p.add_argument("--no-cuda-graph", action="store_true")
    p.add_argument("--no-prefault", action="store_true")
    p.add_argument("--force-fp32-gdn-verify", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    model_dir = str(Path(args.model_dir).resolve())
    model_type = args.model_type or detect_model_type(model_dir)
    model_name = args.model_name or Path(model_dir).name
    device_ids = [int(x.strip()) for x in args.devices.split(",") if x.strip()]

    print(f"[EdgeNG] Loading codec plugin for model_type={model_type!r}...", flush=True)
    codec = load_codec(model_type, model_dir)

    print(
        f"[EdgeNG] Starting C++ GPU engine on devices={device_ids} "
        f"(mtp_k={0 if args.no_mtp else args.mtp_k}, vision={not args.no_vision})...",
        flush=True,
    )
    engine = NativeAsyncEngine(
        model_type=model_type,
        model_dir=model_dir,
        device_ids=device_ids,
        max_seq_len=args.max_seq_len,
        max_batch_size=args.max_batch_size,
        max_mtp_k=args.mtp_k,
        use_cuda_graph=not args.no_cuda_graph,
        enable_mtp=not args.no_mtp,
        enable_vision=not args.no_vision,
        enable_prefix_cache=not args.no_prefix_cache,
        prefault_host_tables=not args.no_prefault,
        force_fp32_gdn_verify=args.force_fp32_gdn_verify,
        plugin_so_path=args.plugin_so,
    )
    engine.start_sync()
    m = engine.get_metrics()
    print(
        f"[EdgeNG] Engine ready! GPU0={m['weight_bytes_gpu0']/1e9:.2f}GB "
        f"GPU1={m['weight_bytes_gpu1']/1e9:.2f}GB "
        f"MTP={m['mtp_enabled']} Vision={m['vision_enabled']}",
        flush=True,
    )

    app = create_app(engine, codec, model_name=model_name)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
