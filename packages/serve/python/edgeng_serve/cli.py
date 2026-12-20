"""Grouped, plugin-aware CLI for EdgeNG (`edgeng serve | inspect | bench`).

Shared CLI options stay strictly model- and hardware-agnostic; model-specific
options are dynamically declared by each model codec plugin via
`BaseModelCodec.register_cli_args()` and `BaseModelCodec.extract_model_options()`.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from edgeng_serve.codec_base import (
    BaseModelCodec,
    detect_model_type,
    get_codec_class,
    load_codec,
)

_GIB = 1024**3
_MIB = 1024**2
_SUBCOMMANDS = ("serve", "inspect", "bench")

_SIZE_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*([a-zA-Z]*)\s*$")
_UNIT_MULTIPLIERS: dict[str, int] = {
    "": 1,
    "b": 1,
    "k": 1024,
    "ki": 1024,
    "kib": 1024,
    "kb": 1000,
    "m": 1024**2,
    "mi": 1024**2,
    "mib": 1024**2,
    "mb": 1000**2,
    "g": 1024**3,
    "gi": 1024**3,
    "gib": 1024**3,
    "gb": 1000**3,
    "t": 1024**4,
    "ti": 1024**4,
    "tib": 1024**4,
    "tb": 1000**4,
}


def parse_byte_size(raw: str, *, allow_auto: bool = False) -> int:
    """Parse a human-readable byte size (e.g. '18G', '17.5GiB', '4096M', '0', 'auto').

    Binary units (K/M/G/T, KiB/MiB/GiB/TiB) use powers of 1024; SI units
    (KB/MB/GB/TB) use powers of 1000. Returns -1 for 'auto' when `allow_auto=True`.
    """
    s = str(raw).strip().lower()
    if allow_auto and s in ("auto", "-1"):
        return -1
    if s in ("0", "off", "none", "disabled"):
        return 0
    m = _SIZE_RE.match(s)
    if not m:
        raise ValueError(
            f"Invalid byte size {raw!r} (expected e.g. '18G', '17.5GiB', '4096M', '0'"
            + (", or 'auto'" if allow_auto else "")
            + ")"
        )
    val = float(m.group(1))
    unit = m.group(2).lower()
    if unit not in _UNIT_MULTIPLIERS:
        raise ValueError(f"Unsupported size unit {unit!r} in {raw!r}")
    out = int(val * _UNIT_MULTIPLIERS[unit])
    if out < 0:
        raise ValueError(f"Byte size must be non-negative: {raw!r}")
    return out


def parse_max_vram(raw: str) -> tuple[int, list[int]]:
    """Parse `--max-vram` as either auto, a uniform size ('18G'), or per-GPU CSV ('18G,17.5G')."""
    s = str(raw or "").strip()
    if not s or s.lower() == "auto":
        return 0, []
    parts = [p.strip() for p in s.split(",") if p.strip()]
    if not parts:
        return 0, []
    if len(parts) == 1:
        b = parse_byte_size(parts[0], allow_auto=True)
        return (0 if b <= 0 else b), []
    per_gpu: list[int] = []
    for p in parts:
        b = parse_byte_size(p, allow_auto=True)
        per_gpu.append(0 if b <= 0 else b)
    return 0, per_gpu


def parse_max_seq_len(raw: str) -> int:
    """Parse `--max-seq-len` as 'auto'/'0' (0 = auto-derive) or a token count (e.g. '65536', '128k')."""
    s = str(raw or "auto").strip().lower()
    if s in ("auto", "0"):
        return 0
    if s.endswith("k") and s[:-1].isdigit():
        val = int(s[:-1]) * 1024
    elif s.isdigit():
        val = int(s)
    else:
        raise ValueError(
            f"Invalid --max-seq-len {raw!r} (expected 'auto', a positive integer, or e.g. '64k')"
        )
    if val < 256:
        raise ValueError(f"--max-seq-len must be 'auto' or >= 256, got {val}")
    return val


def parse_kv_options(items: list[str] | None) -> dict[str, str]:
    """Parse repeatable `--model-opt KEY=VALUE` flags into a string dictionary."""
    opts: dict[str, str] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"Invalid --model-opt {item!r}: expected KEY=VALUE")
        k, v = item.split("=", 1)
        k = k.strip()
        if not k:
            raise ValueError(f"Empty key in --model-opt {item!r}")
        opts[k] = v.strip()
    return opts


def _resolve_model_plugin_hint(
    argv: list[str],
) -> tuple[str | None, type[BaseModelCodec] | None]:
    """Pre-scan argv for `--model-dir` / `--model-type` so plugin flags appear even in `--help`."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--model-dir", default="")
    pre.add_argument("--model-type", default="")
    known, _ = pre.parse_known_args(argv)

    model_type = (known.model_type or "").strip()
    if not model_type and known.model_dir:
        try:
            model_type = detect_model_type(str(Path(known.model_dir).resolve()))
        except Exception:
            model_type = ""
    if not model_type:
        return None, None
    return model_type, get_codec_class(model_type)


def _add_shared_engine_groups(
    parser: argparse.ArgumentParser,
    *,
    include_server_group: bool,
    model_type_hint: str | None,
    codec_cls: type[BaseModelCodec] | None,
) -> None:
    """Attach logical argument groups shared by `serve` and `inspect`."""
    g_model = parser.add_argument_group("Model & Plugin")
    g_model.add_argument(
        "--model-dir",
        required=True,
        help="Path to local model checkpoint directory containing config.json",
    )
    if include_server_group:
        g_model.add_argument(
            "--model-name",
            default="",
            help="Public model ID served on /v1/models (defaults to directory name)",
        )
    g_model.add_argument(
        "--model-type",
        default="",
        help="Override model plugin name (default: auto-detected from config.json)",
    )
    if include_server_group:
        g_model.add_argument(
            "--plugin-so",
            default="",
            help="Optional explicit path to libedgeng_model_<type>.so",
        )
    g_model.add_argument(
        "--model-opt",
        action="append",
        default=[],
        metavar="KEY=VAL",
        help="Generic model-specific option override (repeatable, e.g. --model-opt key=value)",
    )

    if include_server_group:
        g_srv = parser.add_argument_group("Server")
        g_srv.add_argument(
            "--host", default="127.0.0.1", help="HTTP bind address (default: 127.0.0.1)"
        )
        g_srv.add_argument(
            "--port", type=int, default=8000, help="HTTP listen port (default: 8000)"
        )

    g_mem = parser.add_argument_group("Device & Memory Budget")
    g_mem.add_argument(
        "--devices",
        default="",
        help="Comma-separated CUDA device IDs (defaults to plan.json devices or '0,1')",
    )
    g_mem.add_argument(
        "--parallel-plan",
        default="",
        metavar="PATH.json",
        help="Optional declarative component-level ParallelPlan JSON file",
    )
    g_mem.add_argument(
        "--parallel",
        action="append",
        default=[],
        metavar="COMP=SPEC",
        help=(
            "Override one component parallel spec (repeatable, e.g. "
            "--parallel vision=single:0 --parallel moe_routed=ep:152,104)"
        ),
    )
    g_mem.add_argument(
        "--max-vram",
        default="",
        metavar="SIZE[,SIZE...]",
        help=(
            "Explicit max GPU VRAM budget per GPU to pre-allocate KV Cache Pool "
            "(e.g. '18G', '17.5GiB', or per-GPU '18G,18G'). Overrides --gpu-memory-utilization."
        ),
    )
    g_mem.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.90,
        help="Fraction of GPU VRAM targeted when --max-vram is unset (0.10-0.98, default: 0.90)",
    )
    g_mem.add_argument(
        "--host-kv-cache-size",
        default="auto",
        metavar="SIZE|auto|0",
        help=(
            "Pinned Host RAM Tier-2 KV Cache Pool budget (e.g. '8G', '16GiB', '0' to disable, "
            "or 'auto' to size safely from MemAvailable; default: auto)"
        ),
    )
    g_mem.add_argument(
        "--max-seq-len",
        default="auto",
        metavar="TOKENS|auto",
        help=(
            "Maximum sequence length per slot ('auto' derives the max context that fits the "
            "GPU KV Pool budget; or explicit count e.g. '65536', '128k'; default: auto)"
        ),
    )

    g_rt = parser.add_argument_group("Runtime & Scheduling")
    g_rt.add_argument(
        "--max-batch-size",
        type=int,
        default=4,
        help="Maximum concurrent continuous-batching slots (default: 4)",
    )
    g_rt.add_argument(
        "--mtp-k",
        type=int,
        default=None,
        help="Default speculative draft horizon K (default: model plugin preference)",
    )
    g_rt.add_argument(
        "--no-mtp", action="store_true", help="Disable speculative MTP decoding"
    )
    g_rt.add_argument(
        "--no-vision", action="store_true", help="Disable multimodal vision encoder"
    )
    g_rt.add_argument(
        "--no-prefix-cache",
        action="store_true",
        help="Disable two-tier GPU + Host prefix cache",
    )
    g_rt.add_argument(
        "--no-cuda-graph",
        action="store_true",
        help="Disable whole-step CUDA Graph capture",
    )
    if include_server_group:
        g_rt.add_argument(
            "--no-warmup",
            action="store_true",
            help="Skip startup prefill, CUDA Graph, and vision warmup",
        )

    if codec_cls is not None and model_type_hint:
        g_plug = parser.add_argument_group(f"Model Options ({model_type_hint})")
        codec_cls.register_cli_args(g_plug)


def build_serve_parser(
    model_type_hint: str | None = None,
    codec_cls: type[BaseModelCodec] | None = None,
) -> argparse.ArgumentParser:
    epilog = (
        "Tip: pass --model-dir <PATH> --help or --model-type <TYPE> --help to "
        "display model-specific plugin options."
        if codec_cls is None
        else ""
    )
    p = argparse.ArgumentParser(
        prog="edgeng serve",
        description="Launch the EdgeNG OpenAI/Anthropic-compatible inference server.",
        epilog=epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    _add_shared_engine_groups(
        p,
        include_server_group=True,
        model_type_hint=model_type_hint,
        codec_cls=codec_cls,
    )
    return p


def build_inspect_parser(
    model_type_hint: str | None = None,
    codec_cls: type[BaseModelCodec] | None = None,
) -> argparse.ArgumentParser:
    epilog = (
        "Tip: pass --model-dir <PATH> --help or --model-type <TYPE> --help to "
        "display model-specific plugin options."
        if codec_cls is None
        else ""
    )
    p = argparse.ArgumentParser(
        prog="edgeng inspect",
        description="Inspect GPUs, Host RAM, and estimated KV Cache Pool / auto max_seq_len without loading weights.",
        epilog=epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    _add_shared_engine_groups(
        p,
        include_server_group=False,
        model_type_hint=model_type_hint,
        codec_cls=codec_cls,
    )
    g_out = p.add_argument_group("Output")
    g_out.add_argument(
        "--json",
        action="store_true",
        help="Print machine-readable JSON memory plan report",
    )
    return p


def _collect_model_options(
    args: argparse.Namespace, codec_cls: type[BaseModelCodec] | None
) -> dict[str, str]:
    opts: dict[str, str] = {}
    if codec_cls is not None:
        opts.update(codec_cls.extract_model_options(args))
    opts.update(parse_kv_options(getattr(args, "model_opt", [])))
    return opts


def _probe_gpus(device_ids: list[int]) -> list[dict[str, Any]]:
    """Query GPU names and total/free VRAM via `nvidia-smi`."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return []
    by_idx: dict[int, dict[str, Any]] = {}
    for line in out.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 4:
            continue
        idx = int(parts[0])
        by_idx[idx] = {
            "index": idx,
            "name": parts[1],
            "total_bytes": int(parts[2]) * _MIB,
            "free_bytes": int(parts[3]) * _MIB,
        }
    return [by_idx[d] for d in device_ids if d in by_idx]


def _probe_host_mem() -> tuple[int, int]:
    """Read (MemTotal, MemAvailable) in bytes from `/proc/meminfo`."""
    total = 0
    avail = 0
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                total = int(line.split()[1]) * 1024
            elif line.startswith("MemAvailable:"):
                avail = int(line.split()[1]) * 1024
    except Exception:
        pass
    return total, avail


def parse_serve_args(
    argv: list[str],
) -> tuple[argparse.Namespace, str, type[BaseModelCodec] | None, dict[str, str]]:
    """Parse `edgeng serve` arguments with dynamic model plugin flags."""
    mt_hint, codec_cls = _resolve_model_plugin_hint(argv)
    parser = build_serve_parser(mt_hint, codec_cls)
    args = parser.parse_args(argv)
    model_dir = str(Path(args.model_dir).resolve())
    model_type = args.model_type or detect_model_type(model_dir)
    if codec_cls is None:
        codec_cls = get_codec_class(model_type)
    model_options = _collect_model_options(args, codec_cls)
    if args.mtp_k is None:
        args.mtp_k = (
            codec_cls.default_mtp_k(model_options)
            if codec_cls is not None
            else 3
        )
    return args, model_type, codec_cls, model_options


def load_parallel_plan_inputs(
    plan_path: str,
    devices_arg: str,
) -> tuple[str, dict[str, Any], list[int]]:
    """Load optional ParallelPlan JSON file and resolve effective CUDA device IDs."""
    raw_json = ""
    parsed: dict[str, Any] = {}
    if plan_path:
        p = Path(plan_path)
        if not p.is_file():
            raise SystemExit(f"error: --parallel-plan file not found: {plan_path}")
        raw_json = p.read_text(encoding="utf-8")
        try:
            obj = json.loads(raw_json)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"error: invalid JSON in --parallel-plan {plan_path}: {exc}")
        if not isinstance(obj, dict):
            raise SystemExit(f"error: --parallel-plan root must be a JSON object: {plan_path}")
        parsed = obj

    if devices_arg.strip():
        device_ids = [int(x.strip()) for x in devices_arg.split(",") if x.strip()]
    elif isinstance(parsed.get("devices"), list) and parsed["devices"]:
        device_ids = [int(x) for x in parsed["devices"]]
    else:
        device_ids = [0, 1]
    return raw_json, parsed, device_ids


def _run_serve(argv: list[str]) -> int:
    import uvicorn

    from edgeng_serve.app import create_app
    from edgeng_serve.async_engine import NativeAsyncEngine

    args, model_type, _, model_options = parse_serve_args(argv)
    model_dir = str(Path(args.model_dir).resolve())
    model_name = args.model_name or Path(model_dir).name
    parallel_json, _, device_ids = load_parallel_plan_inputs(
        args.parallel_plan, args.devices
    )
    max_vram_bytes, max_vram_per_gpu = parse_max_vram(args.max_vram)
    host_kv_cache_bytes = parse_byte_size(args.host_kv_cache_size, allow_auto=True)
    max_seq_len = parse_max_seq_len(args.max_seq_len)

    if max_vram_per_gpu and len(max_vram_per_gpu) != len(device_ids):
        raise SystemExit(
            f"error: --max-vram provided {len(max_vram_per_gpu)} values for "
            f"{len(device_ids)} devices ({device_ids})"
        )

    print(
        f"[EdgeNG] Loading codec plugin for model_type={model_type!r}...",
        flush=True,
    )
    codec = load_codec(model_type, model_dir)

    print(
        f"[EdgeNG] Starting C++ GPU engine on devices={device_ids} "
        f"(max_seq_len={'auto' if max_seq_len == 0 else max_seq_len}, "
        f"batch={args.max_batch_size}, mtp_k={0 if args.no_mtp else args.mtp_k}, "
        f"vision={not args.no_vision})...",
        flush=True,
    )
    engine = NativeAsyncEngine(
        model_type=model_type,
        model_dir=model_dir,
        device_ids=device_ids,
        max_seq_len=max_seq_len,
        max_batch_size=args.max_batch_size,
        max_mtp_k=args.mtp_k,
        max_vram_bytes=max_vram_bytes,
        max_vram_bytes_per_gpu=max_vram_per_gpu,
        gpu_memory_utilization=args.gpu_memory_utilization,
        host_kv_cache_bytes=host_kv_cache_bytes,
        use_cuda_graph=not args.no_cuda_graph,
        enable_mtp=not args.no_mtp,
        enable_vision=not args.no_vision,
        enable_prefix_cache=not args.no_prefix_cache,
        enable_warmup=not args.no_warmup,
        parallel_plan_json=parallel_json,
        parallel_overrides=list(args.parallel or []),
        model_options=model_options,
        plugin_so_path=args.plugin_so,
    )
    engine.start_sync()
    m = engine.get_metrics()
    pp_summary = m.get("parallel_plan_summary") or ""
    print(
        f"[EdgeNG] Engine ready! GPU0={m['weight_bytes_gpu0']/_GIB:.2f} GiB "
        f"GPU1={m['weight_bytes_gpu1']/_GIB:.2f} GiB | "
        f"effective_max_seq_len={m['effective_max_seq_len']} | batch={m['max_batch_size']} | "
        f"Unified_GPU_KV={m['kv_pool_gpu_bytes']/_GIB:.2f} GiB/GPU "
        f"({m['kv_pool_gpu_pages']:,} shared pages / {m['kv_pool_gpu_tokens']:,} tok) | "
        f"Host_KV={m['kv_pool_host_bytes']/_GIB:.2f} GiB ({m['kv_pool_host_entries']} snaps, "
        f"{m['kv_pool_host_pages']} pages) | "
        f"MTP={m['mtp_enabled']} Vision={m['vision_enabled']}"
        + (f" | Plan: {pp_summary}" if pp_summary else ""),
        flush=True,
    )

    app = create_app(engine, codec, model_name=model_name)

    class _EdgeNGUvicornServer(uvicorn.Server):
        def handle_exit(self, sig: int, frame: Any) -> None:
            super().handle_exit(sig, frame)
            # Abort in-flight GPU requests immediately on first SIGINT/SIGTERM
            # so active HTTP/SSE handlers exit promptly and lifespan shuts down.
            engine.cancel_all()

    config = uvicorn.Config(
        app,
        host=args.host,
        port=args.port,
        log_level="info",
        timeout_graceful_shutdown=3,
    )
    server = _EdgeNGUvicornServer(config)
    try:
        server.run()
    finally:
        engine.stop()
    return 0


def _run_inspect(argv: list[str]) -> int:
    mt_hint, codec_cls = _resolve_model_plugin_hint(argv)
    parser = build_inspect_parser(mt_hint, codec_cls)
    args = parser.parse_args(argv)

    model_dir = str(Path(args.model_dir).resolve())
    model_type = args.model_type or detect_model_type(model_dir)
    if codec_cls is None:
        codec_cls = get_codec_class(model_type)
    model_options = _collect_model_options(args, codec_cls)

    _, parallel_plan_dict, device_ids = load_parallel_plan_inputs(
        args.parallel_plan, args.devices
    )
    max_vram_bytes, max_vram_per_gpu = parse_max_vram(args.max_vram)
    host_kv_cache_bytes = parse_byte_size(args.host_kv_cache_size, allow_auto=True)
    max_seq_len = parse_max_seq_len(args.max_seq_len)

    if max_vram_per_gpu and len(max_vram_per_gpu) != len(device_ids):
        raise SystemExit(
            f"error: --max-vram provided {len(max_vram_per_gpu)} values for "
            f"{len(device_ids)} devices ({device_ids})"
        )

    gpus = _probe_gpus(device_ids)
    host_total, host_avail = _probe_host_mem()
    gpu_totals = [g["total_bytes"] for g in gpus] if gpus else []

    plan: dict[str, Any] | None = None
    if codec_cls is not None and gpu_totals:
        plan = codec_cls.estimate_memory_plan(
            model_dir,
            gpu_total_bytes=gpu_totals,
            max_vram_bytes=max_vram_bytes,
            max_vram_bytes_per_gpu=max_vram_per_gpu,
            gpu_memory_utilization=args.gpu_memory_utilization,
            host_avail_bytes=host_avail,
            host_kv_cache_bytes=host_kv_cache_bytes,
            max_seq_len=max_seq_len,
            max_batch_size=args.max_batch_size,
            enable_mtp=not args.no_mtp,
            enable_vision=not args.no_vision,
            enable_prefix_cache=not args.no_prefix_cache,
            use_cuda_graph=not args.no_cuda_graph,
            model_options=model_options,
            parallel_plan=parallel_plan_dict or None,
            parallel_overrides=list(args.parallel or []),
        )

    report = {
        "model_dir": model_dir,
        "model_type": model_type,
        "model_options": model_options,
        "gpus": gpus,
        "host_mem_total_bytes": host_total,
        "host_mem_avail_bytes": host_avail,
        "plan": plan,
    }
    if args.json:
        print(json.dumps(report, indent=2))
        return 0 if (plan is None or plan.get("ok", True)) else 2

    print(f"EdgeNG Hardware & Memory Plan Inspection")
    print(f"  Model Dir     : {model_dir}")
    print(f"  Model Plugin  : {model_type}")
    if model_options:
        print(f"  Model Options : {model_options}")
    if gpus:
        for g in gpus:
            print(
                f"  GPU {g['index']}         : {g['name']} "
                f"({g['total_bytes']/_GIB:.2f} GiB total, {g['free_bytes']/_GIB:.2f} GiB free)"
            )
    else:
        print(f"  GPUs          : (nvidia-smi unavailable for devices={device_ids})")
    print(
        f"  Host RAM      : {host_total/_GIB:.2f} GiB total, {host_avail/_GIB:.2f} GiB available"
    )

    if plan is None:
        print("  Plan Estimate : unavailable (plugin does not expose static estimator or no GPUs detected)")
        return 0
    if not plan.get("ok", False):
        print(f"  Plan Status   : INFEASIBLE — {plan.get('error', 'unknown error')}")
        return 2

    mode_str = "auto" if plan["max_seq_len_auto"] else "explicit"
    if plan.get("parallel_plan_summary"):
        print(f"  Parallel Plan : {plan['parallel_plan_summary']}")
    print("")
    print("  Estimated Memory Allocation:")
    print(
        f"    VRAM Target/GPU     : {plan['gpu_target_bytes_min']/_GIB:.2f} / "
        f"{plan['gpu_total_bytes_min']/_GIB:.2f} GiB"
    )
    per_gpu_fixed = plan.get("per_gpu_fixed_est_bytes")
    if per_gpu_fixed and len(set(per_gpu_fixed)) > 1:
        fixed_str = ", ".join(
            f"GPU{i}={b/_GIB:.2f} GiB" for i, b in enumerate(per_gpu_fixed)
        )
        print(
            f"    Fixed (W+ViT+Scr)   : {fixed_str} "
            f"(+{plan['runtime_headroom_bytes']/_MIB:.0f} MiB graph/runtime headroom)"
        )
    else:
        print(
            f"    Fixed (W+ViT+Scr)   : ~{plan['gpu_fixed_est_max']/_GIB:.2f} GiB "
            f"(+{plan['runtime_headroom_bytes']/_MIB:.0f} MiB graph/runtime headroom)"
        )
    print(
        f"    Effective Context   : {plan['effective_max_seq_len']:,} tokens ({mode_str}) "
        f"| max_batch_size={plan['max_batch_size']}"
    )
    print(
        f"    Unified GPU KV Pool : {plan['gpu_kv_pool_bytes_per_rank']/_GIB:.2f} GiB/GPU "
        f"({plan['gpu_total_kv_pages']:,} shared pages / "
        f"{plan['gpu_total_kv_tokens']:,} tok, {plan['gpu_prefix_snapshots']} GDN snapshots)"
    )
    print(
        f"    Host KV Pool (Tier2): {plan['host_kv_pool_bytes_total']/_GIB:.2f} GiB pinned "
        f"({plan['host_prefix_snapshots']} snapshots, {plan['host_prefix_kv_pages']:,} pages / "
        f"{plan['host_prefix_kv_tokens']:,} tok)"
    )
    return 0


def _run_bench(argv: list[str]) -> int:
    here = Path(__file__).resolve()
    bench_script = here.parents[2] / "benchmarks" / "bench_e2e_low_concurrency.py"
    if not bench_script.is_file():
        raise SystemExit(f"error: benchmark script not found at {bench_script}")
    proc = subprocess.run([sys.executable, str(bench_script), *argv])
    return int(proc.returncode)


def _print_root_help() -> None:
    print(
        "usage: edgeng <command> [options]\n\n"
        "EdgeNG consumer-GPU LLM inference engine.\n\n"
        "Commands:\n"
        "  serve     Launch the HTTP/SSE inference server (OpenAI & Anthropic APIs)\n"
        "  inspect   Inspect GPUs, Host RAM, and estimated KV Cache Pool / auto max_seq_len\n"
        "  bench     Run the low-concurrency end-to-end throughput & prefix cache benchmark\n\n"
        "Examples:\n"
        "  edgeng inspect --model-dir /path/to/model --max-vram 18G --host-kv-cache-size 8G\n"
        "  edgeng serve --model-dir /path/to/model --max-vram 18G --host-kv-cache-size 8G\n"
        "  edgeng serve --model-dir /path/to/model --help   # includes model-specific flags\n"
        "  edgeng bench --base-url http://127.0.0.1:8000 --concurrency 1,2,4\n"
    )


def main(argv: list[str] | None = None) -> None:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if not raw_argv or raw_argv[0] in ("-h", "--help"):
        _print_root_help()
        return

    cmd = raw_argv[0]
    if cmd in _SUBCOMMANDS:
        sub_argv = raw_argv[1:]
    elif cmd.startswith("-"):
        # Backward compatibility: `python -m edgeng_serve.cli --model-dir ...`
        cmd = "serve"
        sub_argv = raw_argv
    else:
        print(
            f"error: unknown command {cmd!r} (expected one of: {', '.join(_SUBCOMMANDS)})",
            file=sys.stderr,
        )
        raise SystemExit(2)

    if cmd == "serve":
        rc = _run_serve(sub_argv)
    elif cmd == "inspect":
        rc = _run_inspect(sub_argv)
    else:
        rc = _run_bench(sub_argv)
    if rc != 0:
        raise SystemExit(rc)


if __name__ == "__main__":
    main()
