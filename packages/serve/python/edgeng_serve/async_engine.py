"""AsyncIO eventfd bridge wrapping the C++ `_edgeng_ext.Engine`."""

from __future__ import annotations

import asyncio
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator, Protocol, runtime_checkable

from edgeng_serve.ir import EncodedPrompt


@dataclass
class EngineEvent:
    """Lightweight event yielded by AsyncEngineBridge (C++ or mock)."""

    req_id: int
    token_ids: list[int]
    finish_reason: str  # "none" | "stop" | "length" | "aborted" | "error"
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    error_message: str = ""


@dataclass
class EngineSamplingConfig:
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    max_tokens: int = 2048
    thinking_budget: int = 0
    mtp_k: int = -1
    seed: int = 0
    stop_token_ids: list[int] | None = None


@runtime_checkable
class AsyncEngineProtocol(Protocol):
    """Protocol implemented by both NativeAsyncEngine and test mocks."""

    def stream_generate(
        self, encoded: EncodedPrompt, sampling: EngineSamplingConfig
    ) -> AsyncIterator[EngineEvent]: ...

    def get_metrics(self) -> dict[str, Any]: ...

    def is_ready(self) -> bool: ...


def _find_build_dir() -> Path | None:
    env_dir = os.environ.get("EDGENG_BUILD_DIR")
    if env_dir:
        p = Path(env_dir)
        if p.is_dir():
            return p
    here = Path(__file__).resolve()
    if len(here.parents) >= 5:
        repo_root = here.parents[4]
        for candidate in (
            repo_root / "build" / "p0-sm86",
            repo_root / "build" / "debug-sm86",
            repo_root / "build",
        ):
            if (candidate / "packages" / "serve").is_dir():
                return candidate
    return None


def _import_ext() -> Any:
    try:
        import _edgeng_ext  # type: ignore[import-not-found]

        return _edgeng_ext
    except ImportError:
        bdir = _find_build_dir()
        if bdir is not None:
            serve_dir = str(bdir / "packages" / "serve")
            if serve_dir not in sys.path:
                sys.path.insert(0, serve_dir)
            import _edgeng_ext  # type: ignore[import-not-found]

            return _edgeng_ext
        raise


def find_model_plugin_so(model_type: str) -> str:
    """Locate `libedgeng_model_<model_type>.so` in the build directory."""
    env_so = os.environ.get("EDGENG_MODEL_PLUGIN_SO")
    if env_so and Path(env_so).is_file():
        return env_so
    bdir = _find_build_dir()
    if bdir is not None:
        so = bdir / "packages" / "models" / model_type / f"libedgeng_model_{model_type}.so"
        if so.is_file():
            return str(so)
    return ""


def _finish_reason_str(ext: Any, fr: Any) -> str:
    if fr == ext.FinishReason.None_:
        return "none"
    if fr == ext.FinishReason.StopToken:
        return "stop"
    if fr == ext.FinishReason.Length:
        return "length"
    if fr == ext.FinishReason.Aborted:
        return "aborted"
    if fr == ext.FinishReason.Error:
        return "error"
    return "none"


class NativeAsyncEngine:
    """Production AsyncIO bridge backed by `_edgeng_ext.Engine` + Linux `eventfd`."""

    def __init__(
        self,
        *,
        model_type: str,
        model_dir: str,
        device_ids: list[int] | None = None,
        max_seq_len: int = 0,
        max_batch_size: int = 4,
        max_mtp_k: int = 3,
        max_vram_bytes: int = 0,
        max_vram_bytes_per_gpu: list[int] | None = None,
        gpu_memory_utilization: float = 0.90,
        host_kv_cache_bytes: int = -1,
        use_cuda_graph: bool = True,
        enable_mtp: bool = True,
        enable_vision: bool = True,
        enable_prefix_cache: bool = True,
        enable_warmup: bool = True,
        parallel_plan_json: str = "",
        parallel_overrides: list[str] | None = None,
        model_options: dict[str, str] | None = None,
        plugin_so_path: str = "",
    ) -> None:
        self._ext = _import_ext()
        self._engine = self._ext.Engine()
        self._cfg = self._ext.ServingEngineConfig()
        self._cfg.model_type = model_type
        self._cfg.model_dir = model_dir
        self._cfg.device_ids = list(device_ids) if device_ids is not None else [0, 1]
        self._cfg.max_seq_len = int(max_seq_len)
        self._cfg.max_batch_size = int(max_batch_size)
        self._cfg.max_mtp_k = int(max_mtp_k)
        self._cfg.max_vram_bytes = int(max_vram_bytes)
        self._cfg.max_vram_bytes_per_gpu = (
            [int(x) for x in max_vram_bytes_per_gpu] if max_vram_bytes_per_gpu else []
        )
        self._cfg.gpu_memory_utilization = float(gpu_memory_utilization)
        self._cfg.host_kv_cache_bytes = int(host_kv_cache_bytes)
        self._cfg.use_cuda_graph = bool(use_cuda_graph)
        self._cfg.enable_mtp = bool(enable_mtp)
        self._cfg.enable_vision = bool(enable_vision)
        self._cfg.enable_prefix_cache = bool(enable_prefix_cache)
        self._cfg.enable_warmup = bool(enable_warmup)
        if parallel_plan_json:
            self._cfg.load_parallel_plan_json(parallel_plan_json)
        for ov in parallel_overrides or []:
            self._cfg.apply_parallel_override(str(ov))
        self._cfg.model_options = {
            str(k): str(v) for k, v in (model_options or {}).items()
        }
        self._plugin_so_path = plugin_so_path or find_model_plugin_so(model_type)

        self._loop: asyncio.AbstractEventLoop | None = None
        self._queues: dict[int, asyncio.Queue[EngineEvent]] = {}
        self._started = False
        self._shutting_down = False

    def start_sync(self) -> None:
        """Start the C++ GPU engine synchronously (before binding event loop)."""
        if self._started:
            return
        self._engine.start(self._cfg, self._plugin_so_path)
        self._started = True

    def attach_loop(self, loop: asyncio.AbstractEventLoop | None = None) -> None:
        """Register the C++ eventfd on the running AsyncIO event loop."""
        if not self._started:
            self.start_sync()
        target_loop = loop or asyncio.get_running_loop()
        if self._loop is target_loop:
            return
        if self._loop is not None:
            self._loop.remove_reader(self._engine.event_fd())
        self._loop = target_loop
        self._loop.add_reader(self._engine.event_fd(), self._on_eventfd_ready)

    def _abort_pending_queues(self) -> None:
        for rid, q in list(self._queues.items()):
            q.put_nowait(
                EngineEvent(req_id=rid, token_ids=[], finish_reason="aborted")
            )

    def cancel_all(self) -> None:
        """Abort all in-flight C++ GPU requests and wake awaiting HTTP handlers.

        Safe to invoke from a POSIX SIGINT/SIGTERM signal handler: C++
        `cancel_all()` is lock-free and Python queue wakeups are scheduled via
        `loop.call_soon_threadsafe`.
        """
        self._shutting_down = True
        if self._started:
            self._engine.cancel_all()
        loop = self._loop
        if loop is not None and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(self._abort_pending_queues)
            except RuntimeError:
                pass

    def stop(self) -> None:
        self.cancel_all()
        if self._loop is not None and self._started:
            try:
                self._loop.remove_reader(self._engine.event_fd())
            except Exception:
                pass
            self._loop = None
        if self._started:
            self._engine.stop()
            self._started = False

    def is_ready(self) -> bool:
        return self._started

    def _on_eventfd_ready(self) -> None:
        events = self._engine.drain_events()
        for raw in events:
            q = self._queues.get(raw.req_id)
            if q is None:
                continue
            ev = EngineEvent(
                req_id=int(raw.req_id),
                token_ids=list(raw.token_ids),
                finish_reason=_finish_reason_str(self._ext, raw.finish_reason),
                prompt_tokens=int(raw.prompt_tokens),
                cached_tokens=int(raw.cached_tokens),
                completion_tokens=int(raw.completion_tokens),
                error_message=str(raw.error_message),
            )
            q.put_nowait(ev)

    async def stream_generate(
        self, encoded: EncodedPrompt, sampling: EngineSamplingConfig
    ) -> AsyncIterator[EngineEvent]:
        if self._shutting_down:
            yield EngineEvent(req_id=0, token_ids=[], finish_reason="aborted")
            return
        self.attach_loop(asyncio.get_running_loop())

        sp = self._ext.SamplingParams()
        sp.temperature = float(sampling.temperature)
        sp.top_p = float(sampling.top_p)
        sp.top_k = int(sampling.top_k)
        sp.max_tokens = int(sampling.max_tokens)
        sp.thinking_budget = int(sampling.thinking_budget)
        sp.mtp_k = int(sampling.mtp_k)
        sp.seed = int(sampling.seed)
        stops = list(encoded.stop_token_ids)
        if sampling.stop_token_ids:
            for sid in sampling.stop_token_ids:
                if sid not in stops:
                    stops.append(sid)
        sp.stop_token_ids = stops

        cpp_images = []
        for img in encoded.images:
            oi = self._ext.OwnedImageInput()
            oi.image_hash = int(img.image_hash)
            oi.grid_thw = [int(img.grid_thw[0]), int(img.grid_thw[1]), int(img.grid_thw[2])]
            oi.token_offset = int(img.token_offset)
            oi.num_tokens = int(img.num_tokens)
            oi.set_pixels_bf16(img.pixels_bf16)
            cpp_images.append(oi)

        q: asyncio.Queue[EngineEvent] = asyncio.Queue()
        req_id = int(self._engine.submit(list(encoded.token_ids), cpp_images, sp))
        self._queues[req_id] = q
        # Drain immediately in case an event arrived between submit and registration.
        self._on_eventfd_ready()

        finished = False
        try:
            while not finished:
                ev = await q.get()
                if ev.finish_reason != "none":
                    finished = True
                yield ev
        finally:
            self._queues.pop(req_id, None)
            if not finished:
                self._engine.cancel(req_id)

    def get_metrics(self) -> dict[str, Any]:
        if not self._started:
            return {"ready": False}
        m = self._engine.metrics()
        prop = int(m.total_draft_proposed)
        acc = int(m.total_draft_accepted)
        ptoks = int(m.total_prompt_tokens)
        ctoks = int(m.total_cached_tokens)
        return {
            "ready": True,
            "requests_completed": int(m.requests_completed),
            "total_prompt_tokens": ptoks,
            "total_cached_tokens": ctoks,
            "prefix_cache_hits": int(m.prefix_cache_hits),
            "prefix_cache_token_rate": round((ctoks / ptoks) if ptoks > 0 else 0.0, 4),
            "total_generated_tokens": int(m.total_generated_tokens),
            "total_draft_proposed": prop,
            "total_draft_accepted": acc,
            "mtp_accept_rate": (acc / prop) if prop > 0 else 0.0,
            "last_decode_tps": round(float(m.last_decode_tps), 2),
            "avg_decode_tps": round(float(m.avg_decode_tps), 2),
            "weight_bytes_gpu0": int(m.weight_bytes_gpu0),
            "weight_bytes_gpu1": int(m.weight_bytes_gpu1),
            "effective_max_seq_len": int(m.effective_max_seq_len),
            "max_batch_size": int(m.max_batch_size),
            "kv_pool_gpu_bytes": int(m.kv_pool_gpu_bytes),
            "kv_pool_gpu_pages": int(m.kv_pool_gpu_pages),
            "kv_pool_gpu_tokens": int(m.kv_pool_gpu_tokens),
            "kv_pool_host_bytes": int(m.kv_pool_host_bytes),
            "kv_pool_host_entries": int(m.kv_pool_host_entries),
            "kv_pool_host_pages": int(m.kv_pool_host_pages),
            "mtp_enabled": bool(m.mtp_enabled),
            "vision_enabled": bool(m.vision_enabled),
            "prefix_cache_enabled": bool(m.prefix_cache_enabled),
            "parallel_plan_summary": str(m.parallel_plan_summary),
        }
