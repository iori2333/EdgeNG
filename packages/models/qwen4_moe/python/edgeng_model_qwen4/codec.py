"""Qwen4ModelCodec implementing edgeng_serve.codec_base.BaseModelCodec."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from edgeng_model_qwen4.chat_encoder import Qwen4ChatEncoder
from edgeng_model_qwen4.image_processor import Qwen4ImageProcessor
from edgeng_model_qwen4.stream_parser import Qwen4StreamParser
from edgeng_model_qwen4.tokenizer import Qwen4Tokenizer
from edgeng_serve.codec_base import BaseModelCodec, BaseStreamParser
from edgeng_serve.ir import CanonicalRequest, CanonicalTool, EncodedPrompt

_KV_PAGE_SIZE = 16
_MAX_EXCHANGE_TOKENS = 8
_RAW_INDEXER_RING = 1024
_GIB = 1024**3
_MIB = 1024**2


class Qwen4ModelCodec(BaseModelCodec):
    """Complete Qwen4-MoE codec plugin (tiktoken + 27L ViT preprocessing + XML tools)."""

    def __init__(self, model_dir: str) -> None:
        self._model_dir = model_dir
        self._tokenizer = Qwen4Tokenizer(model_dir)
        self._image_processor = Qwen4ImageProcessor(model_dir)
        self._encoder = Qwen4ChatEncoder(self._tokenizer, self._image_processor)

    @property
    def model_type(self) -> str:
        return "qwen4_moe"

    @property
    def tokenizer(self) -> Qwen4Tokenizer:
        return self._tokenizer

    @property
    def image_processor(self) -> Qwen4ImageProcessor:
        return self._image_processor

    def encode_request(self, req: CanonicalRequest) -> EncodedPrompt:
        return self._encoder.encode(req)

    def create_stream_parser(
        self,
        tools: list[CanonicalTool],
        *,
        initial_in_thinking: bool = False,
    ) -> BaseStreamParser:
        return Qwen4StreamParser(
            self._tokenizer,
            tools,
            initial_in_thinking=initial_in_thinking,
        )

    @classmethod
    def register_cli_args(cls, group: argparse._ArgumentGroup) -> None:
        """Declare Qwen4-MoE specific engine options."""
        group.add_argument(
            "--qwen4-no-prefault",
            action="store_true",
            help="Skip prefaulting the 20.5 GiB Host PLE table into RAM at startup",
        )
        group.add_argument(
            "--qwen4-fp32-gdn-verify",
            action="store_true",
            help="Force FP32 GDN recurrence during MTP verification steps",
        )
        group.add_argument(
            "--qwen4-force-host-shm",
            action="store_true",
            help="Force Host SHM fallback instead of PCIe P2P communicator",
        )
        group.add_argument(
            "--qwen4-mtp-pos-offset",
            type=int,
            default=0,
            help="RoPE position offset applied to the MTP speculative layer (default: 0)",
        )
        group.add_argument(
            "--qwen4-gpu-snapshots",
            type=int,
            default=0,
            help="Override GPU prefix recurrent snapshot count (0 = auto-size from VRAM budget)",
        )
        group.add_argument(
            "--qwen4-prefix-kv-ratio",
            type=float,
            default=0.35,
            help="GPU KV budget share reserved for prefix cache when --max-seq-len auto (0.0-0.75, default: 0.35)",
        )

    @classmethod
    def extract_model_options(cls, args: argparse.Namespace) -> dict[str, str]:
        """Convert parsed Qwen4 CLI flags into C++ `ServingEngineConfig.model_options`."""
        opts: dict[str, str] = {}
        if getattr(args, "qwen4_no_prefault", False):
            opts["prefault_host_tables"] = "false"
        if getattr(args, "qwen4_fp32_gdn_verify", False):
            opts["force_fp32_gdn_verify"] = "true"
        if getattr(args, "qwen4_force_host_shm", False):
            opts["force_host_shm"] = "true"
        mtp_pos_offset = int(getattr(args, "qwen4_mtp_pos_offset", 0) or 0)
        if mtp_pos_offset != 0:
            opts["mtp_pos_offset"] = str(mtp_pos_offset)
        gpu_snapshots = int(getattr(args, "qwen4_gpu_snapshots", 0) or 0)
        if gpu_snapshots > 0:
            opts["gpu_snapshots"] = str(gpu_snapshots)
        prefix_ratio = getattr(args, "qwen4_prefix_kv_ratio", 0.35)
        if prefix_ratio is not None and abs(float(prefix_ratio) - 0.35) > 1e-6:
            opts["prefix_kv_ratio"] = f"{float(prefix_ratio):.4f}"
        return opts

    @classmethod
    def estimate_memory_plan(
        cls,
        model_dir: str,
        *,
        gpu_total_bytes: list[int],
        max_vram_bytes: int,
        max_vram_bytes_per_gpu: list[int],
        gpu_memory_utilization: float,
        host_avail_bytes: int,
        host_kv_cache_bytes: int,
        max_seq_len: int,
        max_batch_size: int,
        enable_mtp: bool,
        enable_vision: bool,
        enable_prefix_cache: bool,
        use_cuda_graph: bool,
        model_options: dict[str, str],
    ) -> dict[str, Any] | None:
        """Analytical Qwen4-MoE memory plan matching C++ `Qwen4DualGpuEngine::init()`."""
        cfg_path = Path(model_dir) / "config.json"
        if not cfg_path.is_file() or not gpu_total_bytes:
            return None
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        tc = raw.get("text_config", raw)

        world = len(gpu_total_bytes)
        num_slots = max(1, min(4, int(max_batch_size)))
        hidden_size = int(tc.get("hidden_size", 2048))
        hc_dim = hidden_size * int(tc.get("hc_num_streams", 4))
        ple_conv_len = int(tc.get("ple_conv_kernel_size", 4)) * int(
            tc.get("ple_conv_dilation", 3)
        ) - int(tc.get("ple_conv_dilation", 3))
        max_pos = int(tc.get("max_position_embeddings", 262144))

        layer_types = tc.get("layer_types") or []
        num_gdn = sum(1 for lt in layer_types if lt == "linear_attention")
        num_attn = sum(1 for lt in layer_types if lt != "linear_attention")
        if num_gdn == 0 and num_attn == 0:
            num_gdn, num_attn = 30, 10
        has_mtp = bool(enable_mtp and int(tc.get("mtp_num_hidden_layers", 1)) > 0)
        total_kv_layers = num_attn + (1 if has_mtp else 0)

        hk_l = int(tc.get("linear_num_key_heads", 16)) // world
        hv_l = int(tc.get("linear_num_value_heads", 32)) // world
        kd = int(tc.get("linear_key_head_dim", 128))
        dqkv_l = (2 * hk_l + hv_l) * kd
        hkv_l = int(tc.get("num_key_value_heads", 2)) // world
        head_dim = int(tc.get("head_dim", 256))

        # Fixed per-GPU allocations matching runner.cu Phase 1:
        # Weight arena (10.75 GiB TP2 / 21.5 GiB 1-GPU), fixed scratch (384 MiB),
        # CUDA context + comm buffers (~360 MiB), plus ViT (~0.89 GiB on GPU 0).
        weight_arena = (11008 * _MIB) if world >= 2 else (22016 * _MIB)
        fixed_scratch = 384 * _MIB
        cuda_ctx_comm = 360 * _MIB
        vit_gpu0 = (910 * _MIB) if (enable_vision and "vision_config" in raw) else 0
        runtime_headroom = (512 * _MIB) if use_cuda_graph else (192 * _MIB)

        gpu_kv_budget = 1 << 62
        min_total = min(gpu_total_bytes)
        min_target = 1 << 62
        max_fixed = 0
        for r, total_b in enumerate(gpu_total_bytes):
            if r < len(max_vram_bytes_per_gpu) and max_vram_bytes_per_gpu[r] > 0:
                target_b = min(total_b, max_vram_bytes_per_gpu[r])
            elif max_vram_bytes > 0:
                target_b = min(total_b, max_vram_bytes)
            else:
                util = max(0.10, min(0.98, float(gpu_memory_utilization)))
                target_b = int(total_b * util)
            fixed_r = weight_arena + fixed_scratch + cuda_ctx_comm + (vit_gpu0 if r == 0 else 0)
            min_target = min(min_target, target_b)
            max_fixed = max(max_fixed, fixed_r)
            avail_r = target_b - fixed_r - runtime_headroom
            gpu_kv_budget = min(gpu_kv_budget, avail_r)

        if gpu_kv_budget <= 0:
            return {
                "ok": False,
                "error": (
                    f"Target VRAM ({min_target/_GIB:.2f} GiB) is too small for fixed "
                    f"weights/ViT/scratch (~{max_fixed/_GIB:.2f} GiB + "
                    f"{runtime_headroom/_GIB:.2f} GiB headroom)."
                ),
            }

        gdn_per_slot = (
            num_gdn
            * (
                hv_l * 128 * 128 * 4
                + dqkv_l * 3 * 2
                + _MAX_EXCHANGE_TOKENS * dqkv_l * 2
                + _MAX_EXCHANGE_TOKENS * (2 * hk_l + hv_l) * 128 * 4
                + _MAX_EXCHANGE_TOKENS * 2 * hv_l * 4
                + 4096
            )
            + hc_dim * (ple_conv_len + 2) * 2
        )
        fixed_ring_per_slot = total_kv_layers * (
            _RAW_INDEXER_RING * (128 * 4 + 3 * 4) + 4096
        )
        kv_bytes_per_page_per_slot = total_kv_layers * (
            hkv_l * _KV_PAGE_SIZE * (2 * head_dim + 8) + 4 * (128 + 4)
        )
        shared_bytes_per_page = 4 + _MAX_EXCHANGE_TOKENS * 4 * 4
        active_fixed = num_slots * (gdn_per_slot + fixed_ring_per_slot) + 8 * _MIB
        bytes_per_seq_page_all = num_slots * kv_bytes_per_page_per_slot + shared_bytes_per_page
        prefix_slack = (4 * _MIB) if enable_prefix_cache else 0

        if gpu_kv_budget <= active_fixed + prefix_slack + 16 * bytes_per_seq_page_all:
            return {
                "ok": False,
                "error": (
                    f"Available GPU KV budget ({gpu_kv_budget/_GIB:.2f} GiB/GPU) cannot hold "
                    f"recurrent states for max_batch_size={num_slots} "
                    f"({active_fixed/_GIB:.2f} GiB) + minimum 256-token KV cache."
                ),
            }

        variable_gpu = gpu_kv_budget - active_fixed - prefix_slack
        prefix_ratio = float(model_options.get("prefix_kv_ratio", "0.35"))
        prefix_ratio = max(0.0, min(0.75, prefix_ratio))
        gpu_snaps_override = int(model_options.get("gpu_snapshots", "0") or 0)

        auto_mode = max_seq_len <= 0
        if not auto_mode:
            if max_seq_len > max_pos:
                return {
                    "ok": False,
                    "error": f"Requested max_seq_len={max_seq_len} exceeds model limit {max_pos}.",
                }
            req_pages = (max_seq_len + _KV_PAGE_SIZE - 1) // _KV_PAGE_SIZE
            req_active_kv = req_pages * bytes_per_seq_page_all
            if req_active_kv > variable_gpu:
                max_pages = variable_gpu // bytes_per_seq_page_all
                max_toks = ((max_pages * _KV_PAGE_SIZE) // 256) * 256
                needed_gib = (
                    max_fixed + runtime_headroom + active_fixed + prefix_slack + req_active_kv
                ) / _GIB
                return {
                    "ok": False,
                    "error": (
                        f"Requested max_seq_len={max_seq_len} x batch={num_slots} exceeds "
                        f"GPU KV budget ({gpu_kv_budget/_GIB:.2f} GiB/GPU). "
                        f"Max supported: {max_toks} tokens (or raise --max-vram >= {needed_gib:.2f} GiB)."
                    ),
                }
            eff_seq = max_seq_len
        else:
            p_r = prefix_ratio if enable_prefix_cache else 0.0
            active_budget = int(variable_gpu * (1.0 - p_r))
            eff_seq = ((active_budget // bytes_per_seq_page_all) * _KV_PAGE_SIZE // 256) * 256
            if eff_seq < 256:
                eff_seq = ((variable_gpu // bytes_per_seq_page_all) * _KV_PAGE_SIZE // 256) * 256
            eff_seq = min(eff_seq, max_pos)

        eff_pages = (eff_seq + _KV_PAGE_SIZE - 1) // _KV_PAGE_SIZE
        active_kv_used = eff_pages * bytes_per_seq_page_all
        prefix_gpu_budget = max(0, variable_gpu - active_kv_used)

        raw_layer_page = hkv_l * _KV_PAGE_SIZE * (2 * head_dim + 8) + 4 * (128 + 4)
        prefix_kv_page_bytes = total_kv_layers * ((raw_layer_page + 63) & ~63)
        raw_rec_snap = (
            num_gdn * (hv_l * 128 * 128 * 4 + dqkv_l * 3 * 2)
            + (2 * 4 * 2048 * 2)
            + (4 * 2048 * 2)
            + total_kv_layers * 3 * (128 * 4 + 3 * 4)
            + 2 * prefix_kv_page_bytes
        )
        prefix_rec_snap_bytes = (raw_rec_snap + 255) & ~255

        gpu_snaps = 0
        gpu_prefix_pages = 0
        host_snaps = 0
        host_kv_pages = 0
        if enable_prefix_cache and prefix_gpu_budget >= prefix_rec_snap_bytes:
            max_fit = prefix_gpu_budget // prefix_rec_snap_bytes
            if gpu_snaps_override > 0:
                gpu_snaps = min(gpu_snaps_override, max_fit)
            else:
                gpu_snaps = max(1, min(24, max_fit, (prefix_gpu_budget // 4) // prefix_rec_snap_bytes))
            rem_gpu = prefix_gpu_budget - gpu_snaps * prefix_rec_snap_bytes
            gpu_prefix_pages = rem_gpu // prefix_kv_page_bytes

            if host_kv_cache_bytes == 0:
                host_budget_total = 0
            elif host_kv_cache_bytes > 0:
                host_budget_total = host_kv_cache_bytes
            else:
                host_reserve = 30 * _GIB
                if host_avail_bytes > host_reserve + 512 * _MIB:
                    host_budget_total = min((host_avail_bytes - host_reserve) // 4, 8 * _GIB)
                else:
                    host_budget_total = 0
            host_per_rank = host_budget_total // world
            if host_per_rank >= prefix_rec_snap_bytes:
                max_h_snaps = host_per_rank // prefix_rec_snap_bytes
                host_snaps = max(1, min(128, max_h_snaps, (host_per_rank // 4) // prefix_rec_snap_bytes))
                rem_h = host_per_rank - host_snaps * prefix_rec_snap_bytes
                host_kv_pages = rem_h // prefix_kv_page_bytes

        gpu_kv_pool_bytes = (
            active_fixed
            + active_kv_used
            + gpu_snaps * prefix_rec_snap_bytes
            + gpu_prefix_pages * prefix_kv_page_bytes
        )
        host_kv_pool_bytes = world * (
            host_snaps * prefix_rec_snap_bytes + host_kv_pages * prefix_kv_page_bytes
        )

        return {
            "ok": True,
            "model_type": "qwen4_moe",
            "world_size": world,
            "gpu_total_bytes_min": min_total,
            "gpu_target_bytes_min": min_target,
            "gpu_fixed_est_max": max_fixed,
            "runtime_headroom_bytes": runtime_headroom,
            "effective_max_seq_len": eff_seq,
            "max_seq_len_auto": auto_mode,
            "max_batch_size": num_slots,
            "gpu_kv_pool_bytes_per_rank": gpu_kv_pool_bytes,
            "gpu_active_kv_pages_total": num_slots * eff_pages,
            "gpu_prefix_snapshots": gpu_snaps,
            "gpu_prefix_kv_pages": gpu_prefix_pages,
            "gpu_prefix_kv_tokens": gpu_prefix_pages * _KV_PAGE_SIZE,
            "host_avail_bytes": host_avail_bytes,
            "host_kv_pool_bytes_total": host_kv_pool_bytes,
            "host_prefix_snapshots": host_snaps,
            "host_prefix_kv_pages": host_kv_pages,
            "host_prefix_kv_tokens": host_kv_pages * _KV_PAGE_SIZE,
            "host_ple_table_bytes": int(20.48 * _GIB),
            "bytes_per_kv_page_per_slot": kv_bytes_per_page_per_slot,
            "bytes_per_prefix_snapshot": prefix_rec_snap_bytes,
        }
