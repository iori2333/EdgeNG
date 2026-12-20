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
        self._default_top_p = 1.0
        self._default_top_k = 0
        gen_cfg_path = Path(model_dir) / "generation_config.json"
        if gen_cfg_path.is_file():
            try:
                gcfg = json.loads(gen_cfg_path.read_text(encoding="utf-8"))
                if gcfg.get("top_p") is not None:
                    self._default_top_p = float(gcfg["top_p"])
                if gcfg.get("top_k") is not None:
                    self._default_top_k = int(gcfg["top_k"])
            except Exception:
                pass

    @property
    def model_type(self) -> str:
        return "qwen4_moe"

    @property
    def tokenizer(self) -> Qwen4Tokenizer:
        return self._tokenizer

    @property
    def image_processor(self) -> Qwen4ImageProcessor:
        return self._image_processor

    def default_sampling_params(self) -> tuple[float, int]:
        """Return Qwen4 generation_config.json defaults (e.g. top_p=0.95, top_k=20)."""
        return self._default_top_p, self._default_top_k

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
            help="Override GPU prefix GDN snapshot count (0 = auto-size, default up to 8)",
        )
        group.add_argument(
            "--draft-model-dir",
            default="",
            help="Path to local DFlash2 draft model checkpoint directory (enables block-diffusion drafting)",
        )
        group.add_argument(
            "--qwen4-dflash-bf16",
            action="store_true",
            help="Use BF16 cuBLAS instead of W8A8 INT8 for DFlash2 draft backbone",
        )
        group.add_argument(
            "--qwen4-dflash-w8a8-head",
            action="store_true",
            help="Use W8A8 instead of INT4-G64 LMHead for DFlash2 draft logits",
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
        draft_dir = str(getattr(args, "draft_model_dir", "") or "").strip()
        if draft_dir:
            opts["draft_model_dir"] = str(Path(draft_dir).resolve())
        if getattr(args, "qwen4_dflash_bf16", False):
            opts["dflash_bf16"] = "true"
        if getattr(args, "qwen4_dflash_w8a8_head", False):
            opts["dflash_w8a8_head"] = "true"
        return opts

    @classmethod
    def default_mtp_k(cls, model_options: dict[str, str]) -> int:
        """Use K=7 when DFlash2 block-diffusion drafting is configured, else K=3."""
        return 7 if str(model_options.get("draft_model_dir", "")).strip() else 3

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
        parallel_plan: dict[str, Any] | None = None,
        parallel_overrides: list[str] | None = None,
    ) -> dict[str, Any] | None:
        """Analytical Qwen4-MoE unified paged KV memory plan matching `Qwen4DualGpuEngine::init()`."""
        cfg_path = Path(model_dir) / "config.json"
        if not cfg_path.is_file() or not gpu_total_bytes:
            return None
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        tc = raw.get("text_config", raw)
        vc = raw.get("vision_config") or {}

        world = len(gpu_total_bytes)
        if world <= 0 or world > 2:
            return {
                "ok": False,
                "error": f"Qwen4-MoE currently supports 1 or 2 GPUs (requested {world}).",
            }
        num_slots = max(1, min(4, int(max_batch_size)))
        hidden_size = int(tc.get("hidden_size", 2048))
        hc_dim = hidden_size * int(tc.get("hc_num_streams", 4))
        hc_lowrank = int(tc.get("hc_lowrank", 256))
        num_experts = int(tc.get("num_experts", 256))
        moe_inter = int(tc.get("moe_intermediate_size", 512))
        shared_inter = int(tc.get("shared_expert_intermediate_size", 512))
        vocab_size = int(tc.get("vocab_size", 248320))
        ple_conv_len = int(tc.get("ple_conv_kernel_size", 4)) * int(
            tc.get("ple_conv_dilation", 3)
        ) - int(tc.get("ple_conv_dilation", 3))
        max_pos = int(tc.get("max_position_embeddings", 1048576))

        layer_types = tc.get("layer_types") or []
        num_gdn = sum(1 for lt in layer_types if lt == "linear_attention")
        num_attn = sum(1 for lt in layer_types if lt != "linear_attention")
        if num_gdn == 0 and num_attn == 0:
            num_gdn, num_attn = 30, 10
        num_layers = num_gdn + num_attn
        draft_dir = str(model_options.get("draft_model_dir", "")).strip()
        use_dflash2 = bool(enable_mtp and draft_dir)
        dflash_bf16 = str(model_options.get("dflash_bf16", "")).lower() in (
            "1",
            "true",
            "yes",
        )
        has_builtin_mtp = bool(
            not use_dflash2 and enable_mtp and int(tc.get("mtp_num_hidden_layers", 1)) > 0
        )
        total_kv_layers = num_attn + (1 if has_builtin_mtp else 0)
        has_vis = bool(enable_vision and bool(vc))
        vit_depth = int(vc.get("depth", 27)) if has_vis else 0

        # Parse & merge ParallelPlan JSON + CLI overrides (mirrors Qwen4ParallelPlanner).
        known_comps = {
            "embed",
            "ple",
            "vision",
            "linear_attn",
            "full_attn",
            "moe_routed",
            "moe_shared",
            "lm_head",
            "mtp",
            "dflash2",
        }
        comps: dict[str, Any] = {}
        if isinstance(parallel_plan, dict):
            raw_comps = parallel_plan.get("components")
            if isinstance(raw_comps, dict):
                comps.update(raw_comps)
        for ov in parallel_overrides or []:
            if "=" not in ov:
                return {"ok": False, "error": f"Invalid --parallel override {ov!r}"}
            ck, cv = ov.split("=", 1)
            comps[ck.strip()] = cv.strip()
        for ck in comps:
            if ck not in known_comps:
                return {
                    "ok": False,
                    "error": f"Unknown component {ck!r} in ParallelPlan.",
                }

        def _parse_spec(raw_spec: Any) -> dict[str, Any]:
            if isinstance(raw_spec, dict):
                out_d = dict(raw_spec)
                out_d["mode"] = str(out_d.get("mode", "auto")).strip().lower()
                if out_d["mode"] == "rep":
                    out_d["mode"] = "replicated"
                return out_d
            s = str(raw_spec).strip()
            mode_part, _, arg = s.partition(":")
            m = mode_part.strip().lower()
            if m == "rep":
                m = "replicated"
            arg = arg.strip()
            res: dict[str, Any] = {"mode": m}
            if not arg:
                return res
            if m == "single":
                res["ranks"] = [int(arg)]
            elif m in ("tp", "dp"):
                res["size"] = int(arg)
            elif m == "ep":
                if "," in arg or "+" in arg:
                    sep = "," if "," in arg else "+"
                    res["experts_per_rank"] = [int(x.strip()) for x in arg.split(sep)]
                else:
                    res["size"] = int(arg)
            elif m == "pp":
                if "+" in arg:
                    sl = [int(x.strip()) for x in arg.split("+")]
                    res["stage_layers"] = sl
                    res["stages"] = [[i] for i in range(len(sl))]
                elif "," in arg:
                    res["stages"] = [[int(x.strip())] for x in arg.split(",")]
                else:
                    res["size"] = int(arg)
            return res

        def _resolve_tp(name: str, div_a: int, div_b: int) -> tuple[str, int] | dict[str, Any]:
            spec = _parse_spec(comps[name]) if name in comps else {"mode": "auto"}
            m = spec["mode"]
            if m == "auto":
                m = "tp" if world > 1 else "single"
                req_tp = world
            else:
                req_tp = int(spec.get("tp") or spec.get("size") or 0)
            if m == "single":
                if world > 1:
                    return {"ok": False, "error": f"{name}=single is only valid on 1 GPU."}
                return "single", 1
            if m == "replicated":
                return "replicated", 1
            if m == "tp":
                tp = req_tp if req_tp > 0 else world
                if tp == 1:
                    return ("replicated" if world > 1 else "single"), 1
                if tp != world:
                    return {"ok": False, "error": f"{name} requested tp={tp} on {world} GPU(s)."}
                if (div_a % tp) != 0 or (div_b % tp) != 0:
                    return {"ok": False, "error": f"{name} dimensions not divisible by tp={tp}."}
                return "tp", tp
            return {"ok": False, "error": f"{name}: unsupported mode {m!r}."}

        # 1. embed / ple
        embed_spec = _parse_spec(comps["embed"]) if "embed" in comps else {"mode": "auto"}
        embed_mode = "host_uva" if embed_spec["mode"] == "auto" else embed_spec["mode"]
        if embed_mode not in ("host_uva", "host_mmap"):
            return {"ok": False, "error": f"embed supports host_uva/host_mmap (got {embed_mode!r})."}
        if use_dflash2 and embed_mode != "host_uva":
            return {"ok": False, "error": "DFlash2 draft requires embed=host_uva."}

        # 2. vision stages
        vit_layers_per_rank = [0] * world
        vit_has_patch = [False] * world
        vit_has_merger = [False] * world
        vis_summary = "off"
        if has_vis:
            vspec = _parse_spec(comps["vision"]) if "vision" in comps else {"mode": "auto"}
            vm = vspec["mode"]
            if vm == "auto":
                vm = "pp" if (world >= 2 and vit_depth >= 2) else "single"
            if vm == "single":
                owner = int((vspec.get("ranks") or [0])[0])
                if owner < 0 or owner >= world:
                    return {"ok": False, "error": f"vision single rank {owner} out of range."}
                vit_layers_per_rank[owner] = vit_depth
                vit_has_patch[owner] = True
                vit_has_merger[owner] = True
                vis_summary = f"single:{owner}"
            elif vm == "pp":
                if vspec.get("stages"):
                    sranks = [int(s[0] if isinstance(s, list) else s) for s in vspec["stages"]]
                else:
                    nstg = int(vspec.get("size") or world)
                    sranks = list(range(nstg))
                if not sranks or any(r < 0 or r >= world for r in sranks):
                    return {"ok": False, "error": "Invalid vision PP stage ranks."}
                if vspec.get("stage_layers"):
                    slayers = [int(x) for x in vspec["stage_layers"]]
                    if len(slayers) != len(sranks) or sum(slayers) != vit_depth or any(x <= 0 for x in slayers):
                        return {"ok": False, "error": f"vision stage_layers {slayers} must sum to {vit_depth}."}
                else:
                    base, rem = divmod(vit_depth, len(sranks))
                    slayers = [base + (1 if i < rem else 0) for i in range(len(sranks))]
                for i, (rk, lc) in enumerate(zip(sranks, slayers)):
                    vit_layers_per_rank[rk] += lc
                    if i == 0:
                        vit_has_patch[rk] = True
                    if i == len(sranks) - 1:
                        vit_has_merger[rk] = True
                vis_summary = (
                    f"pp{len(sranks)}({'+'.join(str(x) for x in slayers)})"
                    if len(sranks) > 1
                    else f"single:{sranks[0]}"
                )
            else:
                return {"ok": False, "error": f"vision supports single/pp (got {vm!r})."}

        # 3. linear_attn, full_attn, lm_head, dflash2
        gdn_res = _resolve_tp(
            "linear_attn",
            int(tc.get("linear_num_key_heads", 16)),
            int(tc.get("linear_num_value_heads", 32)),
        )
        if isinstance(gdn_res, dict):
            return gdn_res
        gdn_mode, gdn_tp = gdn_res

        attn_res = _resolve_tp(
            "full_attn",
            int(tc.get("num_attention_heads", 16)),
            int(tc.get("num_key_value_heads", 2)),
        )
        if isinstance(attn_res, dict):
            return attn_res
        attn_mode, attn_tp = attn_res

        lm_res = _resolve_tp("lm_head", vocab_size, vocab_size)
        if isinstance(lm_res, dict):
            return lm_res
        lm_mode, lm_tp = lm_res

        # 4. moe_routed (uniform EP, asymmetric experts_per_rank, replicated, single)
        mspec = _parse_spec(comps["moe_routed"]) if "moe_routed" in comps else {"mode": "auto"}
        mm = mspec["mode"]
        if mm == "auto":
            mm = "ep" if world > 1 else "single"
        if mm == "single":
            if world > 1:
                return {"ok": False, "error": "moe_routed=single is only valid on 1 GPU."}
            experts_per_rank = [num_experts]
            moe_summary = "single"
        elif mm == "replicated":
            experts_per_rank = [num_experts] * world
            moe_summary = "rep"
        elif mm == "ep":
            if mspec.get("experts_per_rank"):
                experts_per_rank = [int(x) for x in mspec["experts_per_rank"]]
                if (
                    len(experts_per_rank) != world
                    or sum(experts_per_rank) != num_experts
                    or any(x <= 0 for x in experts_per_rank)
                ):
                    return {
                        "ok": False,
                        "error": f"moe_routed experts_per_rank {experts_per_rank} must have {world} positive entries summing to {num_experts}.",
                    }
            else:
                ep = int(mspec.get("ep") or mspec.get("size") or world)
                if ep == 1:
                    experts_per_rank = [num_experts] * world
                elif ep != world or (num_experts % ep) != 0:
                    return {"ok": False, "error": f"Invalid moe_routed ep={ep} on {world} GPU(s)."}
                else:
                    experts_per_rank = [num_experts // ep] * world
            moe_summary = (
                f"ep{world}({'+'.join(str(x) for x in experts_per_rank)})"
                if world > 1 and any(x < num_experts for x in experts_per_rank)
                else ("rep" if world > 1 else "single")
            )
        else:
            return {"ok": False, "error": f"moe_routed supports ep/replicated/single (got {mm!r})."}

        # 5. DFlash2 draft config & sharding
        dflash2_ring_bytes = 0
        df_layers, df_win, df_hq, df_hkv, df_hd, df_inter = 5, 2048, 16, 2, 128, 6144
        df_mode, df_tp = "single", 1
        if use_dflash2:
            df_cfg_path = Path(draft_dir) / "config.json"
            if df_cfg_path.is_file():
                try:
                    dc = json.loads(df_cfg_path.read_text(encoding="utf-8"))
                    df_layers = int(dc.get("num_hidden_layers", df_layers))
                    df_win = int(dc.get("sliding_window", df_win))
                    df_hq = int(dc.get("num_attention_heads", df_hq))
                    df_hkv = int(dc.get("num_key_value_heads", df_hkv))
                    df_hd = int(dc.get("head_dim", df_hd))
                    df_inter = int(dc.get("intermediate_size", df_inter))
                except Exception:
                    pass
            df_res = _resolve_tp("dflash2", df_hkv, df_inter)
            if isinstance(df_res, dict):
                return df_res
            df_mode, df_tp = df_res
            df_hkv_l = max(1, df_hkv // df_tp)
            dflash2_ring_bytes = df_layers * 2 * df_win * df_hkv_l * df_hd * 2

        def _fmt_tp(m: str, sz: int) -> str:
            return f"tp{sz}" if m == "tp" else ("rep" if m == "replicated" else "single")

        parallel_summary = (
            f"embed={embed_mode} ple=host_mmap vision={vis_summary} "
            f"gdn={_fmt_tp(gdn_mode, gdn_tp)} attn={_fmt_tp(attn_mode, attn_tp)} "
            f"moe={moe_summary} shared=rep lm_head={_fmt_tp(lm_mode, lm_tp)}"
            + (
                f" dflash2={_fmt_tp(df_mode, df_tp)}"
                if use_dflash2
                else (" mtp=builtin" if has_builtin_mtp else "")
            )
        )

        hk_l = int(tc.get("linear_num_key_heads", 16)) // gdn_tp
        hv_l = int(tc.get("linear_num_value_heads", 32)) // gdn_tp
        kd = int(tc.get("linear_key_head_dim", 128))
        dqkv_l = (2 * hk_l + hv_l) * kd
        hq_l = int(tc.get("num_attention_heads", 16)) // attn_tp
        hkv_l = int(tc.get("num_key_value_heads", 2)) // attn_tp
        head_dim = int(tc.get("head_dim", 256))
        vocab_l = vocab_size // lm_tp

        # Per-GPU fixed weight & ViT estimation matching `estimate_rank_weight_arena_bytes`.
        def _align64m(b: int) -> int:
            return ((b + 64 * _MIB - 1) // (64 * _MIB)) * (64 * _MIB)

        common_w = (
            (hc_dim * hidden_size + hidden_size * hidden_size)
            + num_layers * 2 * (hc_lowrank * hc_dim * 2)
            + num_gdn * ((2 * hk_l * kd + 2 * hv_l * kd + 2 * hv_l) * hidden_size + hidden_size * hv_l * kd)
            + num_attn * ((2 * hq_l + 2 * hkv_l) * head_dim * hidden_size + hidden_size * hq_l * head_dim + 640 * hidden_size)
            + num_layers * (num_experts * hidden_size * 2 + 3 * shared_inter * hidden_size)
            + (vocab_l * hidden_size + vocab_l * (64 * 16 + 32 * 2))
        )
        nvfp4_per_exp_all_layers = num_layers * (
            2 * moe_inter * (hidden_size // 2 + hidden_size // 16)
            + hidden_size * (moe_inter // 2 + moe_inter // 16)
        )
        mtp_per_exp = (2 * moe_inter * hidden_size + hidden_size * moe_inter) if has_builtin_mtp else 0
        df_bytes = 0
        if use_dflash2:
            df_bpe = 2 if dflash_bf16 else 1
            df_ql = (df_hq // df_tp) * df_hd
            df_kvl = (df_hkv // df_tp) * df_hd
            df_il = df_inter // df_tp
            df_bytes = df_bpe * (
                hidden_size * 5 * hidden_size
                + df_layers * ((df_ql + 2 * df_kvl) * hidden_size + hidden_size * df_ql + 3 * df_il * hidden_size)
            )

        vit_D = int(vc.get("hidden_size", 1152))
        vit_I = int(vc.get("intermediate_size", 4304))
        vit_block_b = (4 * vit_D * vit_D + 2 * vit_D * vit_I) * 2
        vit_patch_b = (vit_D * 1536 + 2304 * vit_D) * 2
        vit_merger_b = (4608 * 4608 + hidden_size * 4608) * 2
        vit_scratch_b = 180 * _MIB

        lm_extra_scr = (64 * _MIB) if (lm_tp == 1 and world > 1) else 0
        fixed_scratch = (432 * _MIB if use_dflash2 else 384 * _MIB) + lm_extra_scr
        cuda_ctx_comm = 360 * _MIB
        runtime_headroom = (512 * _MIB) if use_cuda_graph else (192 * _MIB)

        gpu_kv_budget = 1 << 62
        min_total = min(gpu_total_bytes)
        min_target = 1 << 62
        max_fixed = 0
        per_gpu_fixed: list[int] = []
        for r, total_b in enumerate(gpu_total_bytes):
            if r < len(max_vram_bytes_per_gpu) and max_vram_bytes_per_gpu[r] > 0:
                target_b = min(total_b, max_vram_bytes_per_gpu[r])
            elif max_vram_bytes > 0:
                target_b = min(total_b, max_vram_bytes)
            else:
                util = max(0.10, min(0.98, float(gpu_memory_utilization)))
                target_b = int(total_b * util)
            e_r = experts_per_rank[r]
            weight_r = _align64m(
                common_w + e_r * (nvfp4_per_exp_all_layers + mtp_per_exp) + df_bytes + 320 * _MIB
            )
            vit_r = 0
            if vit_layers_per_rank[r] > 0:
                vit_r = (
                    vit_layers_per_rank[r] * vit_block_b
                    + (vit_patch_b if vit_has_patch[r] else 0)
                    + (vit_merger_b if vit_has_merger[r] else 0)
                    + vit_scratch_b
                )
            fixed_r = weight_r + fixed_scratch + cuda_ctx_comm + vit_r
            per_gpu_fixed.append(fixed_r)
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
            _RAW_INDEXER_RING * (128 * 4 + 3 * 4) + 1024
        )
        shared_kv_bytes_per_page = total_kv_layers * (
            hkv_l * _KV_PAGE_SIZE * (2 * head_dim + 8) + 4 * (128 + 4)
        )
        raw_layer_page = hkv_l * _KV_PAGE_SIZE * (2 * head_dim + 8) + 4 * (128 + 4)
        prefix_kv_page_bytes = total_kv_layers * ((raw_layer_page + 63) & ~63)
        raw_rec_snap = (
            num_gdn * (hv_l * 128 * 128 * 4 + dqkv_l * 3 * 2)
            + (2 * 4 * 2048 * 2)
            + (4 * 2048 * 2)
            + total_kv_layers * 3 * (128 * 4 + 3 * 4)
            + prefix_kv_page_bytes
        )
        rec_dflash2_off = (raw_rec_snap + 255) & ~255
        prefix_rec_snap_bytes = (rec_dflash2_off + dflash2_ring_bytes + 255) & ~255

        # Tier-2 Pinned Host KV Pool sizing (independent of GPU max_seq_len).
        host_snaps = 0
        host_kv_pages = 0
        if enable_prefix_cache:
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
                host_snaps = max(
                    1, min(128, max_h_snaps, (host_per_rank // 4) // prefix_rec_snap_bytes)
                )
                rem_h = host_per_rank - host_snaps * prefix_rec_snap_bytes
                host_kv_pages = rem_h // prefix_kv_page_bytes

        # Fixed per-slot GDN states, rings, 1M page tables, and indexer score workspace.
        max_logical_pages = (max_pos + _KV_PAGE_SIZE - 1) // _KV_PAGE_SIZE
        active_fixed = (
            num_slots * (gdn_per_slot + fixed_ring_per_slot + max_logical_pages * 4 + 4096)
            + _MAX_EXCHANGE_TOKENS * max_logical_pages * 4 * 4
            + total_kv_layers * 4096
            + 8 * _MIB
        )

        # Small fixed GPU GDN snapshot reservation (KV pages are 100% unified).
        gpu_snaps_override = int(model_options.get("gpu_snapshots", "0") or 0)
        host_stage_gpu_bytes = (64 * prefix_kv_page_bytes + 4096) if host_kv_pages > 0 else 0
        gpu_snaps = 0
        gpu_snap_reserved = 0
        if enable_prefix_cache and gpu_kv_budget > (
            active_fixed + host_stage_gpu_bytes + prefix_rec_snap_bytes + 2 * _MIB
        ):
            spare_for_snaps = gpu_kv_budget - active_fixed - host_stage_gpu_bytes - 2 * _MIB
            max_fit_snaps = spare_for_snaps // prefix_rec_snap_bytes
            if gpu_snaps_override > 0:
                gpu_snaps = min(gpu_snaps_override, max_fit_snaps)
            else:
                gpu_snaps = max(
                    1, min(8, max_fit_snaps, (spare_for_snaps // 16) // prefix_rec_snap_bytes)
                )
            gpu_snap_reserved = (
                gpu_snaps * prefix_rec_snap_bytes + host_stage_gpu_bytes + 2 * _MIB
            )

        if gpu_kv_budget <= active_fixed + gpu_snap_reserved + 16 * shared_kv_bytes_per_page:
            return {
                "ok": False,
                "error": (
                    f"Available GPU KV budget ({gpu_kv_budget/_GIB:.2f} GiB/GPU) cannot hold "
                    f"per-slot GDN states for max_batch_size={num_slots} "
                    f"({(active_fixed + gpu_snap_reserved)/_GIB:.2f} GiB) + minimum 256-token KV pool."
                ),
            }

        avail_for_kv_pages = gpu_kv_budget - active_fixed - gpu_snap_reserved
        total_gpu_kv_pages = avail_for_kv_pages // shared_kv_bytes_per_page
        max_supported_tokens = min(
            max_pos, ((total_gpu_kv_pages * _KV_PAGE_SIZE) // 256) * 256
        )

        auto_mode = max_seq_len <= 0
        if not auto_mode:
            if max_seq_len > max_pos:
                return {
                    "ok": False,
                    "error": f"Requested max_seq_len={max_seq_len} exceeds model limit {max_pos}.",
                }
            req_pages = (max_seq_len + _KV_PAGE_SIZE - 1) // _KV_PAGE_SIZE
            if req_pages > total_gpu_kv_pages:
                req_kv_bytes = req_pages * shared_kv_bytes_per_page
                needed_gib = (
                    max_fixed
                    + runtime_headroom
                    + active_fixed
                    + gpu_snap_reserved
                    + req_kv_bytes
                ) / _GIB
                return {
                    "ok": False,
                    "error": (
                        f"Requested max_seq_len={max_seq_len} requires {req_pages} KV pages "
                        f"({req_kv_bytes/_GIB:.2f} GiB/GPU), exceeding unified GPU KV pool "
                        f"({total_gpu_kv_pages} pages / {avail_for_kv_pages/_GIB:.2f} GiB/GPU). "
                        f"Max supported: {max_supported_tokens} tokens "
                        f"(or raise --max-vram >= {needed_gib:.2f} GiB)."
                    ),
                }
            eff_seq = max_seq_len
        else:
            eff_seq = max_supported_tokens

        gpu_kv_pool_bytes = (
            active_fixed
            + total_gpu_kv_pages * shared_kv_bytes_per_page
            + gpu_snap_reserved
        )
        host_kv_pool_bytes = world * (
            host_snaps * prefix_rec_snap_bytes + host_kv_pages * prefix_kv_page_bytes
        )

        return {
            "ok": True,
            "model_type": "qwen4_moe",
            "world_size": world,
            "parallel_plan_summary": parallel_summary,
            "per_gpu_fixed_est_bytes": per_gpu_fixed,
            "gpu_total_bytes_min": min_total,
            "gpu_target_bytes_min": min_target,
            "gpu_fixed_est_max": max_fixed,
            "runtime_headroom_bytes": runtime_headroom,
            "effective_max_seq_len": eff_seq,
            "max_seq_len_auto": auto_mode,
            "max_batch_size": num_slots,
            "gpu_kv_pool_bytes_per_rank": gpu_kv_pool_bytes,
            "gpu_total_kv_pages": total_gpu_kv_pages,
            "gpu_total_kv_tokens": total_gpu_kv_pages * _KV_PAGE_SIZE,
            "gpu_prefix_snapshots": gpu_snaps,
            "host_avail_bytes": host_avail_bytes,
            "host_kv_pool_bytes_total": host_kv_pool_bytes,
            "host_prefix_snapshots": host_snaps,
            "host_prefix_kv_pages": host_kv_pages,
            "host_prefix_kv_tokens": host_kv_pages * _KV_PAGE_SIZE,
            "host_ple_table_bytes": int(20.48 * _GIB),
            "bytes_per_kv_page": shared_kv_bytes_per_page,
            "bytes_per_prefix_snapshot": prefix_rec_snap_bytes,
        }
