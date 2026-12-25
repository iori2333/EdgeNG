# Qwen3.5 Dense（`RadixArk/Qwen3.8-27B-NVFP4`）模型结构、并行切分与状态管理

本文档说明 `packages/models/qwen3_5/` 中架构无关的模型实现设计，涵盖权重维度与混合精度放置、TP2 并行拓扑、统一物理页池 Prefix Cache、内置 1 层 MTP、双阶段 KV Pool 内存预算、L4 跨模型算子扩展，以及作为 Qwen 家族共用组件（27L ViT 与 Rust Codec 基础模块）唯一实现源的单向共享约定。

> `sm_86`（RTX 3080 20GB）相关的算子实现、`ncu`/`nsys` Roofline 调优与双卡端到端实测数据见 [sm86.md](sm86.md)；Tokenizer、模板编码、流式解析与图像预处理见 [codec.md](codec.md)。

---

## 1. 模型模块维度与放置（基于 `RadixArk/Qwen3.8-27B-NVFP4`）

模型配置 `model_type = "qwen3_5"`（`Qwen3_5ForConditionalGeneration`），总权重约 **`20.42 GiB`**（3 个 safetensors 分片，2,194 个张量）。采用 64 层 `3:1` GDN/FullAttn 混合主干，**无 MoE、无 PLE、无 mHC、无 Sparse Indexer**，主干采用标准单流残差连接：

| 子模块 | 数量与维度 | 原始精度 | 原始大小 | TP2 放置与并行策略 |
| :--- | :--- | :--- | :--- | :--- |
| **Dense SwiGLU MLP** (`layers.0..63.mlp.{gate,up,down}_proj`) | 64 层，`H = 5120`, `inter = 17408` | **NVFP4**（`U8` + Block-16 `F8_E4M3` + `F32 weight_scale_2`） | `8.965 GiB` | TP=2 按列/行切分（每卡 `inter_local = 8704`，544 个 Block-16 组），原生 NVFP4 驻留显存（`~4.48 GiB/GPU`） |
| **Linear Attention / GDN** (`layers.*.linear_attn`) | 48 层（每 4 层前 3 层）；`H_k = 16, H_v = 48, D = 128`, `conv1d(k=4)`，**`output_gate_type = "swish"`（SiLU）** | `in_proj_qkv/z`, `out_proj` 为 **FP8**（`F8_E4M3` + per-tensor `F32`）；`in_proj_a/b`, `conv1d`, `A_log`, `dt_bias`, `norm` 为 BF16 | `5.204 GiB` | TP=2 按 head 切分（每卡 **`8K / 24V` heads**，`H_v / H_k = 3`），加载期按目标 SM 转为架构量化线性权重（`~2.60 GiB/GPU`） |
| **Full Attention（Dense GQA）** (`layers.*.self_attn`) | 16 层（第 3, 7, …, 63 层）；`H_q = 24, H_kv = 4, D = 256`，`attn_output_gate = true`（`q_proj [12288, 5120]` 交错 Q+sigmoid gate），25% 交错 MRoPE `[11, 11, 10]`，`rope_theta = 1e7` | `q/k/v/o_proj` 为 **FP8**（`F8_E4M3` + per-tensor `F32`）；`q_norm/k_norm` 为 BF16；`kv_cache_scheme = FP8`（可选） | `1.563 GiB` | TP=2 按 head 切分（每卡 `12Q / 2KV` heads，GQA 6:1），无 Sparse Indexer（`~0.78 GiB/GPU`） |
| **`lm_head`** (`lm_head.*`) | `vocab_size = 248,320`, `H = 5120`（非 tied） | **NVFP4**（`U8 [248320, 2560]` + Block-16 `F8_E4M3` + `F32`） | `0.666 GiB` | TP=2 按词表行切分（每卡 `124,160` 行，`~0.33 GiB/GPU`），原生 NVFP4 计算，兼具主 verify 与 MTP draft 速度 |
| **`embed_tokens`** (`model.language_model.embed_tokens.weight`) | `vocab_size = 248,320`, `H = 5120` | BF16 | `2.368 GiB` | 置于 Host RAM（`host_uva` / `host_mmap`，零 GPU 显存占用；单 token 查表 10 KB） |
| **内置 MTP Layer** (`mtp.*`) | 1 层 FullAttn（`24Q:4KV, D=256`）+ Dense SwiGLU MLP + `mtp.fc [5120, 10240]` + `pre_fc_norm_{embedding,hidden}` + `mtp.norm` | BF16 | `0.791 GiB` | TP=2 全切分，加载期量化为架构线性权重（`~0.20 GiB/GPU`），复用主模型 NVFP4 `lm_head` |
| **Vision Encoder** (`model.visual.*`) | 27 层 ViT（`H=1152, 16 heads, inter=4304`）+ 2×2 Merger（`4608 -> 5120`） | BF16 | `0.858 GiB` | PP=2 切分（默认 `14+13`，`~0.44 GiB/GPU`），唯一实现归属 `packages/models/qwen3_5/`，供 `qwen4_moe` 复用 |
| **RMSNorm 权重语义（关键）** | 主干 64 层 `input/post_attention_layernorm`、`q_norm/k_norm`、`model.language_model.norm` 及全部 `mtp.*norm` | BF16 | `~0.001 GiB` | **0-centered（`1.0 + w`）**；唯独 `linear_attn.norm.weight` 为 **1-centered（直接乘 `w`）** |

> **混合量化格式兼容原则**：`weight_loader` 同时支持 checkpoint 线性层为 **BF16**、**FP8 (`F8_E4M3` + `weight_scale`)** 或 **NVFP4 (`U8` + Block-16 `F8_E4M3` + `weight_scale_2`)**，从而不仅兼容 `RadixArk/Qwen3.8-27B-NVFP4` 与 `nvidia/Qwen3.8-27B-NVFP4`，也能无改动加载任意同家族 Qwen3.5 Dense（如 0.8B / 9B / 27B）BF16 / FP8 / NVFP4 权重。

---

## 2. 并行切分与显存放置（组件级 `ParallelPlan`）

`Qwen35ParallelPlanner` 接入 `packages/core/` 的统一 `DeviceMesh` + `ParallelPlan` SPI，支持单卡（TP=1，如 24GB/32GB 单卡或小尺寸 Qwen3.5）与双卡/多卡（TP=2/4，默认双卡 Plan）：

| 组件名 | 默认双卡策略 | 维度整除约束（TP=`p`） | 跨卡通信原语 |
| :--- | :--- | :--- | :--- |
| `embed` | `host_uva`（备选 `host_mmap`） | — | 无（CPU/UVA 查表直接写各 rank 激活） |
| `vision` | `pp:14+13`（单卡 `single:0`） | `stage_layers` 求和等于 `depth=27` | 阶段交界单次 Host 中转（无层间 AllReduce） |
| `linear_attn` | `tp:2` | `H_k % p == 0` 且 `H_v % p == 0`（`16/48` 可被 2/4/8 整除） | 每层 `out_proj` 末尾 1 次 `all_reduce_bf16` |
| `full_attn` | `tp:2` | `H_q % p == 0` 且 `H_kv % p == 0`（`24/4` 可被 2/4 整除） | 每层 `o_proj` 末尾 1 次 `all_reduce_bf16` |
| `mlp` | `tp:2` | `inter % p == 0` 且 `(inter/p) % 16 == 0`（`17408/2 = 8704 = 544×16`） | 每层 `down_proj` 末尾 1 次 `all_reduce_bf16` |
| `lm_head` | `tp:2` | `vocab_size % p == 0`（`248320/2 = 124160`） | `ICommunicator::all_gather_small()` 交换 Top-K 候选包 |
| `mtp` | `tp:2`（跟随主干） | `mtp.fc` 按输出行/输入列切分或复制后行切；Attn/MLP 同主干 | 每层 2 次 `all_reduce_bf16` + 复用 `lm_head` 采样 |

单层前向（每层 2 次小包 AllReduce，64 层共 128 次，单次 `B=1, W=4` 载荷 `4 × 5120 × 2B = 40 KB`）：
1. **GDN 层（48 层）**：
   `rmsnorm_quant(offset=1.0)` → 融合 `[qkv, z, a, b]` 线性投影（FP8→架构量化线性权重 + BF16 `a/b` 并入同一 `qkvzab_proj`）→ `gdn_conv_l2norm_gates` → `gdn_recurrence`（Prefill 走 Chunk-32 WY Tensor Core，Verify 走只读状态推进）→ `gdn_rmsnorm_gated_quant(SiLU, offset=0.0)` → `out_proj` → `all_reduce_add_rmsnorm_quant(post_attn_ln_w, offset=1.0)`（`M=1..2` 四合一单核，`M>=3` 回退 `all_reduce_add` + `rmsnorm_quant`）→ `launch_nvfp4_swiglu_mlp`（`M=1..4` 走 `blk16` 块内量化融合双核，零 `quantize_act`；`M>=5` 走 `gate_up_swiglu_quant` + `down_proj`）→ `all_reduce_add_rmsnorm_quant(next_input_ln_w, offset=1.0)`。
2. **Full Attention 层（16 层）**：
   融合 `[q, gate, k, v]` 线性投影 → `paged_attn_write_kv_rope`（`q_norm`/`k_norm` `1+w` + 25% 交错 MRoPE + INT8 KV 写回）→ `paged_attn_forward`（Dense GQA + sigmoid output gate + 量化输出）→ `o_proj` → `all_reduce_add_rmsnorm_quant(post_attn_ln_w, offset=1.0)` → Dense NVFP4 MLP（同上）。

---

## 3. 混合状态管理与双层统一物理页池 Prefix Cache

由于 `qwen3_5` 没有 Sparse Indexer、PLE、mHC 和 DFlash2，每条活跃序列的状态结构比 `qwen4_moe` 更精简：

1. **17 层 Full Attention INT8 Paged KV（16 主层 + 1 MTP，`BLOCK_SIZE = 16`）**：
   - 每层每个物理页存储 `k_cache [16, H_kv_l, 256]`（INT8）、`v_cache [16, H_kv_l, 256]`（INT8）及 per-token scales `k_scales/v_scales [16, H_kv_l]`（FP32）。
   - TP2（`H_kv_l = 2`）下单页单层 `16 × 2 × (2 × 256 + 8) = 16,640 B`，17 层合计 **`282,880 B/page`（`17.27 KiB/token/GPU`）**；MTP 回滚为 O(1) 逻辑长度截断。
2. **48 层 GDN 状态（TP2 下 `H_k_l = 8, H_v_l = 24, D = 128`）**：
   - 递推状态矩阵 `S`：`24 × 128 × 128 × 4B = 1.5 MiB/L`，48 层合计 **`72 MiB/slot/GPU`**；
   - 卷积状态：`48 × (2×8 + 24) × 128 × 3 × 2B = 1.41 MiB/slot/GPU`；
   - 同样采用 **Read-Only Verify + Fast Commit**：verify 阶段只读稳定状态推进 $W = K+1$ 步并将中间张量存入每槽 verify buffer，rejection sampling 确定接受长度 $n_{\text{accept}}$ 后原地提交卷积与状态矩阵。
3. **双层零拷贝 Prefix Cache（`packages/models/qwen3_5/src/prefix_cache.cu`）**：
   - **Tier-1 GPU 统一物理页池**：所有活跃槽与 GPU prefix cache 共享同一块 16-token 物理页池，按 `链式 token 哈希 + PrefixImageSig(image_hash, offset, num_tokens)` 零拷贝复用满页；每槽 48 层 `gdn_s` 与 `gdn_conv` 在统一 KV Arena 内连续排布（支持 `reset_slot` 2 次连续清零与 Tier-1 2 次连续 D2D 快照/恢复）；GDN 断点快照池默认保留热槽（自动上限 `6–8` 槽，`~73.5 MiB/槽/GPU`），并保存 1 个非对齐尾页以支持任意长度断点 COW 恢复。
   - **Tier-2 异步双流 Mapped Pinned Host RAM 池**：采用 layer-major 布局，配备每卡低优先级 `d2h_stream`（保存快照时非阻塞发起 GPU0 ∥ GPU1 后台 D2H 镜像）与高优先级 `h2d_stream`（Host 命中时按 `GDN 0..2 -> FullAttn 0 -> ... -> last_hidden -> MTP` 发射逐层 `Qwen35LayerRestoreEvents`，与 suffix prefill 硬件事件重叠掩盖传输延迟）。因无 Sparse Indexer，不需要复杂负页号冷页 UVA 路径。
   - **Chunked Prefill 与完整启动热身**：实现 `begin_prefill_slot` / `step_prefill_slot`（`supports_chunked_prefill() = true`）与覆盖 512-tok prefill + `K=0/max_mtp_k` CUDA Graph + 2×2 ViT 的 `warmup()`。

---

## 4. 双阶段 KV Pool 内存预算模型与 `qwen3_5` CLI 选项

`Qwen35Engine::init()` 与 Rust `Qwen35ModelPlugin::estimate_memory_plan()`（供 `edgeng inspect` 使用）共享同一两阶段估算公式：

- **Phase 1 固定占用（以 `RadixArk/Qwen3.8-27B-NVFP4` @ TP2 为例）**：
  - 权重 Arena（含 64L NVFP4 MLP + 64L GDN/Attn W8A8 + NVFP4 `lm_head` + 1L W8A8 MTP，TP2 `mtp.fc` 列切分后实测）：`8.39 GiB/GPU`（开启 PP2 ViT `14+13` 合计 `~8.83 GiB/GPU`）；
  - Fixed Scratch（激活、Verify buffer、AllReduce staging、Split-K 缓冲）：`~167 MiB/GPU`（`B=1`）至 `~440 MiB/GPU`（`B=4`）；
  - CUDA Graph / 运行期余量：`384–512 MiB`（开启 Graph）/ `192 MiB`（关闭）。
  - **Phase 1 合计**：`edgeng inspect` 估算 `GPU0 = 9.96 GiB, GPU1 = 10.00 GiB`。
- **Phase 2 统一物理 KV 池分配（`--max-vram 18G`、`max_batch_size = 4`）**：
  - `edgeng inspect` 预估统一物理 KV 页池 `7.02 GiB/GPU`（`26,643` 页 / `426,288` tokens，含 4 个热 GDN 快照），实机运行池 `5.70 GiB/GPU`（`21,631` 页 / `346,096` tokens）；
  - `--max-seq-len auto` 推导结果封顶至模型原生 `max_position_embeddings = 262,144`（完整 256K 驻留显存，且可同时承载并发槽位与 GPU Prefix Cache）。
- **Host RAM 占用**：`embed_tokens` 仅 `2.37 GiB`（无 20.5 GiB PLE 表），Tier-2 Host KV 池默认 `auto = 2.00 GiB`（`4` 快照、`2,707` 页），可通过 `--host-kv-cache-size 8G/16G` 按需扩展。

### `qwen3_5` 专属 CLI 选项（由 `Qwen35ModelPlugin` 注册）
| CLI 参数 | 对应 `model_options` 键 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `--qwen3-5-fp32-gdn-verify` | `force_fp32_gdn_verify=true` | `false` | MTP verify 阶段强制使用 FP32 GDN 递推 |
| `--qwen3-5-force-host-shm` | `force_host_shm=true` | `false` | 强制双卡使用 host-mapped SHM 通信路径 |
| `--qwen3-5-gpu-snapshots N` | `gpu_snapshots` | `0` (auto) | 覆盖 GPU prefix GDN 快照槽数量 |

---

## 5. 内置 1L MTP 与自适应 `K(B)` 策略

`RadixArk/Qwen3.8-27B-NVFP4` 内置 1 层标准 Qwen3.5 MTP（`mtp.*`）：
1. **输入融合（TP2 列切分零拼接）**：TP2 下将 `mtp.fc [5120, 10240]` 按输入列切分（Rank 0 持有前半权重计算 `rmsnorm(e_t)`，Rank 1 持有后半权重计算 `rmsnorm(h_t)`），消除 `[2H]` 拼接/二次量化并将单卡权重读量减半（节省 `26 MiB/GPU`），末尾以四合一 `all_reduce_add_rmsnorm_quant` 直接规约并归一化进入 MTP FullAttn；单卡下保留 `[2H]` 拼接路径。
2. **单层 Transformer**：1 层标准 FullAttn（`24Q:4KV, D=256`，交错 Q+sigmoid gate，25% MRoPE，占用统一 KV 池第 17 层；KV-only catch-up 使用零拷贝 `kv_proj` 切片跳过 Q/Gate 计算）+ 1 层 Dense SwiGLU MLP + `mtp.norm (1+w)`。
3. **直接复用主模型 NVFP4 `lm_head` 与无偏 `T > 0` 拒绝采样**：因主模型 `lm_head` 本身就是原生 NVFP4（TP2 仅 `0.33 GiB/GPU`），Draft 阶段与 Verify 阶段共用同一 `lm_head` 权重，**无需额外维护 INT4 Draft LMHead 副本**；共享 L4 `tp2_merge_and_mtp_sample` 在草稿采样核内直接导出 `d_sampled_prob_out` 与稀疏 Top-64 `q_rows`，使 `T > 0` 随机采样在 Whole-Step CUDA Graph 下同样支持精确残差重采样 $\mathrm{norm}(\max(0, p - q))$。
4. **多槽批量 MTP Draft / KV-only Catch-up 与自适应 $K(B)$**：`B > 1` 并发时通过 `forward_mtp_draft_batch_rank`（每草稿步 `M = B` 单次读权）与 `forward_mtp_kv_only_batch_rank`（`M = B·K` 单次 `mtp.fc + kv_proj`）消除串行 $B\times$ 权重读放大；27B Dense 默认 `B=1 -> K=3`、`B=2 -> K=2`、`B>=3 -> K=1`。

---

## 6. 算子归属边界与 `packages/kernels/` L4 扩展设计

严格遵守 [docs/architecture.md](../architecture.md) §2.1 的内聚单包与编译期去虚化原则，**将 Qwen3.5 所需的通用算子沉淀至 `packages/kernels/`**，使 `packages/models/qwen3_5/` 保持极致精简、架构无关：

| 归属层 | 新增 / 复用算子与接口 | 设计契约与跨架构演进 |
| :--- | :--- | :--- |
| **`packages/kernels/`** — 扩展 `LinearOpsBase<TraitsT>`（`backend.h`） | 新增 `quantize_fp8_weight_rows(const uint8_t *w_fp8_e4m3, float weight_scale, LinearWeight &dst, int32_t row_offset, int32_t chunk_n, cudaStream_t stream)` | 加载期直接消化 checkpoint 中的 `F8_E4M3` + `F32 weight_scale` 权重：`sm_86` GPU 侧直接转为 per-row INT8（1:1 显存零膨胀）；规划 `sm_89/120` 原生存储 FP8 零转换 |
| **`packages/kernels/`** — 新增 **`Nvfp4LinearOpsBase<TraitsT>`**（`nvfp4_linear.h`） | 1. `nvfp4_linear_footprint(N, K)` & `bind_nvfp4_weight(...)`<br>2. `repack_nvfp4_weight_rows(...)` / `repack_nvfp4_gate_up_rows(...)`<br>3. `launch_nvfp4_linear(x_quant, out_bf16, residual_add, M, w, ws, stream)`（用于 `down_proj`、`lm_head`）<br>4. `launch_nvfp4_gate_up_swiglu_quant(...)`（通用大 M 融合 `gate/up` + SwiGLU + 量化）<br>5. `launch_nvfp4_swiglu_mlp(x_quant, inter_scratch, out_bf16, M, gate_up, down, ws, stream)`（`M=1..4` 走 16-warp `blk16` 块内量化双核，彻底消除 `quantize_act` 与 `inter_bf16` 往返） | `sm_86` 复用 `src/arch/sm86/nvfp4_unpack.cuh`（bit-exact FP4→INT8 解包 + 小 M `blk16`/warp-GEMV / 大 M `mma.m16n8k16`）；规划 `sm_89` 走 FP4→FP8；规划 `sm_120` 走原生硬件 NVFP4 Tensor Core（零 LUT） |
| **`packages/kernels/`** — 新增 **`PagedAttnOpsBase<TraitsT>`**（`paged_attn.h`） | 通用稠密 GQA Paged Attention（**无 Sparse Indexer**）：<br>1. `paged_attn_write_kv_rope(...)`（支持 `q_norm/k_norm (1+w)`、25% 交错 MRoPE、Paged KV 量化写回）<br>2. `paged_attn_prefill(...)` / `paged_attn_decode(...)`（支持 `attn_output_gate` sigmoid 门控、可选直接输出 `TraitsT::QuantAct` 省去 BF16 中转、Split-KV 并行） | `PagedKvCache` 按 SM 强类型定义（`sm_86` 为 INT8 Paged KV，规划 `sm_89/120` 可支持 FP8 KV）；后续 Llama / Qwen3 / Gemma 等稠密 GQA 模型可直接复用 |
| **`packages/kernels/`** — 已有能力直接复用 | `GdnOpsBase<TraitsT>`（已验证支持 `H_k=8, H_v=24`, `H_v/H_k=3`, SiLU gate）+ `src/common/sampling.cu`（`tp2_local_topk` / `tp2_merge_and_mtp_sample`） | 零重复代码，编译期完全去虚化 |
| **`packages/models/qwen3_5/src/`**（模型通用层） | `Qwen35EngineImpl<KernelsT>`（模板仅依赖 `KernelsT`，在 `init()` 期由 `dispatch_device_arch` 派发一次）、`config`、`parallel_plan`、`weight_loader`、`forward_layers`、`prefill`、`decode_step`、`prefix_cache`、`serving_backend` 以及纯 BF16 辅助核 `qwen3_5_ops.cu`（`mtp_concat_norm_quant`、`embed_lookup`、残差加等） | **无需模型专属 `src/arch/<sm>/`**（所有量化与架构特化均已收口在 L4 `packages/kernels/`）；严禁在 `qwen3_5/src/` 中出现 `Sm86` 或 `int8_t` |

---

## 7. Qwen 家族单向共享约定（`qwen4_moe → qwen3_5`）

为避免引入多余的 `qwen_common/` 目录，同时保证协议解析器、Tokenizer、图像预处理与 27L ViT 仅维护**唯一一份真实实现**，采用单向模型间依赖 `qwen4_moe → qwen3_5`（无环，且保持 L1/L2 `serve`/`core` 对所有模型的完全零依赖）：

1. **C++ 27L ViT（`packages/models/CMakeLists.txt` + `qwen3_5/src/vision_encoder.cu`）**：
   - 将原 `Qwen4VisionEncoder` 泛化为 `QwenVisionEncoder`（支持配置化 `out_hidden_size`：`5120` for Qwen3.5 / `2048` for Qwen4），唯一源码置于 `packages/models/qwen3_5/include/edgeng/models/qwen3_5/vision_encoder.h` 与 `src/vision_encoder.cu`。
   - 统一由 `packages/models/CMakeLists.txt` 自动发现全部模型目录并编译进单一 `edgeng_models` 目标，共享源码天然只编一次、零额外辅助 target、零重复符号。
2. **纯 Rust Codec 公共模块（`packages/models/qwen3_5/rust/`）**：
   - `edgeng-model-qwen3_5` 与 `edgeng-model-qwen4` 均为纯 Rust crate（无 `build.rs`，所有 C++/CUDA 模型由顶层 `build.rs` 按选定 SM 架构一次性构建 `edgeng_models`）。
   - `edgeng-model-qwen3_5` 维护唯一的 `tokenizer`、`stream_parser` 和 `image_processor`；`edgeng-model-qwen4` 直接依赖 `edgeng-model-qwen3_5` 复用上述 3 个纯 Rust 模块，仅保留 Qwen4 专属的 `chat_encoder.rs`、`memory_plan.rs` 和 `codec.rs`。

---

## 8. 分阶段落地状态与验收门禁（M1–M4 已全部完成）

1. **M1 — L4 通用算子扩展（`packages/kernels/`，已完成）**：
   - 完成 `LinearOpsBase::quantize_fp8_weight_rows`、`Nvfp4LinearOpsBase`（含 `blk16` 融合 `launch_nvfp4_swiglu_mlp`）与 `PagedAttnOpsBase`（Dense GQA + sigmoid gate + 25% MRoPE + INT8 KV）的 `sm_86` 后端；
   - `test_nvfp4_linear`、`test_paged_attn`、`test_gdn`（含 `H_k=8, H_v=24` SiLU 用例）、`compute-sanitizer memcheck`（0 errors）与 `ncu` 单算子带宽验证全部通过。
2. **M2 — `qwen3_5` 纯文本主干端到端跑通（已完成）**：
   - 完成 `packages/models/qwen3_5/` C++ 配置、权重加载（NVFP4 + FP8 + BF16）、TP2 并行规划、64L Eager 前向与 `bench_qwen3_5_e2e`；
   - 双 RTX 3080 20GB 实测 `RadixArk/Qwen3.8-27B-NVFP4` 数值稳定、语义正常。
3. **M3 — 性能闭环（内置 1L MTP + CUDA Graph + 双层 Prefix Cache + 连续批处理，已完成）**：
   - 完成 1L MTP（`K=1..3`）、Whole-Step CUDA Graph（`B=1..4`）、双层 GPU+Host Prefix Cache、`IServingBackend` 注册以及四轮 `ncu`/`nsys` Roofline 调优（`K=0` `14.77 ms / 67.7 tok/s`、`K=3` `18.67 ms / 147.9 tok/s`、`K=0` vs `K=3` **128/128 token 逐位一致**，详见 [sm86.md](sm86.md) §3）。
4. **M4 — ViT 共享迁移、Rust Codec 全栈与 Recipe 接入（已完成）**：
   - `vision_encoder.cu` 与纯 Rust `tokenizer`/`stream_parser`/`image_processor` 已迁至 `packages/models/qwen3_5/`，由统一 `packages/models/CMakeLists.txt`（`edgeng_models`）和纯 Rust crate 依赖单向共享给 `qwen4_moe`；
   - 顶层 `Cargo.toml` 默认自动编入全部已支持模型并仅按 SM 架构分 feature（`sm86` / `sm89` / `sm120`），通过 `ctest`（12/12）与 `cargo test --workspace`（22/22），并补齐 `recipes/qwen3_5/2x_rtx3080_20g_sm86/`（`plan.json`、`inspect.sh`、`serve.sh`、`bench.sh`、`README.md`）。
