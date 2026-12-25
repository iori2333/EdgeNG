# Qwen4-35B-A3B-NVFP4 模型结构、并行切分与状态管理

本文档说明 `packages/models/qwen4_moe/` 中架构无关的模型实现，涵盖权重维度与放置策略、双卡 Plan-B 并行拓扑、Host RAM PLE 异步查表、GDN 混合状态 MTP 回滚、双层 GPU+Host prefix cache、双阶段 KV Pool 内存计算以及模型专属 CLI 选项。

> `sm_86`（RTX 3080 20GB）相关的 CUDA/PTX 算子实现、通信协议及 `ncu`/`nsys`/端到端实测数据见 [sm86.md](sm86.md)；Tokenizer、模板编码、流式解析与图像预处理见 [codec.md](codec.md)。

---

## 1. 模型模块维度与放置（基于 Checkpoint Safetensors 与 `config.json`）

| 子模块 | 数量与维度 | 原始精度 | 原始大小 | Plan-B 放置与并行策略 |
| :--- | :--- | :--- | :--- | :--- |
| **PLE N-gram 表** (`layers.1.ple.ple_embedding`) | 128 shards × `[1250028, 128]`（16 heads, 2/3-gram） | FP8 E4M3 + F32 scale | 20.48 GB | Host RAM `mmap` 常驻 + prefault；CPU 异步查表（2 KB/token），与 Layer 0 计算重叠 |
| **Routed Experts** (`layers.0..39.mlp.experts`) | 40 层 × 256 Experts, Top-8, `inter=512, H=2048` | NVFP4 (U8 + Block-16 F8_E4M3 + F32) | 18.12 GB | EP=2 分片（每卡 128 experts，约 9.06 GB），保留完整 `[512, 2048]` 形状 |
| **Linear Attention (GDN)** (`layers.*.linear_attn`) | 30 层（每 4 层前 3 层）；K: `16×128`, V: `32×128`, `conv1d(k=4)` | BF16（state 为 FP32） | 2.02 GB | TP=2 按 head 切分（每卡 `8K / 16V` heads），每卡权重与 GDN state 减半 |
| **Full Attention + Sparse Indexer** (`layers.*.self_attn`) | 10 层（第 3, 7, …, 39 层）；GQA `16:2`, `D=256`, sigmoid gate, 25% MRoPE, indexer `budget=2048, compress=4` | BF16 | 0.57 GB | TP=2 按 head 切分（每卡 `8Q / 1KV` heads），每卡 INT8 KV 字节成本减半 |
| **Hyper-Connections (mHC)** (`*hyper_connection*`) | `hc_count=4`（残差流宽 `8192`）, `hc_lowrank=256` | BF16 | 0.69 GB | 双卡复制（加载期可选转 W8A8） |
| **Shared Experts + Router + PLE Proj** | 40 层 Shared (`inter=512`) + Router (`256×2048`) + `layers.1.ple.{conv1d,k,v}` | BF16 | 0.38 GB | 双卡复制；Shared Expert 与 EP2 all-reduce 重叠执行 |
| **MTP Layer** (`mtp.*`) | 1 层 Full Attn（含 Indexer）+ HC + 256 Experts + Shared | BF16 | 1.72 GB | MTP Attn 采用 TP=2，MTP Experts 采用 EP=2（每卡 128 experts），支持 W8A8 量化 |
| **`embed_tokens` & `lm_head`** | `vocab_size = 248,320`, `H = 2048`，权重不共享 | BF16 | 2.03 GB | `embed_tokens` 置于 Host RAM 查表（零 GPU 显存占用）；`lm_head` 采用 TP=2（每卡 `124,160` 行），另配低比特 Draft LM head |
| **Vision Encoder (`model.visual.*`)** | 27 层 ViT (`H=1152, 16 heads, head_dim=72`) + 2×2 Merger (`4608->2048`) | BF16 | 0.89 GB | 支持单卡或 PP2（默认 `14+13`）切分，配合 64-bit `image_hash` LRU 缓存复用视觉嵌入；唯一实现与 `packages/models/qwen3_5/` 共用（由 `packages/models/CMakeLists.txt` 自动去重编入 `edgeng_models`） |

---

## 2. 双卡并行拓扑：Plan-A 与 Plan-B 权衡

双卡部署存在两种主要切分方案：
- **Plan-A（Replicated Non-Experts + Zero-Dispatch EP2）**：两卡复制全部 GDN 与 Full Attention 权重，每层仅在 MoE 末尾做 1 次 all-reduce（40 次/步），但每卡需重复读取 30 层 GDN + 10 层 Full Attention 权重并保存完整 GDN state 与 KV cache。
- **Plan-B（TP2 GDN / FullAttn / LMHead + Zero-Dispatch EP2 MoE，当前默认实现）**：
  1. **保留完整 Expert 矩阵**：EP2 保持每个 routed expert 为完整的 `[512, 2048]` 矩阵；两卡在进入 MoE 前激活一致，无需 all-to-all dispatch。
  2. **Attention 权重与状态减半**：30 层 GDN（`16K / 32V -> 8K / 16V`）和 10+1 层 Full Attention（`16Q / 2KV -> 8Q / 1KV`）可整除 TP2，使每卡权重读取量、30 层 GDN state（`60 MB -> 30 MB/slot`）及 11 层 INT8 KV cache（`~5.94 KiB/token`）均减半。
  3. **通信开销可控**：每层 attention 末尾增加 1 次 `4 KB ~ 32 KB`（`T × H × 2B`）的小消息 all-reduce；当该小包 all-reduce 延迟低于减少的固定权重访存时间时，Plan-B 在延迟与上下文容量两方面均优于 Plan-A。

---

## 3. Host RAM PLE 与 `embed_tokens` 异步流水

`layers.1.ple` 位于 Layer 1（第 2 层），其 2-gram / 3-gram 查表（16 heads × 128 B FP8 = `2 KB/token`）仅依赖输入 token 窗口 `(t-2, t-1, t)`：
- **Host RAM 常驻**：20.48 GB PLE 表与 1.02 GB `embed_tokens` 通过 `SafetensorsArchive` `mmap` 驻留主机内存，单步 decode 仅传输数 KB 数据至 GPU。
- **与 Layer 0 重叠**：入口处异步执行 CPU 查表与 H2D 拷贝，在 GPU 计算 Layer 0 期间完成数据准备。
- **Page Cache 控制**：GPU 权重加载完毕后调用 `advise_dontneed_except({"ple_embedding", "embed_tokens"})` 释放已拷贝至显存的权重页缓存，再以多线程 `prefault_tables(8)` 预热 21.5 GB Host 表，避免运行期出现磁盘缺页。

---

## 4. 混合状态管理与双层 Prefix Cache

每条活跃序列维护三类状态：
1. **11 层 Full Attention INT8 Paged KV + Sparse Indexer**（10 层主模型 + 1 层 MTP，`BLOCK_SIZE = 16`）：包含 INT8 `k_cache/v_cache`、per-token scales、每 4-token 压缩的 `k_comp_i8/scale` 以及尾部 `k_raw_ring / k_pos_ring`。TP2 下每槽每页占用 `97,328 B`（`5.94 KiB/token`）；MTP 回滚为 O(1) 长度截断。
2. **30 层 GDN 卷积与 Layer 1 PLE 卷积状态**：因果深度卷积状态体量较小，verify 窗口保存连续输入并按接受步数 `n_accept` 滑动更新。
3. **30 层 GDN 递推状态（TP2 下 `16 × 128 × 128 FP32 = 1 MiB/L`，30 层共 `30 MiB/slot`）**：
   - 采用 **Read-Only Verify + Fast Commit**：verify 阶段只读稳定状态 $S_t$ 推进 $W = K+1$ 步产出输出，将中间 $(q, k, v, \alpha, \beta)$ 与 `qkv_raw` 暂存于 per-slot verify buffer；rejection sampling 确定接受长度 $n_{\text{accept}} \in [1, W]$ 后，由 batched Fast Commit 核按 `n_accept` 步提交卷积与状态矩阵 $S$，避免为每条序列维护 $K$ 份 30 MiB 状态副本。

### 4.1 统一物理页池与双层零拷贝 Prefix Cache（`packages/models/qwen4_moe/src/prefix_cache.cu`）
所有活跃槽位与 GPU prefix cache 共享同一块物理 16-token KV 页池（包含 11 层 `k_cache/v_cache`、`k_scales/v_scales` 以及 `k_comp_i8/k_comp_scale`），每个槽位持有独立的固定地址设备端页表 `d_page_table`：
- **零拷贝物理页共享（Tier-1 GPU）**：
  - 任意长度 $L$ 的断点包含 $\lfloor(L-1)/16\rfloor$ 个完全填满的不可变物理页（10 层主模型与 1 层 MTP 均已写满），按 `链式 token 哈希 + PrefixImageSig(image_hash, offset, num_tokens)` 原地建立索引并维护 `active_ref` 引用计数，保存与 GPU 命中均无 D2D KV 拷贝。
  - 请求结束释放槽位后，满页转为 `active_ref == 0` 滞留显存等待跨请求/跨槽位零拷贝复用；当活跃请求需要新物理页时，按 LRU 自动回收（若配置了 Tier-2 Host 池则先批量 D2H 溢出）。
  - **断点状态快照池**：仅保留少量热槽（默认最多 8 槽，每槽约 `30.86 MiB/GPU`），存储 30 层 GDN 状态/卷积、PLE 卷积、`last_hc`、最多 3 行环表尾行以及 **1 个非对齐边界尾页**；命中恢复时为该尾页分配 1 个私有 COW 物理页并清零未写入的 `k_comp_scale` 子块，保证任意非 16/4 对齐长度的比特级恢复与写时隔离。
- **Tier-2 Mapped Pinned Host RAM 池（异步双流写回 + 逐层预取 + UVA 映射）**：
  - 启动期按 `--host-kv-cache-size` 一次性 `cudaHostAlloc(..., cudaHostAllocMapped)` 预分配，采用 **layer-major（`[layer][host_page]`）** 布局，运行期不动态分配。
  - **Proactive 异步 D2H 写回**：`commit_save()` 在每卡独立的低优先级 `d2h_stream` 上，通过 `cudaStreamWaitEvent` 等待 `save_rank` 后异步写回新满页与 GDN 快照副本；连续主机页段（`>= 16` 页）走 Hardware Copy Engine DMA（单层 `2.22 MiB` staging），零散页走 8-CTA SM-UVA 零中转核函数，且通过 16 槽 epoch event ring 保护页面不被提前覆盖。后续显存淘汰命中已写回页与快照时可 O(1) 零拷贝回收。
  - **逐层交错异步 H2D 预取**：命中 Tier-2 Host 前缀时，`restore_rank_async()` 在每卡独立的高优先级 `h2d_stream` 上按前向执行序交错传输 `Meta+尾页 (~275 KiB) -> GDN 0..2 -> FullAttn 0 -> GDN 3..5 -> FullAttn 1 -> ... -> MTP`，每层记录独立 `cudaEvent_t` 供计算流通过 `cudaStreamWaitEvent` 同步，将绝大部分 H2D 传输掩盖在每 3 层 GDN + MoE 计算周期内。
  - **稀疏冷页 UVA 融合计算接口**：`host_kv_uva_layer_ptr()` 直接暴露 layer-major UVA 设备地址，配合 `PagedInt8KvCache` 负页号编码，可在稀疏注意力核内直接零拷贝读取 Host 冷页参与计算。

---

## 5. 双阶段 KV Pool 内存模型与 Qwen4 CLI 选项

`Qwen4DualGpuEngine::init()` 与 `Qwen4ModelCodec.estimate_memory_plan()`（供 `edgeng inspect` 使用）共享同一套统一物理页池内存模型：
- **Phase 1 固定占用**：TP2 权重 Arena 默认 `10.75 GiB/GPU`（单卡 `21.5 GiB`）、fixed scratch `384 MiB/GPU`、GPU 0 ViT 约 `0.89 GiB`、CUDA Graph/运行期余量（`512 MiB` 开启 Graph / `192 MiB` 关闭）。
- **Phase 2 统一物理 KV 池分配**：
  - 每活跃槽固定状态（30 层 GDN + verify buffer + PLE/HC + indexer ring + 1M 页表 `256 KiB`）：约 `38.6 MiB/slot`；
  - 少量 GPU GDN 快照预留（开启 prefix cache 时默认最多 8 槽 ≈ `247 MiB/GPU`，加 64 页 Host 交互 staging 缓冲 `~6 MiB`）；
  - **剩余全部 GPU 显存**一次性预分配为统一物理 16-token KV 页池（单页 11 层共 `97,328 B/GPU` = `5.94 KiB/token`），供所有并发槽位与 GPU prefix cache 动态共享；
  - `--max-seq-len auto`（`0`）时，直接按统一物理页池总页数推导 `effective_max_seq_len`（向下对齐 256 tokens，上限为模型原生 `max_position_embeddings = 1,048,576`），因此单请求上下文上限几乎不受 `max_batch_size` 与 prefix cache 影响（`B=1` 与 `B=4` 仅相差 3 份 GDN 固定状态约 `116 MiB`）；
  - Tier-2 Host 池在 `--host-kv-cache-size auto` 下读取 `/proc/meminfo MemAvailable`，扣留 `30 GiB`（22 GiB Host PLE/embed + 8 GiB OS 余量）后取余量的 25%（默认上限 `8 GiB`，显式传参可超过该上限），在各 rank 均分并按约 25% 快照 / 75% Host KV 页预分配。

### Qwen4 专属 CLI 选项（由 `Qwen4ModelCodec` 注册）
| CLI 参数 | 对应 `model_options` 键 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `--qwen4-no-prefault` | `prefault_host_tables=false` | `true` | 跳过启动期 prefault 20.5 GiB Host PLE 表 |
| `--qwen4-fp32-gdn-verify` | `force_fp32_gdn_verify=true` | `false` | MTP verify 阶段使用 FP32 GDN 递推 |
| `--qwen4-force-host-shm` | `force_host_shm=true` | `false` | 强制使用 host-mapped SHM 通信路径 |
| `--qwen4-mtp-pos-offset N` | `mtp_pos_offset` | `0` | 设置 MTP 层的 RoPE 位置偏移 |
| `--qwen4-gpu-snapshots N` | `gpu_snapshots` | `0` (auto) | 覆盖 GPU prefix GDN 快照槽数量（默认自动上限 8） |

---

## 6. MTP × EP2 特性与自适应 `K(B)` 策略

1. **固定权重均摊**：NVFP4 routed experts 单个约 `1.77 MB`，单 token 仅激活 8 个专家，占单步访存比例较低；大部分带宽消耗为与 token 数无关的非专家权重和状态，因此多步 MTP 验证能够有效均摊固定读量。
2. **EP2 负载随窗口趋于均衡**：$K=0$ 时单层仅 8 个专家分配给 2 卡，随机偏斜较明显；验证窗口 $W \ge 4$ 时去重激活专家增至约 25–45 个，双卡负载方差显著下降。
3. **Draft LM Head 轻量化**：1 层 MTP 主体读取量远小于 248K 全词表 `lm_head`；在 draft 阶段使用低比特 `lm_head`（如 INT4-G64）降低单步 draft 开销，主模型 verify 仍使用全词表执行 rejection sampling，保持输出分布无损。
4. **自适应批大小推测深度 $K(B)$**：`B=1` 使用较高 $K$（`K <= 3..7`）降低单流 TPOT；并发增大时有效 token 数 $T = B(K+1)$ 上升，按实测拐点收敛至 `B=2 -> K=2`、`B>=3 -> K=1`。

---

## 7. 算子归属边界与 `src/arch/<sm>` 分层

遵循 [docs/architecture.md](../architecture.md) §2.1 的内聚单包与格式无关抽象原则，`qwen4_moe` 涉及的算子按以下四层边界清晰划分，避免将 `sm_86` 专属的 INT8 路径或 NVFP4 软件解包耦合到模型主干与通用接口中：

| 归属层 | 包含的 Qwen4 相关算子 / 组件 | 架构与格式边界 |
| :--- | :--- | :--- |
| **`packages/kernels/`**（`include/` 能力基类 + `src/{common,arch/<sm>}/`） | 1. **核心量化线性与归一化（`LinearOpsBase<TraitsT>`）**（`Sm86KernelBackend` 为 W8A8 INT8，规划 `Sm89` 为 W8A8 FP8、`Sm120` 为 FP8/NVFP4）<br>2. **NVFP4 MoE 与 Router（`Nvfp4MoeOpsBase<TraitsT>`）**（`sm86` 使用 `src/arch/sm86/` 内置 bit-exact FP4→INT8 软件解包；`sm120` 直接走硬件 NVFP4 Tensor Core，无需软件 LUT）<br>3. **GDN（`GdnOpsBase<TraitsT>`）**（输出强类型 `TraitsT::QuantAct`）<br>4. **跨 SM 通用采样（`sampling.h` / `src/common/sampling.cu`）**（纯 BF16/FP32 `tp2_local_topk` 与 `tp2_merge_and_mtp_sample` 自由函数） | `qwen4_moe/src/` 仅通过模板参数 `KernelsT`（具体 `final` 后端对象）调用，编译期完全去虚化（零虚表、零函数指针、零 `void*` 擦除）；`arch_name()` / `sm_arch()` 直接由基类 `static constexpr` 从 `TraitsT` 导出 |
| **`packages/models/qwen4_moe/src/arch/<sm>/`**（模型专属 SM `final` 后端，继承 `Qwen4BackendBase`） | 1. **Qwen4 4-Stream 量化 mHC / GatedResidual 融合家族**（含 `shortk_silu_linear`，纯 BF16 `mhc_pre_mix`/`mhc_post_inject` 已抽离至通用 `qwen4_ops.cu`）<br>2. **Draft LMHead**（`Sm86Qwen4Backend` 为 INT4-G64 `mma.m16n8k32.u8.s8` 专化核）<br>3. **QSA Sparse Attn + 4-Token Indexer**（`Qwen4Traits::PagedKvCache` 按 SM 强类型定义，`sm86` 为 INT8 KV）<br>4. **DFlash2 量化与 Tensor-Core 核**（`dflash2_rmsnorm`、`dflash2_swiglu`、`dflash2_grouped_conv`、`dflash2_sliding_attn`）<br>5. **量化相关模型融合核**（SharedMLP SwiGLU+Quant、MTP InputFuse/Experts） | 允许针对特定 SM（`sm86` / `sm89` / `sm120`）使用激进融合、内联 PTX 与特化 SMEM 瓦片；CMake 内部对各 `src/arch/<sm>/` 独立过滤 `CUDA_ARCHITECTURES` |
| **`packages/models/qwen4_moe/src/`**（模型通用层） | 模板化编排引擎（`Qwen4EngineImpl<KernelsT, Qwen4T>`、`config`、`parallel_plan`、`weight_loader`、`forward_layers`、`prefill`、`decode_step`、`prefix_cache`、`ple_host_table`、`dflash2`）与全部纯 BF16/FP32/索引核（`qwen4_ops.cu`：`init_hc`、`mhc_pre_mix`/`post_inject`、PLE Dilated Conv、UVA Draft Prep、Select/Pack Row 及 6 个纯 BF16 DFlash2 辅助核）；27L ViT 直接共用 `packages/models/qwen3_5/src/vision_encoder.cu`（由统一 `packages/models/CMakeLists.txt` 自动去重编入 `edgeng_models`，见 [qwen3_5/architecture.md](../qwen3_5/architecture.md) §7） | 仅在 `Qwen4DualGpuEngine::init()` 入口通过 `dispatch_device_qwen4_arch` 派发一次构造具体 `Qwen4EngineImpl`；严禁在通用层硬编码 `Sm86`、特定 SM PTX 或 `int8_t` 线性权重与激活；与 `qwen3_5` 保持单向无环共享（单模型编译不触发 `qwen3_5` LLM 构建，双模型同编零重复符号） |
| **`packages/comm/`**（通信层） | `ICommunicator::all_gather_small()` 统一承载 TP2 `LocalTopKPacket` 跨卡交换 | 消除模型层私有 `st.release.sys` / `ld.acquire.sys` 同步代码 |
