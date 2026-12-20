# Runtime、20GB 精确显存规划与混合状态池详细设计

本文档完全基于 **`Qwen4-35B-A3B-NVFP4` 真实权重维度** 与本机 **`2 × RTX 3080 20GB + 62 GiB Host RAM`**，精确定义显存切分账本、Host PLE 异步查表流水线、30 层 GDN Linear State 的 MTP 低显存回滚方案、Sparse Indexer KV 池以及 CUDA Graph 执行机制。

---

## 1. 精确显存与主机内存账本（基于实测 Safetensors 字节数）

### 1.1 Host RAM 常驻区（本机 62 GiB 可用，极度宽裕）
| 常驻数据 | 精确大小 | 放置方式 | 每步运行时流量（极小） |
| :--- | :--- | :--- | :--- |
| **PLE N-gram 表** (`layers.1.ple.ple_embedding.shard_0..127`) | **20.48 GB** (FP8 E4M3) | `mmap` + `madvise(MADV_WILLNEED)` / 锁页可选 | 每 Token 查 16 头 × 128B = **2.0 KB/token** |
| **`embed_tokens.weight`** (`[248320, 2048]` BF16) | **1.02 GB** | Host Pinned RAM | 每 Token 查 1 行 = **4.0 KB/token** |
| **Host Comm / Result RingBuffer & VisualEmbedCache** | **0.20 GB** | `cudaHostAllocMapped` + LRU (最近 32 张图编码缓存) | 多轮复用同一截图免跑 ViT |
| **Tier-1 KV & GDN Offload Pool** | **16.0 ~ 24.0 GB** | Host Pinned RAM Pool（异步 DMA 换入/换出） | INT8 KV 下可缓存 **~1.35M~2.0M Tokens** + 数十份 GDN 快照 |
| **总 Host RAM 占用** | **~37.7 ~ 45.7 GB / 62 GB** | 充分利用 62 GiB 主机内存红利 | — |

> **为什么把 `embed_tokens` (1.02 GB) 也放 Host RAM 查表？**
> Decode + MTP 一次只查 $1 \sim 8$ 个 Token（共 4~32 KB，PCIe 传输 <2 $\mu s$！），却为每张 RTX 3080 **额外省下整整 1.02 GB 显存**（可多存 **~45,000 tokens** 的 KV Cache 或 **16 条** GDN 并发状态！）。Prefill 512 tokens 也只需拷贝 2 MB（耗时 ~0.1 ms，完全可忽略）。

### 1.2 单卡 RTX 3080 20.00 GB（20,480 MiB）精确显存预算

| 显存分区 | 精确组成 | 每卡精确占用 | 说明 |
| :--- | :--- | :--- | :--- |
| **1. CUDA Context & Driver** | CUDA 13.5 Runtime + cuBLASLt + Graph | **0.50 GB** | 实测基线预留 |
| **2. Routed Experts (EP=2, NVFP4)** | 40 层 × 128 Experts/卡（`U8` 8.05G + `F8` scale 1.01G） | **9.06 GB** | 完整 `512 × 2048` 形状，按 `sm_86` 重排 |
| **3. MTP Experts (EP=2, BF16)** | 1 层 × 128 Experts/卡（`gate_up` + `down`） | **0.81 GB** | 保留原 BF16 保证高 Draft 接受率 |
| **4. Replicated Non-Experts (BF16)** | 30L GDN (`2.02G`) + 10L Full Attn (`0.57G`) + mHC (`0.69G`) + Shared (`0.25G`) + Router/Other (`0.08G`) + PLE Conv/Proj (`0.04G`) + MTP Non-Exp (`0.11G`) | **3.76 GB** | 双卡复制，消灭 Attention 通信与 EP Dispatch |
| **5. `lm_head` (TP=2, BF16)** | `[124160, 2048]` BF16（每卡一半词表） | **0.51 GB** | Draft 阶段复用重排后的前 16K 行/卡（**0 额外显存**！） |
| **6. Vision Encoder (PP=2, BF16)** | 27L ViT + 2×2 Merger（GPU0: `0..13`; GPU1: `14..26`+Merger） | **0.45 GB** | 双卡严格对称，编一张 1080p 图仅 ~15~25 ms |
| **— 静态权重小计 —** | — | **14.59 GB** | — |
| **7. Static Activation & MoE Arena** | Chunked Prefill (512 tok) + ViT Scratch + mHC `8192` 流 + MoE Split-K + Graph Meta | **0.90 GB** | 启动一次性分配（ViT 与 LLM Prefill 分时复用同一 Scratch Arena，0 额外占用） |
| **8. Zero-NCCL Comm Buffer** | 对称 Ping-Pong P2P / SHM 缓冲 | **0.06 GB** | 覆盖最大 Prefill 切块、ViT PP2 接力与 Decode 小包 |
| **9. 30L GDN + PLE Conv State Pool** | 16 并发槽位 × 61.5 MB/seq（30L FP32 GDN + Conv1d + PLE Conv1d） | **0.98 GB** | 消费级单机 16 并发绰绰有余（Claude Code 通常 1~4 并发） |
| **10. 11L Full Attn + Indexer KV Pool** | 剩余全部显存（**INT8 KV 仅 `11.8 KB/token`**；BF16 为 `23.2 KB/token`） | **~2.97 GB** *(若启用 On-the-Fly INT8 Linear 可扩至 **~5.3 GB**)* | **INT8 KV 下单卡常驻 ~250K Tokens（启用 INT8 Linear 后达 ~450K Tokens）！** 配合 Tier-1 Offload 支撑 **1M 原生上下文** |
| **总计** | — | **20.00 GB** | 100% 确定性静态切分，永不 OOM |

---

## 2. Host PLE N-gram & `embed_tokens` 异步查表与 Layer 0 Overlap 流水线

`layers.1.ple` 位于 **Layer 1**（第 2 层），且 N-gram 查表仅依赖于当前输入 Token 序列的 $(t-2, t-1, t)$ 窗口，**在进入 Layer 0 之前输入 Token ID 就已 100% 确定！**

### 2.1 PLE 查表与计算 Overlap 时序
```text
Time --->
CPU Helper Thread (pinned to NUMA 0):
  [Lookup embed_tokens (4KB/tok)] -> [H2D Embed]
  [Hash 2-gram & 3-gram (16 heads) -> Gather 2KB/tok from 20.5GB RAM -> H2D PLE Buffer]
                                                                              | (已到达 GPU!)
GPU0 & GPU1 compute_stream:                                                   v
  [Wait Embed] -> [mHC Init] -> [Layer 0: Linear Attn + EP2 MoE (~120 us)] -> [Layer 1: PLE Gate/Conv1d -> ...]
```
- **精确延迟分析**：
  - 查 1 个 Token 的 16 个 N-gram 头 = 16 次随机主存读（~16 × 80 ns ≈ **1.3 $\mu s$**，多线程可并发查多 Token）。
  - H2D 传输 2 KB（$K=5$ 验证 6 tokens 也仅 12 KB）经 PCIe Gen4 仅需 **~1~2 $\mu s$**。
  - 而 GPU 跑完 Layer 0（Linear Attention + EP2 MoE + AllReduce）需要 **~100~200 $\mu s$**！
  - **结论**：通过独立的 `ple_h2d_stream` + `cudaEventRecord(ple_ready)` + Layer 1 入口 `cudaStreamWaitEvent(compute_stream, ple_ready)`，**20.48 GB PLE N-gram 表的 CPU 查表与传输被 Layer 0 100% 零成本隐藏！**
- **关键细节**：`layers.1.ple.ple_embedding.ngram_embedding` 存储的是 FP8 E4M3，H2D 直接传 2 KB 原始 `uint8_t` 字节流，在 GPU 上进 `ple.conv1d` / `ple.key_proj` 前用 3 条指令乘 `weight_scale` 转为 BF16，进一步把 PCIe 拷贝量再减半！

---

## 3. UnifiedStatePool：30 层 GDN State (61.5 MB/seq) 的 MTP 回滚难题与破局

通过真实配置核查，每条序列的状态由 **三部分** 组成：
1. **11 层 Full Attention INT8 Paged KV + Indexer Compressed K**（10 层主模型 + 1 层 MTP）：
   - **INT8 KV Cache 物理格式（默认开启，可切换 BF16 对照）**：
     - Key Cache：每 `BLOCK_SIZE=16` 页按 Head 维做 **Per-Token（或 Per-Page-Channel）对称 INT8**（`2 kv_heads × 256 dim × 1B = 512 B/tok` + FP16 Scales `~32 B/tok`）；
     - Value Cache：按 Token 对称 INT8（`512 B/tok` + FP16 Scales `~16 B/tok`）；
     - Indexer 压缩 K：`compress_ratio = 4`，每 4 tokens 存 `1 × 128 × 1B (INT8)` $\Rightarrow$ 均摊 **`32 B/layer/tok`**（**永远常驻 GPU VRAM，512K 上下文 10 层也仅占 160 MB！**）。
     - **11 层总计仅 `~11.8 KB / token`**（对比 BF16 23.2 KB 显存与带宽双双腰斩！），采用 `BLOCK_SIZE = 16` Paged Pool + **Radix Prefix Tree**。
   - **MTP 回滚**：直接将逻辑长度从 `seq_len + K + 1` 截断回 `seq_len + L_acc`，跨页时释放尾部 1 个 Block，**O(1) 零开销**。
2. **Layer 1 PLE `conv1d` 状态** + **30 层 GDN `conv1d` 状态**：
   - 都是 `kernel_size = 4` 的因果深度卷积，只需保存最近 3 个 Token 的输入：`31 × 8192 × 3 × 2B = 1.52 MB / seq`。
   - **MTP 回滚**：极小，直接为验证窗口保存 `3 + K_max` 个连续输入槽位（仅多占几百 KB），验证后直接把偏移滑到 `L_acc` 即可！
3. **30 层 GDN Linear Attention 递推状态矩阵 $S \in \mathbb{R}^{32 \times 128 \times 128}$ (FP32)**：
   - **单层 2.0 MB，30 层合计 60.0 MB / seq！**
   - **核心难题**：如果为了支持 $K=6$ 的 MTP 回滚而把每步中间状态 $S_{t+1} \dots S_{t+7}$ 全存下来，单条序列要吃掉 **420 MB** 显存，且 Verify 阶段写回 7 份 60MB 状态会多出 **420 MB 无谓写带宽（耗 0.65 ms）**！
   - **EdgeNG P0 精妙解法（双模式自适应：Read-Only Verify + Fast Commit vs Low-Batch Snapshot）**：
     - **方案 A（推荐主力 — Zero-Extra-Memory Two-Phase Commit）**：
       1. **Verify 阶段（Read-Only on $S_t$）**：GDN Verify Kernel 读取稳定状态 $S_t$ 到 Shared Memory/寄存器，在片上顺次推进 $K+1$ 步产出各步输出 $O_{t+1} \dots O_{t+K+1}$，**但不覆盖写回 $S_t$**（或者只把 $S_{t+1}$ 覆盖写回，因为第 1 个 Token 必定被接受！），同时把 $K+1$ 个 Token 极轻量的 $(q, k, v, \alpha, \beta)$ 向量留在 Static Scratchpad（30 层 × 6 tok × ~16KB ≈ **仅 2.9 MB**！）。
       2. **Rejection Sampling** 立即得出真实接受长度 $L_{\text{acc}} \in [1, K+1]$。
       3. **State Commit 阶段**：若 $L_{\text{acc}} > 1$，启动一个极简 `GdnStateAdvanceKernel`（仅做 $L_{\text{acc}} - 1$ 步低秩外积更新 $S \leftarrow \alpha S + \beta k^\top(v - S^\top k)$，**无任何矩阵投影、无 MoE、无通信**！）。
       4. **算一笔时间账**：30 层读写 60 MB State 在 3080 (660 GB/s) 上只需 **`~180 μs`**（双卡并行），却省掉了 **360 MB/seq 的显存占用** 与 **Verify 阶段 420 MB 的写带宽**！
     - **方案 B（$B=1$ 极致单流延迟模式 — 仅占 360 MB 显存换回滚零重算）**：
       - 当只有 1 条活跃请求（如个人使用 Claude Code）且显存有余时，可开启 `single_seq_spec_cache`：30 层只为这 1 条活跃序列预留 $K_{\max}$ 份 Speculative State Slot（360 MB），Verify 时直接片上每步异步写出，接受后 **O(1) 指针切换，0 $\mu s$ Commit 延迟**！
       - **在 Phase 2 实测对比方案 A 与方案 B 的真实端到端耗时！**

### 3.1 多模态 Radix Prefix Cache、VisualEmbedCache 与 3D MRoPE 协同
1. **多模态防碰撞 Radix BlockKey**：
   - 图像在 `prompt_ids` 中均占位为 `248056 (<|image_pad|>)`。Radix Tree 构造 16-token 页的 `BlockKey` 时，若页内包含 `<|image_pad|>`，必须将该图像对应的 **`image_hash` + `patch_local_offset`** 混入哈希键——既杜绝不同图片错误命中同一 KV 页，又保证 Claude Code 贴图后连续多轮追问 **100% 命中该图的 KV Prefix + GDN Snapshot**！
2. **VisualEmbedCache（Host RAM LRU）**：
   - 对每张已完成 ViT 编码的图像，按 `image_hash` 将其 `[N_vis, 2048]` BF16 嵌入（单张 1080p 图仅 ~4~6 MB）缓存在主机内存 LRU 中（容量 32 张图 ≈ 150 MB）。即使前缀变化导致 KV 未命中，同一张图再次 Prefill 时也无需重跑 ViT！
3. **3D MRoPE 对 Decode/MTP CUDA Graph 零开销**：
   - Prefill 阶段按 `mrope_section = [11, 11, 10]` 为文本位生成 `(p, p, p)`、为图像位生成 2D 网格坐标 `(t_base, h_base + r, w_base + c)`，并计算该序列的标量偏移 `mrope_position_delta = max_pos + 1 - prompt_len`。
   - **进入 Decode 与 MTP 阶段后**：所有新生成文本 Token 的 3 个坐标恒相等且为 `logical_pos + mrope_position_delta`（退化为标准 1D 偏移），**完全不增加 Decode/MTP CUDA Graph 的任何额外内存或分支开销**！

### 3.2 Radix Prefix Cache 与 GDN 混合状态的协同语义（Breakpoint Snapshot）
注意：Full Attention 的 KV Cache 天然可以按 16-token Block 共享任意前缀，但 **GDN Linear Attention 的 60 MB State 是压缩历史矩阵，无法从中间 Block 拼接，只能在前缀匹配断点处保存完整 Snapshot！**
- **面向 Claude Code 的神级工程优化（Breakpoint State Caching）**：
  - Claude Code 的长前缀（`System Prompt + 30 个 Tool Schema`，通常 8K~20K tokens）在连续几十轮对话中完全不变，只是每次末尾追加新对话！
  - 在 `RadixPrefixTree` 中识别 **Anthropic `cache_control` 断点** 或 **高频热点前缀节点**，为最多 `N_snap`（例如 4~8 个）热点前缀节点额外缓存一份 **GDN 60MB State Snapshot**（放 Host RAM 或空闲 GPU 显存！Host RAM 62GB 放 100 份前缀快照才 6 GB，命中时 H2D 拷贝 60MB 仅需 **~2.5 ms**，却省掉了 **20,000 Token 的全量 Prefill（省 1.5~3 秒！）**）。
  - **这是针对 Qwen4 混合线性注意力 + Claude Code 的绝杀特性！**

### 3.3 Tiered KV & GDN State Offloading（面向 256K~1M 上下文与多会话切换）

为了把 Qwen4 原生 `1M` 上下文窗口和 Claude Code 多仓库/多会话 Prefix 缓存真正用起来，`packages/core/include/edgeng/memory/offload_manager.h` 实现三级分层存储与 **Sparse Indexer 驱动的零停顿预取**：

```text
Tier 0: GPU VRAM (~3.0 ~ 5.3 GB/GPU)
  - 活跃序列工作集 + 最近滑动窗口页 + 热点前缀页
  - Indexer Compressed K (永远常驻 VRAM! 512K 上下文仅 160 MB)
        ▲  (独立 h2d_prefetch_stream / d2h_evict_stream 异步 DMA，与计算流并行)
        ▼
Tier 1: Host Pinned RAM (16 ~ 24 GiB, 零拷贝 DMA)
  - 冷 KV 页池 (INT8 KV 下 16 GiB 可装 ~1.35M Tokens!)
  - 多会话 GDN 60MB Breakpoint Snapshots (100 份仅占 6 GB)
        ▲  (可选后台异步落盘，跨进程重启保留仓库级 System/Repo Prefix)
        ▼
Tier 2: Local NVMe SSD (可选持久化 Radix Prefix Store)
```

**两大 Offloading 工作模式**：
1. **跨会话 / 前缀缓存卸载（Prefix Eviction -> Tier 1）**：
   - 当 GPU Radix Tree 淘汰 `ref_count == 0` 的冷前缀页时，不直接丢弃，而是异步通过 `d2h_evict_stream` 写回 Tier 1 Host Pinned RAM，并把 Radix 节点的物理定位改为 `Loc::HOST_PINNED(host_block_id)`。
   - 下次切换回旧代码库会话命中该前缀时，直接按页批量 H2D 恢复（例如 32K INT8 KV 仅 380 MB + 60 MB GDN Snapshot $\Rightarrow$ 经 PCIe Gen4 仅需 **~20 ms**，相比重算 32K Prefill 提速 **>100x**！）。
2. **单会话超长上下文按需换入（Sparse Indexer 驱动的跨层预取 — Zero-Stall 512K~1M Context!）**：
   - **Qwen4 架构红利**：全模型仅第 `3, 7, 11, ..., 39` 层是 Full Attention（中间隔着整整 **3 层 Linear Attention**，耗时 ~300~500 $\mu s$！），且每层只选 Top-2048 tokens（128 个 16-token 页）参与计算！
   - 当单个超长请求（如 512K tokens）的冷 KV 页溢出到 Tier 1 Host RAM 时：
     - **Indexer Compressed K 始终常驻 GPU**，算出 Top-2048 选中的 128 个 KV 页索引（每层冷缺失通常仅 10~40 页 = **160 KB ~ 640 KB**！）。
     - 经 PCIe Gen4 H2D 换入 640 KB 仅需 **~30 $\mu s$**！
     - 通过在 GPU 保留专用 **Staging KV Cache Ring（仅 64 MB）**，遇到缺失页时通过 `h2d_prefetch_stream` 异步换入（且可利用预判/多流与 Linear Attention 层的 300~500 $\mu s$ 计算重叠），实现 **超长上下文溢出至主机内存仍几乎零降速！**

---

## 4. `1-Master + 2-Worker` 并发执行与 CUDA 13.5 全图化设计

### 4.1 线程与流拓扑
- **Master Thread**：负责 `SpeculativeScheduler`、Radix/GDN Snapshot 命中、PLE CPU 异步查表调度、与 `nanobind` `EventRing + eventfd` 通信。
- **Worker 0 (GPU 0) & Worker 1 (GPU 1)**：各自绑定同一 NUMA 0 核心，持有：
  - `compute_stream`：主计算 + EP2 AllReduce + CUDA Graph Replay。
  - `h2d_stream`：异步传输 `embed_tokens`、PLE N-gram 查表结果、GDN Snapshot 恢复（与计算流通过 `cudaEvent` 精准对齐）。

### 4.2 Whole-Step CUDA Graph 攻克 4 个动态点
1. **Zero-Dispatch EP2 动态专家负载进 Graph**：
   - 每层 `FusedRouterAndLocalPermuteKernel` 在 GPU 内部筛选属于本卡的专家（GPU0 滤 `e < 128`，GPU1 滤 `e >= 128`），在固定地址写出本地任务表 `local_tasks[]` 和 `total_local_tiles`。
   - `PersistentSplitK_NVFP4_MoE` 以**静态固定 Grid（`136 Blocks`）**启动，循环原子抢占本地任务包——哪怕本卡该层恰好分到 0 个任务也能瞬间空返，100% 静态图安全！
2. **Zero-NCCL AllReduce 进 Graph**：
   - 使用固定地址的 Device 单调计数器 `d_comm_seq`，每次 Replay 自动递增 + Ping-Pong 双槽，永不死锁。
3. **CUDA 13.5 `WHILE` Conditional Graph 驱动 MTP 自回归 Draft Loop**：
   - 将 `MTP Rollout (1..K_max 步)` 封装进单个 **`cudaGraphCondTypeWhile`** 节点：
     - 每步：`Embed(draft_tok) -> MTP Full Attn (Sparse Indexer) -> EP2 BF16 MoE -> AllReduce -> TP2 Trimmed LM Head -> Argmax/Sample -> Confidence Check`。
     - 若达到目标步数 $K^*$ 或 $\max p_j < \tau_{\text{stop}}$，在 Device 端调用 `cudaGraphSetConditional(handle, 0)` 立即退出循环，无缝衔接主模型 Verify，**全程 0 CPU 介入**！
4. **Chunked Prefill 与 Decode/Verify 分离**：
   - Prefill 阶段（大矩阵 Compute-Bound，单层毫秒级，Launch 开销占比 <1%）直接走 Eager Dispatch，支持任意长度 Chunk；
   - Decode + MTP Verify（极低延迟敏感）100% 走 Bucketed Whole-Step CUDA Graph（按 `B ∈ {1, 2, 4, 8, 16}` 预捕获 5 张主图 + 对应 MTP Conditional 图）。
