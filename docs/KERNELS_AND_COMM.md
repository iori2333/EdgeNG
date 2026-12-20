# `sm_86` INT8 Tensor Core 统一算子底座与 Zero-Dispatch EP2 通信设计

本文档完全针对 **`2 × RTX 3080 20GB (sm_86, 68 SMs, 5MB L2, PHB)`** 与 **`Qwen4-35B-A3B-NVFP4`** 真实张量尺寸，深度挖掘 **`sm_86` INT8 Tensor Core（238 TOPS，4x BF16 F32acc 算力）** 对 **NVFP4 MoE、BF16 Linear 层、INT8 KV Attention** 的三位一体加速，并定义 **计算-通信重叠的 Zero-Dispatch EP2 通信协议**。

---

## 1. `sm_86` INT8 Tensor Core 统一加速原理（三位一体）

RTX 3080 (`sm_86`, GA102) 的算力金字塔呈现极度悬殊的剪刀差：
- `BF16 TC (F32 acc)`: **~59.5 TFLOPS**
- `FP16 TC (F16 acc)`: **~119 TFLOPS**
- **`INT8 TC (INT32 acc)`**: **~238 TOPS（4x BF16 F32acc，且 INT32 累加精确无舍入误差！）**

EdgeNG 在 `packages/kernels/sm86/` 中围绕 **INT8 Tensor Core** 统一加速三大主力负载（无需任何外部 INT8 Checkpoint，全部基于原生 `Qwen4-35B-A3B-NVFP4` 权重）：

### 1.1 路径一：`NVFP4 -> Bit-Exact INT8`（W4A8 INT8 TC，零权重转换误差！）
**核心数学性质**：FP4 E2M1 的全部 16 个离散值乘以 $2$ 后**全部为精确小整数**：
$$2 \times \text{FP4\_E2M1} \in \{0, \pm 1, \pm 2, \pm 3, \pm 4, \pm 6, \pm 8, \pm 12\} \subset [-12, +12] \subset \mathbf{INT8\ [-128, +127]}$$
因此，NVFP4 权重在寄存器内反量化为 `int8_t` 是 **100% Bit-Exact 零误差映射**，且相比解包为 `half2/bf162` 具有三大红利：**寄存器占用直接减半**、**激活带宽直接减半（BF16 -> INT8）**、**直接吃进 `sm_86` 2x~4x INT8 Tensor Core**！

针对 NVFP4 的 `Block-16 FP8 E4M3 Scale` 对齐，设计两条 PTX 路径供 Phase 1 `ncu` 实测择优（并保留 `W4A16` 作为基线对照）：
1. **零误差精确对齐路径（`mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32`）**：
   - `K = 16` 与 NVFP4 `group_size = 16` **100% 严丝合缝**！
   - 解包 4 个 FP4 -> 1 个 `int32_t`（4×`int8_t`）只需极短位运算/`prmt` 指令；
   - 执行 `mma.m16n8k16.s32.s8.s8.s32` 得出该 Block-16 的精确整数部分和 `c_s32`，随即在寄存器累加：`acc_f32 += __int2float_rn(c_s32) * (S_blk_fp8 * S_act * 0.5f)`。
   - **精度极高**：权重 100% 无损 + Block-16 Scale 100% 无损 + 激活为 Dynamic Per-Token/Per-Group-16 INT8（比原版 Blackwell W4A4 高整整 4 bits 精度！）。
2. **满血 238 TOPS 探索路径（`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`）**：
   - 利用 `[-12, +12]` 到 `[-127, +127]` 之间高达 **10.5x** 的动态范围余量：加载期检查每对相邻的 Block-16 缩放因子 $(s_0, s_1)$，若 $\max(s_0, s_1)/\min(s_0, s_1) \le 8$，可将两块在线重缩放合并为统一的 Block-32 INT8 Scale（大块权重量化放大至 `[-96, +96]`，小块保持 `[-12, +12]`），直接走满血 `m16n8k32`（238 TOPS）且精度损失极微！

### 1.2 路径二：BF16 Linear 层的加载期 On-the-Fly INT8 量化（`W8A8` INT8 TC）
如 Roofline 分析所示，原生 BF16 非专家权重（GDN 2.02G + mHC 0.69G + FullAttn 0.57G + MTP 1.72G + LMHead 1.02G + Shared 0.25G）占单步固定读量的 **93.7%**！
- **零外部依赖**：在加载期对选定模块的 BF16 权重直接执行 **On-the-Fly Per-Channel 对称 INT8 量化**（权重体积减半、每卡再省 **~2.4 GB** 显存给 KV Cache！）。
- **激活量化零额外访存**：将 **Dynamic Per-Token INT8 量化**（求 `max(|x|)` + `scale = max / 127` + 写出 `int8_t`）直接融合进前置 `RMSNorm`、`GDN Norm`、`mHC Norm` 与 `SwiGLU` 的 Epilogue 中。
- **计算加速**：
  - **Prefill / 高 MTP Verify**：直通 `cuBLASLt` INT8 IMMA (`m16n8k32`, 238 TOPS)，长上下文 Prefill 提速 **2x~3x**！
  - **Decode Memory-Bound**：权重读量减半（`4.23 GB -> ~2.15 GB`），定制 Split-K `W8A8` GEMV 直接把非专家层延迟砍半！
- **精度安全阀（逐模块白名单）**：支持独立开关控制每个模块（`lm_head`, `mtp_experts`, `shared_expert`, `full_attn`, `linear_attn`, `mhc`）走 `W8A8 INT8` 还是保留 `BF16`（Router 永远保持 FP32），通过 Phase 2 扫描锁定“不降 PPL 与 MTP 接受率”的最优白名单！

### 1.3 NVFP4 精确格式与 Load-Time Repack（仅聚焦 Routed Experts）
在 `Qwen4-35B-A3B-NVFP4` 中，40 层主模型的 `mlp.experts.{gate,up,down}_proj` 原始形状如下（EP2 下每卡持有 128 个完整 Expert）：
- `gate_proj` / `up_proj`：`weight` 为 `U8 [512, 1024]`（逻辑 `[512, 2048]` FP4），`weight_scale` 为 `F8_E4M3 [512, 128]`，`weight_scale_2` 为 `F32 []`。
- `down_proj`：`weight` 为 `U8 [2048, 256]`（逻辑 `[2048, 512]` FP4），`weight_scale` 为 `F8_E4M3 [2048, 32]`，`weight_scale_2` 为 `F32 []`。
- 加载期重排（支持落盘 `.edgeng_cache` 秒级冷启动）：
  1. 合并 `gate_proj` + `up_proj` 为 `[1024, 2048]` 交错权重块（Epilogue 原地 `SiLU(gate)*up` + **直接输出 Dynamic INT8 激活供 `down_proj` 消费！**）；
  2. 按目标内核的 `mma.m16n8k16.s8`（或 `W4A16`）B-fragment 线程布局做 128-bit 合并位交错重排，`cp.async.cg` Bypass L1 保护 3080 的 5MB 小 L2。

---

## 2. `sm_86` Persistent Split-K Fused NVFP4 MoE Kernel

### 2.1 真实负载形状分析（EP=2, 128 Experts/GPU）
- **Decode ($B=1, K=0$)**：8 个激活专家均分到两卡 $\Rightarrow$ **本卡平均仅命中 4 个 Expert**（每个 $m_e = 1$）！
- **MTP Verify ($B=1, K=5, W=6$)**：6 个 Token 激活约 30~38 个去重专家 $\Rightarrow$ **本卡平均命中 15~19 个 Expert**（每个 $m_e \in [1, 4]$）。
- 单个 Expert 尺寸：`GateUp` 为 `[1024, 2048]`，`Down` 为 `[2048, 512]`。

### 2.2 双阶段 Persistent Kernel 调度（100% 兼容 CUDA Graph）
1. **前置核 `FusedRouterAndLocalPermute`**：
   - 计算 FP32 Router GEMV（`[T, 2048] × [256, 2048]^T`）-> Softmax -> Top-8 归一化权重。
   - **EP2 本地过滤**：GPU 0 只保留 `expert_id < 128`，GPU 1 只保留 `expert_id >= 128`。
   - Warp/Block Prefix-Sum 生成 `local_expert_offsets[129]`、重排输入激活 `permuted_x`、以及扁平的任务描述符数组 `TaskDesc[max_tasks]`（每个条目包含 `{local_eid, m_start, m_len, n_tile, k_start, k_len}`）。
2. **`Persistent_NVFP4_GateUp_SwiGLU`（Grid 固定 = `136 Blocks`，2 waves × 68 SMs）**：
   - `TileN = 64, TileK = 64`：单个 Expert 的 `N=1024` 切出 16 个 N-tile。
   - 当本卡活跃 Expert 数较少（如 $\le 8$）时，自动启用 `Split-K = 4`（将 $K=2048$ 切为 4 段各 512），使 4 个 Expert 产生 `4 × 16 × 4 = 256` 个任务包，**把 68 个 SM 的 GDDR6X 控制器打满至 80%+ 有效带宽**！
   - 当本卡活跃 Expert 数 $\ge 16$（如高 $K$ MTP Verify 或 Prefill）时，自动切为 `Split-K = 1`，**Epilogue 直接原地完成 `SiLU(gate) * up` 写回 `[total_local_assignments, 512]`**，零原子归约、零额外中间写回！
3. **`Persistent_NVFP4_Down_Combine`（Grid 固定 = `136 Blocks`）**：
   - `N = 2048`（32 个 `TileN=64`），`K = 512`（8 个 `TileK=64`）。
   - Epilogue 中将 `accum * (weight_scale_2 * router_weight[tok, slot])` 直接通过轻量 `atomicAdd` 归约到局部输出 `y_local [T, 2048]`（或当 $T$ 很小时写至 `[T, local_slots, 2048]` 由后置 AllReduce 核直接归约，零原子冲突！）。
4. **MTP Layer BF16 EP2 MoE**：
   - 复用完全相同的 `FusedRouterAndLocalPermute` + `Persistent_BF16_MoE`（直接使用 `mma.m16n8k16.bf16` 省去反量化步骤，单卡仅读 ~25 MB，耗时 <40 $\mu s$）。

---

## 3. Qwen4 专属核心算子矩阵（GDN / Sparse Attn / mHC / PLE）

### 3.1 30 层 Gated DeltaNet (`linear_attn`) 算子
真实维度：`in_proj_qkv [8192, 2048]` (Q:2048, K:2048, V:4096), `in_proj_z [4096, 2048]`, `in_proj_a/b [32, 2048]`, `conv1d [8192, 1, 4]`, K:`16×128`, V:`32×128`, `A_log [32]`, `dt_bias [32]`, `norm [128]`, `out_proj [2048, 4096]`。
- **线性投影融合**：将 `in_proj_qkv + in_proj_z + in_proj_a + in_proj_b` 合并为 **单次 BF16 GEMM**（输出 `[T, 12352]`，交由 `cuBLASLt` / 特化 Split-K GEMV），省掉 3 次 Kernel Launch 与输入激活重复读取。
- **Decode / MTP Verify 融合核 `Fused_GDN_Conv_Verify_Norm`**：
  - 网格映射：`grid = (B, 32 heads × 2 row_splits = 64 Blocks)`，**恰好匹配 3080 的 68 SMs**！
  - 每个 Block 常驻加载半个状态矩阵 `S[64, 128]`（FP32，32 KB，完美放进单 Block 的 Shared Memory / 寄存器中！），在片上连续推进 $1 \dots K+1$ 步：
    1. 读 3-token Conv State 完成因果 `conv1d(k=4)` + `SiLU` + `L2Norm(Q, K)`；
    2. 按步计算衰减系数 $\alpha_t = \exp(-\exp(A_{\log}) \cdot \text{softplus}(a_t + \text{dt\_bias}))$ 与学习率 $\beta_t = \sigma(b_t)$；
    3. 片上执行 Delta Rule 更新：$v_{\text{pred}} = S^\top k_t$, $S \leftarrow \alpha_t S + \beta_t k_t (v_t - v_{\text{pred}})^\top$, $o_t = S^\top q_t$；
    4. 片上直接融合 `RMSNorm(o_t) * SiLU(z_t)` 写出供 `out_proj` 使用！
  - **带宽优势**：整层 30 层 GDN 状态仅读 1 次（Verify Read-Only 模式）而非每步读写，将 60MB 状态访存压榨到极限。
- **Prefill**：采用 **Chunk-64 Parallel DeltaNet**（基于 WY 表示将 Chunk 内递推转为 Tensor Core GEMM），吞吐拉满 3080 FP16/BF16 算力。

### 3.2 10+1 层 INT8 KV + INT8 TC Sparse Full Attention + Indexer 算子
真实维度：GQA `16 Q heads : 2 KV heads`, `head_dim = 256`, `q_proj [8192, 2048]`（4096 Q + 4096 Sigmoid Output Gate）, `partial_rotary_factor = 0.25`（仅 64 维 MRoPE）, Indexer（`4 Q : 1 K`, `dim = 128`, `compress_ratio = 4`, `budget = 2048`）。
- **投影融合与 INT8 KV 写入**：`q_proj + k_proj + v_proj + indexer.index_qk_proj` 合并为单次 GEMM（支持 W8A8 INT8 TC 或 BF16），紧接单核 `Fused_QKNorm_PartialMRoPE_Int8KvAppend` 完成 Q/K RMSNorm、前 64 维 MRoPE、**在线 Per-Token/Per-Head 对称 INT8 量化写入 Paged KV**（含 Scale），以及每 4-token 更新常驻 VRAM 的 INT8 压缩 Indexer K。
- **INT8 Tensor Core Attention（SageAttention 风格，长上下文 Prefill 2x~3x + Decode 带宽减半）**：
  1. **`Q × K^T` 走 `sm_86` INT8 TC (`mma.m16n8k32.s32.s8.s8.s32`)**：
     - 对 `Q` 按 Warp/Tile 在线量化为 INT8（配合轻量 SmoothK 均值偏移抑制 K 通道 Outlier，保证高准确率），直接与 **INT8 K Cache** 执行 238 TOPS INT8 矩阵乘！
     - 在 32K~128K 长上下文 Prefill（$O(N^2)$ 算力主导）阶段，Attention 算力飙升 **2x~4x**；在 Decode 阶段，KV Cache 访存流量直接**减半（41 MB -> ~21 MB）**。
  2. **`P × V` 阶段**：`Softmax` 后将 INT8 V Cache 载入寄存器按 Per-Token Scale 快速反量化为 FP16/BF16 执行 `P × V`（或按 Tile 量化 `P` 为 UINT8 走 INT8 TC，视精度消融择优），Epilogue 原地融合 `attn_out *= sigmoid(q_gate)`。
  3. **长上下文 Sparse Indexer + Offload Staging 协同**：
     - `seq_len <= 2048`：直通 INT8 Split-KV FlashDecoding；
     - `seq_len > 2048`：`IndexerTopKBlocksKernel` 对常驻 VRAM 的 INT8 压缩 K（100K 上下文仅 3.2 MB/layer！）选出 Top-512 个 4-token 块（2048 tokens）；若对应 KV 页位于 Tier-1 Host RAM，触发 `h2d_prefetch_stream` 换入 GPU Staging Ring 后立即计算。

### 3.3 mHC Hyper-Connection（`hc=4, lowrank=256`）与 Layer 1 PLE 融合
- `hc_stream` 形状为 `[T, 4, 2048]`（扁平 `[T, 8192]`）。
- 每层子模块前后的 `hc_norm [8192]` -> `down [256, 8192]` -> `up [8192, 256]` + `block_inject [4, 8192]` 参数小（8.4 MB/次）、算力低，若拆成 6 个小 Kernel 启动开销占比极高；将 `hc_norm + mix_down` 与 `mix_up + residual_mix` 合并为 **2 个极简融合核**，彻底压缩 Launch 开销。
- Layer 1 PLE：接收 `ple_h2d_stream` 已送达的 FP8 查表结果 `[T, 16, 128]`，片上转 BF16 后融合 `ple.key_proj` / `value_proj` / `norm_query` / `norm_key` / `conv1d(k=4)` 注入残差流（图文混合 Prefill 时按官方规则处理 `<|image_pad|>` 占位符）。

### 3.4 27 层 Vision Encoder（ViT + 2×2 Merger，PP=2 对称流水）
真实维度：`patch_embed [1152, 3, 2, 16, 16]`（静态图沿时间维复制等价为 `[N_p, 1536] × [1152, 1536]^T`）、`pos_embed [2304, 1152]`（48×48 网格双线性插值）、27 层标准 ViT（`H=1152`, `16 heads`, `head_dim=72`, `MLP=4304`, `GELU_tanh`, 带 Bias）、`merger`（`LayerNorm -> 2×2 空间合并至 4608 -> FC1 [4608, 4608] -> GELU -> FC2 [2048, 4608]`）。
- **PP=2 极简对称切分（每卡仅 0.45 GB，零头切分复杂度）**：
  - **GPU 0**：执行 `patch_embed` + 2D `pos_embed` 插值 + `blocks.0..13`，末尾通过 1 次 `p2p_send_recv` 将 `[N_p, 1152]` BF16（哪怕 1080p 图仅 ~10 MB，耗时 <0.4 ms）传给 GPU 1；
  - **GPU 1**：执行 `blocks.14..26` + `merger` 产出 `[N_vis, 2048]` BF16，通过 1 次 `p2p_send_recv` 广播回 GPU 0（~4 MB，耗时 <0.15 ms）并异步写入 Host `VisualEmbedCache`。
- **算子复用与极简化**：ViT 仅在 Prefill 遇到新图片时执行一次（1080p 截图约 `15~25 ms`），所有线性层（QKV/Proj/FC1/FC2/Merger）全部直接复用 `cuBLASLt` BF16 Tensor Core，只需补 3 个极轻量的定制 CUDA 核：`Fused_ViT_2DRoPE`、`ViT_Bidirectional_FlashAttn(d=72, cu_seqlens)`（支持单批次多图无 Padding 变长打包）、以及 `Fused_Bias_GELU_Tanh`。

---

## 4. Zero-Dispatch EP2 通信与 Shared Expert 并发隐藏（关键杀手锏！）

在 `Replicated Non-Experts + EP=2 MoE` 架构下，每层只有 **1 次**卡间通信：合并 GPU 0（Experts `0..127`）与 GPU 1（Experts `128..255`）的局部输出 `y_local [T, 2048]`。
- 消息体量极小：$T=1 \Rightarrow \mathbf{4\text{ KB}}$；$T=6\ (K=5) \Rightarrow \mathbf{24\text{ KB}}$！

### 4.1 通信-计算重叠（Hide PCIe Latency behind Shared Expert!）
传统串行流：`Routed Experts -> Shared Expert -> AllReduce (干等 PCIe 10~20 μs) -> HC Inject`。

**EdgeNG 异步重叠流（把 10~20 $\mu s$ PCIe 延迟藏进 Shared Expert 计算里！）**：
```text
Stream A (Main Compute):   [EP2 Routed Experts] -> [Push y_local to Peer (async, ~2us)]
                                                            | (数据正在飞过 PCIe PHB!)
                           [Compute Shared Expert (BF16: 6MB权重, ~10-15us)] <== 完美掩盖 PCIe RTT!
                                                            |
                           [Wait Peer Flag (~0us 剩余!) + Reduce(y_local + y_peer + y_shared) + HC Inject]
```
- **原理**：Shared Expert（`gate/up/down [512, 2048]` BF16 + `shared_expert_gate [1, 2048]`）仅依赖 MoE 入口激活 `x`，**与 Routed Experts 输出完全无数据依赖**！
- 先算完本地 Routed Experts 后立刻通过轻量 `CommPushKernel` 将 `y_local`（4~24 KB）推出 PCIe 并打上 `peer_flag = seq`；紧接着直接跑本地 `Shared Expert`（读 6.3 MB 权重耗时 ~10~15 $\mu s$，**恰好覆盖一次 PHB PCIe 往返延迟！**）；最后 `Fused_CommWait_Add_HCInject` 验收对端数据（大概率已到达，自旋 0 次直接通过！）并融合加上 Shared Expert 与 Hyper-Connection 注入！
- **40 层累积收益**：每层隐藏 10~15 $\mu s$ $\Rightarrow$ **整步直接白捡 0.4~0.6 ms！**

### 4.2 双模式通信后端（Auto Direct P2P / Host-Pinned Mapped SHM）
- **Mode 1（Direct P2P）**：启动探测 `cudaDeviceCanAccessPeer(0, 1)`，开启 `cudaDeviceEnablePeerAccess`；`CommPushKernel` 直接 128-bit 写对端对称 Ping-Pong Buffer + `__threadfence_system()` + `atomicExch_system(&peer_flag[slot], seq)`。
- **Mode 2（Host-Pinned Mapped SHM 兜底）**：若主板 ACS/BIOS 禁用 P2P，自动切换 `cudaHostAllocMapped` 对称 Ping-Pong 缓冲，GPU 直接经 PCIe 读写主机锁页内存完成同步与归约，**同样支持 Shared Expert Overlap 与 CUDA Graph 无限次 Replay**（依赖 Device 固定地址单调计数器 `d_comm_seq`）。

---

## 5. TP=2 BF16 LM Head 与零显存开销的 Draft 高频词表裁剪

`lm_head.weight` 形状为 `[248320, 2048]` BF16（1.017 GB），EP2 系统中将其按词表维对半切分至两卡（每卡 `[124160, 2048]` = **508 MB**）：
1. **加载期高频行重排（Zero Extra VRAM!）**：
   - 离线统计 Qwen4 在中英代码/Agent 语料上的 Top-32,768 高频 Token ID，构造置换表 `perm_to_orig[248320]`。
   - 加载 `lm_head` 时直接把 Top-32K 高频行**排在两张卡各自前 16,384 行**（偶数放 GPU0，奇数放 GPU1），剩余 215K 低频行排在后面！
2. **主模型 Verify（全词表 100% 精确无损）**：
   - 两张卡算完各自全部 124,160 行 logits，在本地做 Warp/Block Top-K（`top_k = 20`）+ `LogSumExp`，**仅通过 P2P/SHM 交换 20 个 `(logit, token_id)`（<200 字节！）** 即可合并出 100% 精确的全局采样概率分布与 Rejection Sampling 结果！
3. **MTP Draft（高频子词表 8x 提速）**：
   - Draft 阶段只需切片调用各自 `lm_head[0 : 16384]`（每卡仅读 **67 MB**，耗时仅 **`~100 μs`**，对比全词表 508 MB 耗时 ~770 $\mu s$ 直接 **加速 7.6 倍**！），通过 `perm_to_orig` 映射回原始 Token ID 喂给下一步 Draft。
   - 因为主模型 Verify 阶段始终用全 248K 词表做严格 Rejection Sampling，**数学上 100% 保证输出分布完全无损！**
