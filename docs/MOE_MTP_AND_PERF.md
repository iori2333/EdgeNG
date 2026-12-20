# Qwen4-35B-A3B-NVFP4 @ 2×RTX 3080 精确 Roofline 与 MTP+EP2 性能探索方案

本文档完全基于真实模型 `/data/models/huggingface/hub/models--nvidia--Qwen4-35B-A3B-NVFP4` 的精确张量字节数与本机 `2 × RTX 3080 20GB (sm_86, PHB)` 硬件边界，建立微秒级 Roofline 性能模型，揭示 **3 个反直觉的核心性能发现**，并制定 Phase 0 ~ Phase 3 性能压榨路线图。

---

## 1. 精确 Roofline 账本（揭开真实瓶颈分布）

按 RTX 3080 20G 保守实测有效显存带宽 **`650 GB/s`** 计算（单并发 `B=1`，上下文 $\ge 2048$ 且 Sparse Indexer 封顶读取 2048 tokens）：

### 1.1 主模型单步每卡读取量拆解（方案 A：`Replicated Non-Experts + EP2 MoE + TP2 LM Head`）

| 模块 | 精度 | 每卡读取量（固定 / 随 $K$ 变化） | 纯访存下界 (@650 GB/s) | 占比 ($K=0$) |
| :--- | :--- | :--- | :--- | :--- |
| **30 层 GDN Linear Attn 权重** | BF16 | **2,023 MB**（固定） | 3.11 ms | **44.9%** |
| **40 层 mHC Hyper-Connections** | BF16 | **686 MB**（固定） | 1.06 ms | **15.2%** |
| **10 层 Full Attn + Indexer 权重** | BF16 | **571 MB**（固定） | 0.88 ms | **12.7%** |
| **TP2 `lm_head`（全 248K 词表半片）** | BF16 | **508 MB**（固定） | 0.78 ms | **11.3%** |
| **40 层 Shared Expert + Router + PLE** | BF16 | **336 MB**（固定） | 0.52 ms | **7.5%** |
| **30L GDN State + 10L Sparse KV** | FP32 / BF16 | **~101 MB**（固定，60MB State + 41MB KV） | 0.16 ms | **2.2%** |
| **— 非专家固定读取小计 —** | — | **4,225 MB（不随 $K$ 增长！）** | **6.50 ms** | **93.7%** |
| **40L Routed Experts (EP2, NVFP4)** | **NVFP4** | **$K=0$ (每卡 4 Exp): 283 MB**<br>**$K=5$ (每卡 ~18 Exp): 1,274 MB**<br>**$K=7$ (每卡 ~23 Exp): 1,628 MB** | **0.44 ms**<br>**1.96 ms**<br>**2.50 ms** | **6.3%** ($K=0$)<br>23.2% ($K=5$)<br>27.8% ($K=7$) |

---

## 2. 基于真实数据的三大核心性能发现（直接决定优化上限）

### 发现 1：为什么高 MTP Step（$K=5\sim8$）在 Qwen4-35B-A3B-NVFP4 上收益极度惊人！
由于主模型 Routed Experts 已经压缩到 NVFP4（每个 Expert 仅 **1.77 MB**），单 Token 仅占总访存的 **6.3%**；而 **93.7%（4.23 GB）是与 Token 数无关的固定 BF16 权重读取**！
这意味着：**高 MTP Step 的验证窗口可以把这 4.23 GB 固定读取完美均摊到 $K+1$ 个 Token 上**，且受“MoE 专家爆炸”的惩罚远小于预期：

| MTP 步数 $K$ | 验证窗口 $W$ | 主模型 Verify 纯访存 | Draft 耗时 (全词表 vs **Top-32K 裁剪**) | 总周期时间 (理论访存) | 期望接受率估算 (Coding $\alpha \approx 0.82$) | 理论吞吐上限 (裁剪 LM Head) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **$K=0$** | 1 | 4.51 GB (**6.94 ms**) | 0 ms | **6.94 ms** | 1.00 tok | **~144 tok/s** |
| **$K=3$** | 4 | 5.15 GB (**7.92 ms**) | 2.66 ms vs **0.79 ms** | **8.71 ms** | ~2.96 tok | **~340 tok/s (2.36x)** |
| **$K=5$** | 6 | 5.50 GB (**8.46 ms**) | 4.43 ms vs **1.32 ms** | **9.78 ms** | ~3.83 tok | **~392 tok/s (2.72x)** |
| **$K=7$** | 8 | 5.85 GB (**9.00 ms**) | 6.20 ms vs **1.85 ms** | **10.85 ms** | ~4.45 tok | **~410 tok/s (2.85x)** |

> **关键结论**：
> 1. **Draft Top-32K 词表裁剪是必杀技**：1 层 MTP 主体读取仅 ~105 MB（`0.16 ms`），但全词表 TP2 `lm_head` 单次高达 508 MB（`0.78 ms`）！通过加载期行重排把 Top-32K 高频词放前 16K 行/卡，单步 Draft 读量从 613 MB 暴降至 **172 MB（`0.26 ms`）**，高 $K$（$K=5\sim7$）下每轮直接省 **3~4 ms**，**零额外显存、数学 100% 无损**！
> 2. **EP2 负载在多步 MTP 下天然均衡**：$K=0$ 时每层仅 8 个 Expert 分配给 2 卡，最大侧期望 5.1 个（+27% 偏差），但仅占总耗时 <2%；当 $K=5\sim7$ 时每层激活 35~46 个去重 Expert，大数定律使双卡最大侧偏差收敛至 **<10%**，**EP2 完美兼顾矩阵效率与双卡均衡**！

### 发现 2：隐藏在 4.23 GB 固定读量里的终极二阶加速——`EP2 + Selective TP2 on Attn`！
观察上面表格第一行与第三行：**30 层 GDN (`2.02 GB`) + 10 层 Full Attn (`0.57 GB`) = `2.59 GB`（占单步总耗时的 58%！）**。
- 在 **方案 A（P0 基线：`Replicated Non-Experts + EP2`）** 下，两张卡各读一遍这 2.59 GB，好处是全模型每层只有 **1 次 AllReduce（总计 40 次）**。
- 在 **方案 B（P1 进阶：`TP2 GDN & Full-Attn + EP2 MoE`）** 下：
  - 30 层 GDN 有 32 个 Value Head / 16 个 Key Head $\xrightarrow{\text{TP2}}$ **每卡一半头**，权重从 2.02 GB $\to$ **1.01 GB**，GDN State 从 60 MB $\to$ **30 MB/卡**！
  - 10 层 Full Attn 有 16 个 Q Head / **2 个 KV Head** $\xrightarrow{\text{TP2}}$ **每卡 8 Q + 1 KV Head**，权重从 0.57 GB $\to$ **0.29 GB**，单卡 KV Cache 容量**再翻倍（可存 >300,000 Tokens！）**！
  - **收益**：每卡固定权重读取量从 4.23 GB 暴跌至 **2.90 GB**，**主模型 Verify 纯访存时间直接砍掉 `2.05 ms`（再提速 25%~30%！）**。
  - **代价**：每层 Attention 后多 1 次 4KB~24KB AllReduce（共多 40 次）。
- **精确决策判据（由 Phase 0 实测一锤定音！）**：
  $$\text{若本机 PHB 实测 24KB AllReduce 延迟 } \Delta t_{\text{AR}} < \frac{2.05\text{ ms}}{40} \approx \mathbf{51\ \mu s} \implies \textbf{方案 B 胜出！}$$
  （注：如果 Phase 0 实测 Direct P2P 延迟在 `10~20 μs`，方案 B 额外 40 次通信仅耗 `0.4~0.8 ms`，净赚 **+1.25~1.65 ms/step**，可将 $K=5\sim7$ 的理论天花板推向 **`480~550 tok/s`**！且两方案共用完全相同的 Kernel 与 Comm 基础设施，仅加载切分策略不同，非常适合同台实测对决！）

### 发现 3：mHC Hyper-Connections（`0.69 GB`）不能轻视
40 层 `attn_hyper_connection` + `mlp_hyper_connection` 合计 **686 MB**，占比高达 15%，且结构是 `8192 -> 256 -> 8192` 的瘦低秩矩阵乘。如果不做算子融合（`hc_norm + down` / `up + mix`）和 Split-K 带宽打满，这 80 组小矩阵会变成隐蔽的 1.5~2.0 ms 性能黑洞。

### 发现 4：`sm_86` INT8 Tensor Core（238 TOPS）带来的三阶 Roofline 跃升
结合 **On-the-Fly INT8 Linear（加载期将原生 BF16 非专家权重按模块白名单转为 W8A8 INT8）** + **`NVFP4 -> Bit-Exact INT8` MoE** + **INT8 KV Cache & INT8 `QK^T` Attention**，本机 2×RTX 3080 的性能天花板将发生质变：
1. **Decode / MTP Verify（Memory-Bound）再砍半**：
   - 若对 `GDN + FullAttn + mHC + Shared + TP2 LMHead` 开启 On-the-Fly Per-Channel INT8，每卡固定权重读量从 **4.23 GB** 暴跌至 **~2.15 GB**（纯访存从 6.50 ms $\to$ **3.31 ms**！），MTP Draft（含 Top-32K INT8 LM Head）单步访存降至 **~90 MB（~0.14 ms）**！
   - $K=5$（验证 6 Token）总周期纯访存降至 `0.70 (Draft) + 5.27 (Verify) ≈ 6.0 ms`，按期望接受 3.83 Token 计算，**理论单流吞吐冲向 `~640 tok/s`（配合方案 B TP2 GDN/Attn 更是逼近 `750+ tok/s`！）**。
2. **长上下文 Prefill（Compute-Bound）2x~3x 加速**：
   - `sm_86` INT8 TC（238 TOPS）是 BF16 F32acc（59.5 TFLOPS）的 **4 倍**；在 Claude Code 首次读入 32K~128K 代码库做 Prefill 时，Linear 投影、NVFP4->INT8 MoE 与 INT8 `QK^T` Attention 全部吃满 INT8 Tensor Core，**TTFT 直接腰斩以上**！
3. **超长上下文容量跃升**：
   - INT8 KV Cache（`11.8 KB/tok`）+ On-the-Fly INT8 Linear 释放的 `~2.4 GB/卡` 显存，使 GPU VRAM 原生容量冲至 **~450K Tokens**，叠加 Host Pinned RAM Tier-1 Offload（16~24 GiB）与 Sparse Indexer 跨层预取，轻松驾驭 **512K~1M 原生上下文**。

---

## 3. 在线自适应 MTP 控制器设计

针对不同任务（Claude Code 写代码/编辑文件 $\alpha \approx 0.80\sim0.90$ vs 开放问答 $\alpha \approx 0.55\sim0.65$）与并发数 $B$，Runtime 内置轻量化 `MtpController`：
1. **离线标定耗时表**：在 Phase 2 实测填充二维耗时表 $T_{\text{draft}}(B)$ 与 $T_{\text{verify}}(B, K)$。
2. **在线动态选 $K^*$**：维护每条请求的滚动接受率 $\hat{\alpha}$，每 8 步更新一次最优目标步数 $K^* = \arg\max_{K \in [0, 8]} \frac{\mathbb{E}[L_{\text{acc}}(\hat{\alpha}, K)]}{K \cdot T_{\text{draft}}(B) + T_{\text{verify}}(B, K)}$。
3. **Device 端置信度早停（CUDA 13.5 `WHILE` Conditional Node）**：第 $j$ 步 Draft 的 $\max p_j < \tau_{\text{stop}}$（默认 `0.35`）立即终止后续 Draft，既省 Draft 时间，又避免低质量 Draft Token 污染主模型 Expert 路由。

---

## 4. Phase 0 ~ Phase 3 性能探索与验证计划

所有工作以“先测真值、后建基线、再逐项打到理论上限”的节奏推进：

### Phase 0：本机硬件与通信真相摸底（写任何引擎代码前的第一步）
运行独立微基准 `bench_hw_topo` 实测 4 个物理边界，**立刻敲定方案 A vs 方案 B**：
1. **双卡 PCIe 实时链路与 P2P 实测**：检查当前 Gen/Width（x8/x8 或 x16/x4）、`cudaDeviceCanAccessPeer(0, 1)`。
2. **小包 Zero-NCCL AllReduce 延迟曲线**：分别测 `4KB / 16KB / 24KB / 48KB / 256KB` 下 Direct P2P AllReduce 与 Host-Pinned Mapped SHM AllReduce 的单次延迟（$\mu s$）以及 **CUDA Graph Replay 稳定性**。
3. **GDDR6X 实际 STREAM 带宽与 68-SM Split-K 饱和度**：确立精确的 Roofline 分母（目标：测出真实有效带宽 $BW_{\text{real}}$）。
4. **Host RAM PLE 随机查表延迟测试**：在 62GB 内存上模拟 20.48 GB 表每 Token 查 16×128B + 异步 H2D，验证被 Layer 0 完全隐藏。

### Phase 1：核心算子 Standalone 达标（`ncu` 逐核验收）
1. **`sm_86` NVFP4 Persistent Fused MoE（`NVFP4->Bit-Exact INT8 TC` vs `W4A16` 同台 PK）**：
   - 验收指标（`E=128/卡, N=512, K=2048`）：验证 `2 × FP4_E2M1 -> INT8` 零权重误差；对比 `m16n8k16.s8`、`m16n8k32.s8` 与 `W4A16` 在 Decode（$K=0,3,5,7$）带宽效率（目标 **$\ge 80\% \cdot BW_{\text{real}}$**）与 Prefill（$M=512$）INT8 TC 算力跃升。
2. **On-the-Fly `W8A8` INT8 Linear & `Fused_GDN_Conv_Verify_Norm`**：
   - 验证 `RMSNorm + Dynamic Per-Token INT8 Quant` 融合核 + `W8A8` Split-K GEMV/GEMM 相比 BF16 的 Decode 带宽减半与 Prefill 2x~3x 提速；验证 30 层 GDN State Read-Only Verify + Fast Commit 延迟 $< 0.25\text{ ms}$。
3. **`INT8 KV + INT8 TC QK^T Sparse Full Attn + Indexer (Top-2048)`**：
   - 验证 INT8 KV（SmoothK + Per-Token V）精度误差可控、Prefill `QK^T` INT8 TC 加速比、以及 2K / 32K / 256K / 512K（含 Tier-1 Offload 预取）下 Decode 延迟近乎恒定。
4. **`CommPush -> Shared Expert Overlap -> CommWait + HC Inject`** 与 **`TP2 LM Head (全词表 + Top-32K 裁剪 + INT8)`**：实测 Shared Expert 对 PHB PCIe 延迟的掩盖率。

### Phase 2：双卡 Qwen4-35B-A3B-NVFP4 离线闭环与 6 组关键消融
搭建 C++20 离线引擎闭环（直接加载 `/data/models/huggingface/hub/models--nvidia--Qwen4-35B-A3B-NVFP4`），校验与官方前向 Logits 数值一致性，随后跑完 6 组关键消融：
1. **拓扑对决**：`方案 A (Replicated Non-Experts + EP2)` vs `方案 B (TP2 GDN/Attn + EP2)` 在 $B=1,2,4,8$ 下的真实 TPOT / 吞吐。
2. **INT8 TC 精度-速度帕累托扫描**：
   - `NVFP4->INT8 TC` vs `W4A16` 的 PPL 与 MTP 接受率 $\alpha$；
   - 逐模块扫描 On-the-Fly `W8A8 INT8 Linear` 白名单（`lm_head` -> `mtp` -> `full_attn` -> `shared` -> `linear_attn` -> `mhc`），锁定零精度塌陷、不降 $\alpha$ 的最大加速组合。
3. **INT8 KV + Tier-1 Host Offloading 压测**：在 32K / 128K / 256K / 512K 上下文下实测 INT8 KV 精度（Needle-in-a-Haystack）与 Indexer 驱动冷块换入的零停顿效率。
4. **MTP 深度与早停扫描**：在 Coding（如 SWE-bench / 本地代码编辑）与对话提示词上扫描 $K = 0 \dots 8$ × $\tau_{\text{stop}}$，实测 `nsys` 时间线、接受率 $\alpha$ 与有效 tok/s 峰值。
5. **GDN 回滚策略对比**：Read-Only Verify + Fast Commit（省 360MB 显存）vs $B=1$ 单序列 Speculative State Cache（零 Commit 延迟）。
6. **Draft LM Head 词表裁剪验证**：对比全词表 vs Top-16K / Top-32K / Top-64K 的 Draft 加速比与接受率无损性。

### Phase 3：`nanobind` + Serving 前端闭环与 Claude Code 实战压测
- 集成 `nanobind` + `eventfd` 异步桥接、Anthropic `/v1/messages`（含 `/count_tokens`）、OpenAI `/v1/chat/completions` 与 `/v1/responses`。
- 实连 **Claude Code** 跑真实多轮代码库检索/编辑/调试任务，验证 `<think>` 流式输出、XML `<tool_call>` 实时 JSON 转译、95%+ Radix + GDN Snapshot 前缀缓存命中率、以及客户端 Abort 秒级回收 GPU 算力。
