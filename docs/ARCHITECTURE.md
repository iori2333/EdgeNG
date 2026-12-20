# EdgeNG 总体架构设计（P0: Qwen4-35B-A3B-NVFP4 @ 2×RTX 3080）

> **P0 靶向模型**：`/data/models/huggingface/hub/models--nvidia--Qwen4-35B-A3B-NVFP4`（**全功能图文多模态** + Agentic 推理，含 27 层 ViT 图像编码器；暂不含视频/音频）  
> **P0 靶向设备**：本机 `2 × RTX 3080 20GB (sm_86, PHB 无 NVLink)` + `62 GiB Host RAM` + `CUDA 13.5`  
> **核心定位**：极简、零 PyTorch / 零 NCCL 依赖的纯 C++20 + CUDA 原生推理核心 + `nanobind` 绑定 + 面向 Claude Code 等 Coding Harness 的全功能 Python Serving 前端（支持 `chat` / `messages` / `responses` API、`<think>` 推理流与 Qwen4 XML `<tool_call>` 解析）。

---

## 1. P0 模型真实解剖（基于实测权重与 `config.json`）

对目标模型 `Qwen4-35B-A3B-NVFP4` 的 4 个 `safetensors` 文件头与配置解析得到如下精确结构（所有架构设计严格围绕这些真实维度展开）：

| 子模块 | 数量 / 真实维度 | 原始精度 | 原始总大小 | EdgeNG P0 放置与并行策略 |
| :--- | :--- | :--- | :--- | :--- |
| **PLE N-gram 表** (`layers.1.ple.ple_embedding`) | 128 shards × `[1250028, 128]`（16 heads, 2/3-gram） | FP8 E4M3 + F32 scale | **20.48 GB** | **Host RAM 常驻 (`mmap` / Pinned)**；CPU 异步查 2 KB/token，与 Layer 0 计算完美 Overlap |
| **Routed Experts** (`layers.0..39.mlp.experts`) | 40 层 × 256 Experts, Top-8, `inter=512, H=2048` | **NVFP4** (U8 + Block-16 F8_E4M3 + F32) | **18.12 GB** | **EP=2 分片**（每卡 9.06 GB）；加载期重排支持 **`NVFP4->Bit-Exact INT8`（走 `sm_86` INT8 TC）** 与 `W4A16` 双路径 PK |
| **Linear Attention (GDN)** (`layers.*.linear_attn`) | **30 层**（每 4 层前 3 层）；K: `16×128`, V: `32×128`, `conv1d(k=4)` | BF16 (SSM state FP32) | **2.02 GB** | **双卡 Replicated**；支持加载期可选 **On-the-Fly INT8 (`W8A8` INT8 TC)** 压缩带宽并 2x~4x 加速 Prefill |
| **Full Attention + Sparse Indexer** (`layers.*.self_attn`) | **10 层**（第 3,7,…,39 层）；GQA `16:2`, `head_dim=256`, Sigmoid Gate, 25% MRoPE, Indexer `budget=2048, compress=4` | BF16 | **0.57 GB** | **双卡 Replicated**；**INT8 KV Cache**（仅 ~11.8 KB/tok）+ **INT8 TC `QK^T`** + **Host RAM 分层 Offload**（支撑 256K~1M 上下文） |
| **Hyper-Connections (mHC)** (`*hyper_connection*`) | `hc_count=4`（残差流宽 `8192`）, `hc_lowrank=256` | BF16 | **0.69 GB** | **双卡 Replicated** |
| **Shared Experts + Router + PLE Proj** | 40 层 Shared (`inter=512`) + Router (`256×2048`) + `layers.1.ple.{conv1d,k,v}` | BF16 | **0.38 GB** | **双卡 Replicated** |
| **MTP Layer** (`mtp.*`) | 1 层 Full Attn(含 Indexer) + HC + 256 Experts(`gate_up`/`down`) + Shared | **BF16** | **1.72 GB** | MTP Experts (1.61 GB) **EP=2（每卡 0.81 GB）**，其余 Replicated (0.11 GB) |
| **`embed_tokens` & `lm_head`** | `vocab_size = 248,320`, `H = 2048`, 不共享权重 | BF16 | **2.03 GB** | **`embed_tokens` Host RAM 查表（4 KB/tok，GPU 0 占用）**；**`lm_head` TP=2 切分（每卡 0.51 GB）** + Draft 子词表加速 |
| **Vision Encoder (`model.visual.*`)** | 27 层 ViT (`H=1152, 16 heads, head_dim=72`) + 2×2 Merger (`4608->2048`) | BF16 | **0.89 GB** | **PP=2 对称切分**（GPU0: PatchEmbed + Blocks `0..13`; GPU1: Blocks `14..26` + Merger），**每卡仅 0.45 GB**，零头切分、对称显存 |

### 为什么 `Replicated Non-Experts + Zero-Dispatch EP=2 + Host PLE` 是本机唯一天选方案？
1. **单卡显存精确落位**：包含 Vision Encoder（PP=2 每卡 0.45 GB）在内，单卡权重仅需 **`~14.59 GB / 20 GB`**（剩余 ~3.95 GB 给 KV + GDN State，可存 ~134K Tokens），而 20.48 GB PLE N-gram 表和 1.02 GB `embed_tokens` 天然在 62 GiB 主机内存 O(1) 查表，GPU 零显存压力。
2. **保留完整 Expert 矩阵形状**：`moe_intermediate_size = 512` 很窄，EP=2 让每个 Expert 保持完整的 `[512, 2048]` 形状，避免 TP=2 切成 `256` 宽碎片。
3. **彻底消灭 EP Dispatch 与 Attention 通信**：双卡 Replicated 非专家层后，两卡在每层进入 MoE 前拥有**完全一致的激活与 Top-8 路由决策**，无需任何 All-to-All Dispatch！GPU0 只算本地 `0..127` 专家，GPU1 只算 `128..255` 专家，每层仅在 MoE 末尾做 **1 次极小消息 AllReduce（`H=2048` $\Rightarrow$ 每 Token 仅 4 KB！）**，40 层总通信量低至极点。

---

## 2. 分层全景架构

聚焦 P0，去掉不必要的跨量化/跨平台泛化层，整体清晰分为 4 层：

```text
+---------------------------------------------------------------------------------+
| L1: Python Serving Frontend (edgeng_serve, FastAPI/Starlette + AsyncIO)         |
|  - Protocol Adapters:                                                           |
|      * Anthropic Messages API (/v1/messages, /v1/messages/count_tokens) [CC首推] |
|      * OpenAI Chat Completions API (/v1/chat/completions)                       |
|      * OpenAI Responses API (/v1/responses)                                     |
|  - Qwen4 Segmented Chat Encoder (防控制符注入 + Prefix Cache 稳定化)              |
|  - Token-ID Driven Streaming Parser (<think> 推理流 + Qwen4 XML <tool_call>->JSON)|
+---------------------------------------------------------------------------------+
                                       | nanobind (Zero-copy / GIL-free / Eventfd Wakeup)
+---------------------------------------------------------------------------------+
| L2: C++20 Runtime Core (libedgeng_core)                                         |
|  +-----------------------+  +------------------------+  +---------------------+ |
|  | InferenceEngine       |  | SpeculativeScheduler   |  | UnifiedStatePool    | |
|  | - Async Request Queue |  | - Continuous Batching  |  | - 11L INT8 Paged KV | |
|  | - Overlap Master Loop |  | - Chunked Prefill      |  | - Tiered Offload    | |
|  | - PLE Async CPU Lookup|  | - Adaptive MTP K (0..8)|  |   (VRAM/RAM/SSD)    | |
|  +-----------------------+  | - Thinking Budget Guard|  | - 30L GDN + Radix   | |
|                             +------------------------+  +---------------------+ |
|  +-----------------------+  +------------------------+  +---------------------+ |
|  | WorkerGroup (2 Thr)   |  | CudaGraphPool          |  | StaticArena         | |
|  | - GPU0 / GPU1 1:1 绑核|  | - Bucketed Verify Graph|  | - Boot-time Alloc   | |
|  | - Double-Buf StepSlot |  | - CUDA 13.5 WHILE MTP  |  | - Zero cudaMalloc   | |
|  +-----------------------+  +------------------------+  +---------------------+ |
+---------------------------------------------------------------------------------+
                                       |
+---------------------------------------------------------------------------------+
| L3: Qwen4-35B-A3B-NVFP4 Specialized Runner & Zero-NCCL EP2 Comm                 |
|  - Safetensors mmap Loader + Load-Time NVFP4 Repacker (仅做 sm_86 W4A16 重排)     |
|  - Qwen4ModelRunner:                                                            |
|      * mHC 4-Stream Hyper-Connection Flow                                       |
|      * Layer 1 PLE Gate/Conv1d + 30L GDN + 10L Sparse Full Attn                 |
|      * Zero-Dispatch EP2 NVFP4 MoE + Fused AR/Shared/HC-Inject                  |
|      * 1L BF16 MTP Autoregressive Rollout + TP2 LM Head (+ Draft Vocab Trim)    |
|  - DualGpuCommunicator: Auto Direct P2P / Host-Pinned Mapped SHM (Graph-Safe)   |
+---------------------------------------------------------------------------------+
                                       |
+---------------------------------------------------------------------------------+
| L4: sm_86 Dedicated CUDA/PTX Kernel Library (全面压榨 INT8 TC 238 TOPS!)          |
|  - NVFP4->Bit-Exact INT8 (W4A8 INT8 TC) & W4A16 Persistent Split-K Fused MoE    |
|  - On-the-Fly W8A8 INT8 Linear (GDN/Attn/mHC/MTP/LMHead) + Dynamic Act Quant    |
|  - INT8 KV Cache + INT8 TC QK^T Sparse Full Attn + Indexer Top-2048 + MRoPE     |
|  - GDN Chunk-Prefill & Verify, Fused EP2 AR+SharedOverlap+HC, Rejection Sample  |
+---------------------------------------------------------------------------------+
```

---

## 3. 核心设计边界与明确的非目标（Scope Discipline）

为了确保首期能以极高工程质量交付并榨干本机极限性能，明确划定边界：
- **做（In Scope）**：
  - **唯一输入权重源**：原生 `Qwen4-35B-A3B-NVFP4` Checkpoint（NVFP4 Routed Experts + BF16 非专家与 MTP + FP8 Host PLE），**不适配外部 AWQ/GPTQ/FP8 等第三方权重格式**。
  - **执行期全面挖掘 `sm_86` INT8 Tensor Core（238 TOPS，4x BF16 F32acc）**：
    1. **NVFP4 $\to$ Bit-Exact INT8**（$2 \times \text{FP4\_E2M1} \in \{-12\dots+12\}$ 零误差整数映射）走 INT8 TC（与 W4A16 同台实测择优）；
    2. **BF16 Linear 层加载期可选 On-the-Fly Per-Channel INT8 量化**（逐模块白名单控制精度，同时砍半固定权重带宽与加速长上下文 Prefill）；
    3. **INT8 KV Cache + INT8 TC `QK^T` Attention** + **Tiered Offloading（GPU VRAM $\leftrightarrow$ Host Pinned RAM $\leftrightarrow$ 可选 NVMe）**，联动 Qwen4 Sparse Indexer 支撑 256K~1M 超长上下文。
  - **唯一并行策略**：`Replicated Non-Experts + Zero-Dispatch EP=2 MoE + TP=2 LM Head + PP=2 ViT`（Phase 2 额外对比 `TP2 GDN/Attn` 变体）。
  - **唯一硬件目标**：`sm_86`（2×RTX 3080 20GB, PHB）+ CUDA 13.5。
  - **完整 Agentic & 多模态 Serving 体验**：`nanobind` + `/v1/messages` + `/v1/chat/completions` + `/v1/responses` + 图像多模态输入（Base64/URL）+ 原生 Qwen4 `<think>` 与 XML `<tool_call>` 流式解析，直接开箱对接 Claude Code 截图/代码全工作流。
- **暂不做（Out of Scope for P0）**：
  - 不适配外部非 NVFP4 量化格式权重（AWQ / GPTQ / GGUF / 外部 FP8 Checkpoint）。
  - 不做视频帧流与音频多模态路径（P0 聚焦静态图像 + 文本，满足截图/UI/图表等高频 Coding Agent 场景）。
  - 不做分布式多机通信、NCCL 依赖或通用动态图编译器。

---

## 4. Monorepo 多包目录组织与依赖反转规范

由于 **L1 / L2（Serving 前端与通用 Runtime）是长期稳定的共享基座**，而 **L3（具体模型实现）与 L4（具体硬件算子 / 通信后端）会随着新模型、新显卡平台和极限调优被高频重写或并行演进**，EdgeNG 采用 **多包 Monorepo（Multi-Package Workspace）+ SPI 依赖反转** 的工程组织方式，而非单一单体源码树。

### 4.1 包间依赖拓扑（严格单向，L1/L2 零反向依赖）

```text
  [共享稳定层 L1/L2]                               [可插拔/可重写层 L3/L4]

  edgeng-serve (L1) ──────▶ edgeng-core (L2 + SPI)
  (FastAPI + nanobind             ▲
   + 三大标准 API 协议            │  (实现 SPI 并自注册:
   + Codec 抽象接口)              │   IModelRunner / ICommunicator / BaseCodec)
                                  │
                ┌─────────────────┴─────────────────┐
                │                                   │
      edgeng-comm-pcie (L4)              edgeng-model-qwen4-moe (L3)
      (Zero-NCCL 双卡通信)               (C++ Runner + 权重重排 + PLE表
       └─ 未来: comm-nvlink               + 模型专属 Python Codec 插件!)
                                                    │
                                                    ▼ (按目标平台链接/分流)
                                         edgeng-kernels-sm86 (L4)
                                         (RTX 30系 NVFP4 MoE/GDN/SparseAttn)
                                          └─ 未来: kernels-sm89 / sm120
```

**核心隔离收益**：
1. **编译隔离**：高频调优或重写 `edgeng-kernels-sm86` 的 CUDA/PTX 核函数时，只重编 `libedgeng_kernels_sm86.so` 与其单算子基准，**完全不触发 `edgeng-core`、`edgeng-serve` 及 `nanobind` 重编译**。
2. **模型端到端内聚（C++ Runner + Python Codec 同包）**：每个模型包不仅包含 C++ 前向 Runner，还内聚它的专属 Python Codec（Chat Template、Special Token 规则、Tool Call 解析器）。`edgeng-serve` 只维护 Anthropic/OpenAI 标准协议与 `BaseChatEncoder`/`BaseStreamParser` 抽象，接入新模型时 L1/L2 零改动。
3. **动态/按需组合（Plugin / Preset）**：`edgeng-core` 通过 `ModelFactoryRegistry` 与 `CommFactoryRegistry`（支持启动期 `dlopen` 加载插件 `.so` 或 CMake Preset 显式装配）解耦具体实现，支持同一模型的不同优化版本（如 `qwen4_moe` 方案 A vs 方案 B、或未来 `sm86` vs `sm120` 变体）并行共存与同台 AB 压测。

### 4.2 目录结构全景

```text
edgeng/
├── CMakeLists.txt                       # 顶层 Workspace 编排（按 Preset 开关各模型/算子包）
├── CMakePresets.json                    # 构建预设（如 p0-sm86-qwen4, bench-kernels-only）
├── pyproject.toml                       # uv Python Workspace（统一管理 serve 与各模型 Codec 包）
├── docs/                                # 架构与专项设计文档
│   ├── ARCHITECTURE.md
│   ├── SERVING_AND_BINDING.md
│   ├── RUNTIME_AND_MEMORY.md
│   ├── KERNELS_AND_COMM.md
│   └── MOE_MTP_AND_PERF.md
│
├── packages/
│   ├── # ================= 共享稳定基座 (L2 / L1) =================
│   ├── core/                            # [Pkg: edgeng-core] C++20 通用 Runtime + SPI 契约
│   │   ├── CMakeLists.txt               # 产出: libedgeng_core.so
│   │   ├── include/edgeng/
│   │   │   ├── spi/                     # L2 <-> L3/L4 唯一稳定契约 (Header-Only ABI/SPI)
│   │   │   │   ├── types.h              # DType, TensorView, NVFP4WeightView, StepPlan
│   │   │   │   ├── model_runner.h       # IModelRunner + ModelFactoryRegistry
│   │   │   │   ├── comm.h               # ICommunicator + CommFactoryRegistry
│   │   │   │   └── kernel_ops.h         # 平台算子能力抽象（供模型包调用，屏蔽 SM 细节）
│   │   │   ├── memory/                  # StaticArena, UnifiedStatePool, TieredOffloadMgr (VRAM/RAM/SSD)
│   │   │   ├── runtime/                 # Scheduler, MtpController, WorkerGroup, GraphPool, Engine
│   │   │   └── io/                      # Safetensors mmap Reader, .edgeng_cache 权重缓存读写
│   │   ├── src/
│   │   └── tests/                       # 纯 Runtime 单元测试（使用 Mock Runner，免大模型秒跑）
│   │
│   ├── serve/                           # [Pkg: edgeng-serve] Python Serving 前端 + nanobind
│   │   ├── CMakeLists.txt               # 产出: _edgeng_ext.so (nanobind, 仅链接 edgeng_core)
│   │   ├── pyproject.toml               # 独立 Python 包定义
│   │   ├── csrc/
│   │   │   └── nanobind_module.cpp      # Engine / SamplingParams / TokenEvent / eventfd 绑定
│   │   ├── python/edgeng_serve/
│   │   │   ├── app.py                   # FastAPI/Starlette + AsyncIO eventfd 事件分发
│   │   │   ├── ir.py                    # 统一 CanonicalRequest / CanonicalDelta IR
│   │   │   ├── codec/                   # 模型无关 Codec 基类与插件注册表
│   │   │   │   ├── base.py              # BaseChatEncoder, BaseStreamParser
│   │   │   │   └── registry.py          # 按 model_type 动态加载模型包内的 Python Codec
│   │   │   └── api/
│   │   │       ├── anthropic_messages.py # /v1/messages + /v1/messages/count_tokens
│   │   │       ├── openai_chat.py        # /v1/chat/completions
│   │   │       └── openai_responses.py   # /v1/responses
│   │   └── tests/                       # 三大 API 协议/SSE 状态机单测（Mock Engine）
│   │
│   ├── # ================= 可插拔 / 可重写扩展层 (L4 / L3) =================
│   ├── comm/                            # [Domain: 通信后端包家族]
│   │   └── pcie_dual/                   # [Pkg: edgeng-comm-pcie] P0: 消费级双卡 Zero-NCCL
│   │       ├── CMakeLists.txt           # 产出: libedgeng_comm_pcie.so (注册到 CommRegistry)
│   │       ├── include/edgeng/comm/pcie_dual.h
│   │       ├── src/                     # Direct P2P AR, Host-Mapped SHM AR, Shared-Overlap Push/Wait
│   │       └── benchmarks/              # Phase 0 硬件底座与 4KB~256KB 通信微基准 (bench_hw_topo)
│   │   # (未来扩展: comm/nvlink/, comm/nccl/)
│   │
│   ├── kernels/                         # [Domain: 硬件平台算子包家族]
│   │   └── sm86/                        # [Pkg: edgeng-kernels-sm86] P0: RTX 30系专属 CUDA/PTX
│   │       ├── CMakeLists.txt           # 产出: libedgeng_kernels_sm86.so
│   │       ├── include/edgeng/kernels/sm86/
│   │       │   ├── nvfp4_moe.h          # Repack + NVFP4->INT8 TC & W4A16 Persistent Split-K MoE
│   │       │   ├── int8_linear.h        # On-the-Fly W8A8 INT8 TC GEMM + Fused Dynamic Act Quant
│   │       │   ├── gdn.h                # Gated DeltaNet Chunk-Prefill + Verify + Fast Commit
│   │       │   ├── sparse_attn.h        # INT8 KV + INT8 TC QK^T Sparse Full Attn + Indexer Top-2048
│   │       │   ├── mhc_ple.h            # mHC 4-Stream Hyper-Connection + PLE Conv/Gate 融合核
│   │       │   ├── vision.h             # ViT Bidirectional FlashAttn (d=72) + 2D RoPE + GELU_tanh
│   │       │   └── sampling.h           # TP2 LM Head (+ INT8 / Top-32K Trim) + Device Rejection Sampling
│   │       ├── src/                     # 独立 .cu 实现（可整包重写而不动上层）
│   │       └── benchmarks/              # Phase 1 ncu 单算子 Roofline 微基准
│   │   # (未来扩展: kernels/sm89/, kernels/sm120/)
│   │
│   └── models/                          # [Domain: 定制模型包家族]
│       └── qwen4_moe/                   # [Pkg: edgeng-model-qwen4-moe] P0 靶向模型全栈插件
│           ├── CMakeLists.txt           # 产出: libedgeng_model_qwen4_moe.so (注册到 ModelRegistry)
│           ├── pyproject.toml           # 轻量 Python Codec 插件包 (entry_point: edgeng.codecs)
│           ├── include/edgeng/models/qwen4_moe/
│           │   ├── config.h             # 精确映射 Qwen4 config.json / hf_quant_config.json
│           │   └── runner.h             # Qwen4MoERunner (实现 IModelRunner)
│           ├── src/
│           │   ├── weight_repacker.cu   # EP2/TP2 切分 + sm86 NVFP4 重排 + LMHead 高频行重排 + ViT PP2
│           │   ├── ple_host_table.cpp   # 20.48GB Host RAM N-gram 异步查表与 Layer 0 Overlap
│           │   ├── vision_encoder.cu    # 27L Qwen4 ViT + 2x2 Merger (PP2 对称切分 + 图像缓存)
│           │   ├── runner.cu            # 40L 混合前向 + 3D MRoPE + Zero-Dispatch EP2 + 1L MTP Rollout
│           │   └── plugin_register.cpp  # 注册工厂到 edgeng-core ModelFactoryRegistry
│           ├── python/edgeng_model_qwen4/
│           │   ├── chat_encoder.py      # Segmented Qwen4ChatEncoder + 图像占位展开 + Prefix 稳定化
│           │   ├── image_processor.py   # Qwen2VLImageProcessorFast 对齐预处理 + XXH3 图像哈希
│           │   └── stream_parser.py     # Token-ID <think> + Qwen4 XML <tool_call> 流式转 JSON
│           └── benchmarks/              # Phase 2 离线闭环、方案 A/B 对决、MTP K 扫描
│       # (未来扩展: models/<next_model>/)
│
└── tools/                               # 离线工具与端到端压测脚本
    ├── build_vocab_freq.py              # 生成 Top-32K 高频词表置换索引 (供 Draft LM Head)
    ├── repack_weights.py                # 离线预重排生成 .edgeng_cache（秒级冷启动）
    └── bench_claude_code.py             # Phase 3 Claude Code / Multi-Turn Agentic 压测工具
```

---

## 5. 专项设计文档导航

1. **[SERVING_AND_BINDING.md](file:///home/iori/workspace/edgeng/docs/SERVING_AND_BINDING.md)** — `nanobind` + `eventfd` 零拷贝异步绑定、Anthropic Messages / OpenAI Chat / OpenAI Responses 三协议统一 IR 与 SSE 状态机、模型插件化 Codec（Qwen4 Segmented Template & 流式 `<think>` / XML `<tool_call>` 解析器）、Claude Code 接入专项保障。
2. **[RUNTIME_AND_MEMORY.md](file:///home/iori/workspace/edgeng/docs/RUNTIME_AND_MEMORY.md)** — 精确到字节的 20GB 单卡显存账本、PLE Host RAM 异步查表与 Layer 0 Overlap、30 层 GDN State (61.5 MB/seq) 的低显存 MTP Verify 回滚方案、Sparse Indexer KV 管理、以及 CUDA 13.5 Conditional Graph 全图化执行。
3. **[KERNELS_AND_COMM.md](file:///home/iori/workspace/edgeng/docs/KERNELS_AND_COMM.md)** — `sm_86` 针对 `N=512, K=2048` 精确优化的 NVFP4 W4A16 Persistent MoE 核、GDN Linear Attention 核、Sparse Full Attention + Indexer + Sigmoid Gate 核、mHC Hyper-Connection 融合核、以及 4KB~24KB 极速 Zero-Dispatch EP2 AllReduce 协议。
4. **[MOE_MTP_AND_PERF.md](file:///home/iori/workspace/edgeng/docs/MOE_MTP_AND_PERF.md)** — 基于真实模型维度的 **微秒级理论 Roofline 逐层拆解**、MTP × EP2 专家负载不均与激活爆炸定量模型、Draft LM Head 词表裁剪方案、以及 Phase 0 ~ Phase 3 性能探索实验计划。
