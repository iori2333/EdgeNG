# EdgeNG 总体架构

EdgeNG 是面向消费级 GPU 的 C++20 + CUDA + Rust LLM 推理引擎，运行时不依赖 PyTorch、NCCL 或 Python。系统将稳定的通用基础设施（Rust Serving 前端与 C++20 Runtime Core）与可独立替换、重写的专化扩展（模型实现、硬件算子、通信后端）分离，通过单向 SPI 降低耦合。

---

## 1. 分层结构

```text
+---------------------------------------------------------------------------------+
| L1: Rust Serving Frontend (packages/serve, Axum + Tokio)                        |
|  - Protocol Adapters:                                                           |
|      * Anthropic Messages API (/v1/messages, /v1/messages/count_tokens)         |
|      * OpenAI Chat Completions API (/v1/chat/completions)                       |
|      * OpenAI Responses API (/v1/responses)                                     |
|  - CanonicalRequest / CanonicalDelta IR, RAII disconnect cancel & SSE driver    |
|  - Grouped plugin-aware CLI (`edgeng serve | inspect | bench`) + HF Hub loader  |
|  - Model Codec SPI (`ModelCodecPlugin` / `ModelCodec` / `StreamParser`)         |
+---------------------------------------------------------------------------------+
                                       | cxx crate (C++20 bridge / Tokio AsyncFd eventfd)
+---------------------------------------------------------------------------------+
| L2: C++20 Runtime Core (packages/core, libedgeng_core.so)                       |
|  +-----------------------+  +------------------------+  +---------------------+ |
|  | AsyncServingEngine    |  | SpeculativeScheduler   |  | UnifiedStatePool    | |
|  | - Event ring buffer   |  | - Continuous batching  |  | - Paged KV & Radix  | |
|  | - eventfd notification|  | - Adaptive MTP K(B)    |  | - Tiered offloading | |
|  | - Cancellation        |  | - thinking_budget cap  |  |   (VRAM / Host RAM) | |
|  +-----------------------+  +------------------------+  +---------------------+ |
|  +-----------------------+  +------------------------+  +---------------------+ |
|  | WorkerGroup (1:1 GPU) |  | CudaGraphPool          |  | StaticArena & IO    | |
|  | - Per-GPU worker thr  |  | - Whole-step graphs    |  | - Two-phase planner | |
|  | - Async CUDA streams  |  | - CUDA 13.5 WHILE node |  | - Safetensors mmap  | |
|  +-----------------------+  +------------------------+  +---------------------+ |
+---------------------------------------------------------------------------------+
                                       | SPI (IServingBackend / IModelRunner / ICommunicator)
+---------------------------------------------------------------------------------+
| L3: Model Packages (packages/models/<model>/)                                   |
|  - Unified C++ models target (`edgeng_models`, auto-discovers all models)       |
|  - Arch- & quant-agnostic templated engine (`Qwen4EngineImpl<KernelsT, Qwen4T>`)|
|  - Model-specific SM backends (`src/arch/<sm>/` + `Sm<N>Qwen4Backend final`)    |
|  - Rust codec crate (`rust/`, tokenizer, chat template, tool parser, CLI opts)  |
+---------------------------------------------------------------------------------+
                                       | Compile-time devirtualized `final` backends & Comm SPI
+---------------------------------------------------------------------------------+
| L4: Architecture Kernels & Comm Backends                                        |
|  - packages/kernels/         (unified `include/` + `src/{common,arch/<sm>}/`)   |
|  - packages/comm/<backend>/  (e.g. pcie_dual; extensible to nvlink / multi-GPU) |
+---------------------------------------------------------------------------------+
```

---

## 2. 多包组织与依赖方向

EdgeNG 采用多包 workspace（CMake + Cargo）与单向 SPI 依赖反转：

```text
  [Shared layers L1 / L2]                           [Specialized layers L3 / L4]

  packages/serve (L1) ──────▶ packages/core (L2 + SPI)
  (Axum + cxx + CLI                 ▲
   + ModelCodec SPI)                │  implement & register SPI:
       ▲                            │  IServingBackend / IModelRunner / ICommunicator
       │ (Rust codec trait)         ├──────────────────────────────────────┐
       │                            │                                      │
       │            packages/kernels/ (edgeng::kernels)          packages/comm/<backend>/
       │             ├─ include/       (KernelTraits concept + 模块化能力基类 + arch/<sm>.h)
       │             ├─ src/common/    (跨全 SM 基础设施 + 纯 BF16/FP32 sampling.cu)
       │             └─ src/arch/<sm>/ (sm86 INT8 / sm89 FP8 / sm120 FP4 final 后端实现)
       │                     ▲
       └────────┬────────────┘
                │ (dispatch_arch 返回具体 final 后端对象，编译期彻底去虚化)
     packages/models/<model>/
      ├─ include/ & src/       (架构与量化格式无关的模板引擎，仅 init() 派发一次)
      ├─ src/arch/<sm>/        (模型专属 SM final 后端实现，继承 <Model>BackendBase)
      └─ rust/                 (Rust Codec crate)
```

包边界约束如下：
1. **单向依赖与按架构装配单二进制**：`packages/core/` 与 `packages/serve/` 不直接依赖任何模型专有逻辑、硬件架构代码或通信后端；交互限定在 SPI（`IServingBackend`、`IModelRunner`、`ICommunicator`、`ModelCodecPlugin`、`ModelCodec`）与 `model_options` 字符串键值表内。顶层 `Cargo.toml` + `build.rs` + `bin/edgeng.rs` 作为统一构建入口，默认自动编入全部已支持模型，仅通过 Cargo features 选择目标消费级 GPU SM 架构（`sm86` / `sm89` / `sm120`，支持多架构 fatbin），由 `edgeng-core-ffi` 与顶层 `build.rs` 驱动 CMake + Ninja 静态编译 `libedgeng_core.a`、`libedgeng_models.a`、`libedgeng_kernels.a` 与 `libedgeng_comm_*.a` 并链接为单一自包含 `target/release/edgeng` 二进制（运行时零 `libedgeng_*.so` 依赖）。
2. **模型内聚与同族单向复用**：每个模型子目录同时包含 C++ 推理实现、可选 SM 特化算子（`src/arch/<sm>/`）与纯 Rust Codec crate（`packages/models/<model>/rust/`，无 `build.rs`），新增模型无需修改 L1/L2 或 CMake 列表。单一 `packages/models/CMakeLists.txt` 通过 `file(GLOB ... CONFIGURE_DEPENDS)` 自动发现全部模型子目录并编入统一的 `edgeng_models` 目标，同族共享源码（如 `qwen3_5/src/vision_encoder.cu`）天然只编一次、零重复符号；纯 Rust Codec crate 之间（如 `qwen4_moe → qwen3_5`）直接单向 import。
3. **编译隔离**：`packages/kernels/` 与 `packages/models/<model>/` 在各自包内维护公开 `include/` 与 `src/{common,arch/<sm>}/` 分层，不污染 `packages/core/`；修改算子实现不触发 `core` 或 `serve` 重编。

### 2.1 L3（模型）与 L4（架构算子）解耦规范

为避免过度拆包，同时防止模型层与特定 SM 架构或特定量化计算格式（如 `sm_86` 的 INT8、`sm_89` 的 FP8、`sm_120` 的原生硬件 FP4）强耦合，算子组织遵循**内聚单包 + 格式无关接口 + 双维度归属准则**：

| 归属位置 | 判定标准 | 典型内容与硬性约束 |
| :--- | :--- | :--- |
| **`packages/kernels/include/`** | 跨模型共享的编译期分发契约（轻量 `KernelTraits` `concept` + 按能力拆分的精简基类）与按 SM 隔离的 `final` 后端声明 | `types.h`（`KernelTraits` 仅约束 `kSm`/`kName`/`LinearWeight`/`QuantAct`）、`backend.h`（`LinearOpsBase<TraitsT>`，含 `static constexpr arch_name()/sm_arch()` 及核心量化线性层/BF16 与 FP8 权重加载/RMSNorm 契约）、`nvfp4_linear.h`（独立能力基类 `Nvfp4LinearOpsBase<TraitsT>`，稠密 NVFP4 线性与融合 SwiGLU）、`moe.h`（独立能力基类 `Nvfp4MoeOpsBase<TraitsT>`）、`gdn.h`（独立能力基类 `GdnOpsBase<TraitsT>`）、`paged_attn.h`（独立能力基类 `PagedAttnOpsBase<TraitsT>`，通用稠密 GQA Paged Attention）、`sampling.h`（跨 SM 通用 BF16/FP32 采样自由函数）、`dispatch.h`（`dispatch_arch`）；各 SM 专属强类型权重/激活仅写在各自 `include/edgeng/kernels/arch/<sm>.h` 中，**通用头零 `int8` / 零 `void*` 擦除 / 不堆积窄用途特殊算子** |
| **`packages/kernels/src/common/`** | 真正跨 `sm86 / sm89 / sm120` 复用的基础设施与纯 BF16/FP32 通用核 | `arch_info.cpp`（SM 查询）与 `sampling.cu`（架构无关的 `tp2_local_topk` / `tp2_merge_and_mtp_sample`）；**不放仅限特定代际的软件回退（如 NVFP4 软件解包/LUT 仅 `sm86`/`sm89` 需要，`sm120` 走硬件 FP4 Tensor Core，不进入 `common/`）** |
| **`packages/kernels/src/arch/<sm>/`** | **跨模型家族可复用**且绑定特定 SM 计算路径与格式的 `final` 后端实现 | - `sm86/`：`Sm86KernelBackend final`（W8A8 INT8 Linear 含 FP8 权重加载、Dense NVFP4→INT8 Linear/SwiGLU、NVFP4→INT8 MoE、GDN、Dense GQA Paged INT8 KV Attention、Router）<br>- `sm89/`（规划）：`Sm89KernelBackend final`（W8A8 FP8 Linear、NVFP4→FP8 Linear & MoE、FP8 KV Paged Attention）<br>- `sm120/`（规划）：`Sm120KernelBackend final`（FP8/原生硬件 NVFP4 Linear & MoE + TMA，零软件 LUT） |
| **`packages/models/<model>/src/`** | 模型自身逻辑与**架构及量化格式无关**的通用模板引擎与纯 BF16/FP32 核 | Config、ParallelPlan、模板化权重加载与推理引擎（`EngineImpl<KernelsT, ModelBackendT>`）、Prefix Cache、Host 表管理、纯 BF16/FP32/索引核（如 `qwen4_ops.cu`）；**严禁**引用 `Sm86`、裸写特定 SM MMA/TMA/`cp.async` PTX 或硬编码 `int8_t` 线性权重/激活 |
| **`packages/models/<model>/src/arch/<sm>/`** | **单模型专属结构/形状/布局**且绑定特定 SM 与量化格式的 `final` 后端实现 | 如模型特有的多流残差量化融合、特化维度的低比特草稿头、强绑定模型布局的稀疏索引注意力、架构相关 DFlash2 算子；通过 `Sm<N><Model>Backend final : public <Model>BackendBase<Sm<N>KernelBackend, Sm<N><Model>Traits>`（`Traits` 受 `<Model>Traits` `concept` 约束）向 `src/` 提供零虚表开销的编译期能力 |

**编译期去虚化分发与多架构共存约定**：
1. **模块化能力基类 + `override` + `final` + 轻量 `Traits` `concept`（无算子级函数指针与大 concept 重复声明）**：`packages/kernels/` 与 `packages/models/<model>/` 使用轻量 `KernelTraits` / `<Model>Traits` `concept` 约束关联类型与编译期元数据（`static constexpr arch_name()/sm_arch()` 直接由基类从 `TraitsT` 给出，无需 `override`），各算子族拆分为精简独立的能力基类（`LinearOpsBase` / `Nvfp4LinearOpsBase` / `Nvfp4MoeOpsBase` / `GdnOpsBase` / `PagedAttnOpsBase` / `Qwen4BackendBase`），具体 SM 后端类以 `override` 实现并标记 `final`。`dispatch_arch` / `dispatch_*_arch` 直接将具体 `final` 类对象传入泛型 lambda，编译器在单态化阶段彻底去虚化为直接函数调用——**零虚表开销、零函数指针表、零 `void*` 擦除**。模型对外非模板句柄（如 `Qwen35Engine`、`Qwen4DualGpuEngine`）仅在 `init()` 期派发一次构造具体后端实例。
2. **多文件并行编译与单库内按 `arch/<sm>` 隔离 `CUDA_ARCHITECTURES`**：模型侧大型 `.cu` 源文件通过底部显式模板实例化宏（`EDGENG_FOR_EACH_QWEN4_ARCH`）按已启用 SM 编译（单 SM 预设如 `p0-sm86` 仅实例化一次，零编译膨胀）；`packages/kernels/CMakeLists.txt` 与 `packages/models/CMakeLists.txt` 内部将每个 `src/arch/<sm>/` 编译为独立 OBJECT 目标并仅传入兼容的 SM 子集，最终分别打包为单一 `edgeng::kernels` 与 `edgeng::models` 库。若某模型存在硬性架构限制，可在模型目录放置 `<model>/arch.cmake` 声明 `EDGENG_MODEL_ARCHS_<model>`：目标架构交集为空时 CMake 自动跳过该模型，多架构 fatbin 下为真子集时自动按子集 `CUDA_ARCHITECTURES` 编译；同时模型派发入口使用 C++20 `if constexpr` 守卫（缺失对应 SM 后端时跳过实例化并在运行期返回清晰错误），`edgeng --version` 与 `edgeng serve` 动态依据 `ServingBackendRegistry::list_backends()` 感知实际已编译后端。
3. **跨卡小包同步统一归口 `packages/comm/`**：TP 词表 Top-K 候选包交换等跨卡同步原语统一收口至 `ICommunicator::all_gather_small()`，不在模型层私自维护重复的 P2P/Host-SHM `release/acquire` 同步代码。

---

## 3. 目录结构

```text
edgeng/
├── CMakeLists.txt                           # 顶层构建编排（per-target CUDA_ARCHITECTURES）与 clang-format 目标
├── CMakePresets.json                        # CMake 预设（如 p0-sm86）
├── Cargo.toml                               # Rust Workspace 与顶层薄 `edgeng` 二进制装配
├── bin/edgeng.rs                            # 按 Cargo feature 注册模型插件并启动 CLI
├── AGENTS.md                                # 语言、包边界、profiling 与提交规范
├── docs/                                    # 通用文档（根目录）+ 模型专项文档（子目录）
│   ├── architecture.md                      # 总体架构、多包边界、L3/L4 算子归属规范与文档索引
│   ├── parallelism.md                       # 组件级并行规划、DeviceMesh 与边界转换设计
│   ├── runtime.md                           # 通用 C++20 Runtime、KV Pool 预分配与 CUDA Graph
│   ├── serving.md                           # 通用 Rust Serving、cxx 绑定、API 协议与分组 CLI
│   └── <model>/                             # 模型专项目录（如 qwen4_moe/）
│       ├── architecture.md                  # 模型结构、并行方案、状态管理、内存模型与算子边界（架构无关）
│       ├── codec.md                         # 模板编码、流式解析与多模态预处理（架构无关）
│       └── sm<arch>.md                      # 特定 SM 架构上的算子实现与实测记录（如 sm86.md）
│
└── packages/
    ├── core/                                # [L2] libedgeng_core.so（Runtime Core + SPI）
    │   ├── include/edgeng/
    │   │   ├── spi/                         # types.h, comm.h, model_runner.h, serving_engine.h, parallel.h
    │   │   ├── memory/                      # StaticArena, UnifiedStatePool
    │   │   ├── runtime/                     # AsyncServingEngine, Scheduler, WorkerGroup, GraphPool
    │   │   └── io/                          # Safetensors mmap reader
    │   ├── src/
    │   └── tests/
    ├── serve/                               # [L1] edgeng-serve + edgeng-core-ffi (`cxx`)
    │   ├── ffi/                             # edgeng-core-ffi：cxx + C++20 shim（build.rs 静态构建并链接 edgeng_core）
    │   ├── src/
    │   │   ├── app.rs                       # Axum 应用与路由注册
    │   │   ├── engine.rs                    # Tokio AsyncFd(eventfd) 桥接与 RAII 取消流
    │   │   ├── runner.rs                    # CanonicalRequest -> CanonicalDelta 流式驱动
    │   │   ├── codec.rs                     # ModelCodecPlugin / ModelCodec / StreamParser SPI 与注册表
    │   │   ├── hf.rs                        # Hugging Face Hub 模型解析与断点续传下载器
    │   │   ├── ir.rs                        # CanonicalRequest / CanonicalDelta IR
    │   │   ├── adapters/                    # anthropic.rs, openai_chat.rs, openai_responses.rs
    │   │   ├── cli/                         # 分组子命令 CLI (`serve | inspect | bench`)
    │   │   └── bench.rs                     # 纯 Rust 低并发端到端与 prefix cache 基准
    │   └── tests/
    ├── comm/
    │   └── pcie_dual/                       # [L4] 消费级双卡通信后端（无 NCCL 依赖）
    ├── kernels/                             # [L4] 统一算子包（edgeng::kernels）
    │   ├── include/edgeng/kernels/          # KernelTraits、模块化能力基类、sampling.h、dispatch.h 及 arch/<sm>.h
    │   ├── src/
    │   │   ├── common/                      # 跨全 SM 基础设施（arch_info.cpp）与通用 BF16 采样（sampling.cu）
    │   │   └── arch/<sm>/                   # 各 SM `final` 后端实现（sm86 INT8；规划 sm89 FP8 / sm120 FP4）
    │   ├── tests/ & benchmarks/
    └── models/                              # [L3] 单一 CMakeLists.txt 自动发现全部模型并聚合为 `edgeng_models`
        ├── CMakeLists.txt                   # 自动发现模型目录 + GLOB + 按 SM 过滤 OBJECT 库
        ├── qwen3_5/                         # Qwen3.5 Dense、Qwen 家族共享 27L ViT 与公共纯 Rust Codec 模块
        │   ├── include/ & src/              # 架构无关模板引擎、并行规划、Prefix Cache、vision_encoder.cu
        │   ├── rust/                        # `edgeng-model-qwen3_5`（纯 Rust，唯一 tokenizer/stream_parser/image_processor）
        │   └── tests/ & benchmarks/
        └── qwen4_moe/                       # Qwen4-MoE（单向复用 qwen3_5 ViT 源文件与公共纯 Rust Codec）
            ├── include/ & src/              # 架构与量化格式无关的模板引擎、并行规划、Prefix Cache、qwen4_ops.cu
            ├── src/arch/<sm>/               # 模型专属 SM `final` 后端实现（如 sm86/，继承 Qwen4BackendBase）
            ├── rust/                        # `edgeng-model-qwen4`（纯 Rust，import qwen3_5 公共模块）
            └── tests/ & benchmarks/
```

---

## 4. 文档索引

### 通用文档（`docs/`）
1. [runtime.md](runtime.md) — C++20 Runtime Core、`IServingBackend` / `ICommunicator` SPI、连续批处理与自适应 MTP 调度、双阶段 GPU/Host KV Pool 预分配与自动 `max_seq_len` 推导、分层 offloading 与 `CudaGraphPool`。
2. [serving.md](serving.md) — Rust `cxx` + Tokio `AsyncFd(eventfd)` 异步桥接、Anthropic Messages / OpenAI Chat / OpenAI Responses 协议适配、`ModelCodecPlugin` 插件 SPI、Hugging Face Hub 自动下载、分组子命令 CLI（`edgeng serve | inspect | bench`）及 agent harness 协议行为。
3. [parallelism.md](parallelism.md) — 组件级并行规划（`ParallelPlan`）、`DeviceMesh` / `CommGroup`、Init 期静态解析为 `RankShardDesc` 以及零热路径开销的边界转换演进设计。

### 模型专项文档（`docs/<model>/`）
- `docs/qwen3_5/`
  1. [qwen3_5/architecture.md](qwen3_5/architecture.md) — Qwen3.5 Dense（`RadixArk/Qwen3.8-27B-NVFP4`）结构与混合精度布局、TP2 并行方案、统一物理页池 Prefix Cache、内置 1L MTP、L4 算子扩展与 Qwen 家族单向共享约定。
  2. [qwen3_5/codec.md](qwen3_5/codec.md) — Qwen 家族共享双格式 BPE Tokenizer（`tokenizer.json` / `tiktoken.model`）、Qwen3.5 模板编码、XML `<tool_call>` 流式解析器、图像预处理及纯 Rust crate 单向复用约定。
  3. [qwen3_5/sm86.md](qwen3_5/sm86.md) — `qwen3_5` 在 `sm_86`（`2 × RTX 3080 20GB`）上的 Dense NVFP4 / FP8→W8A8 / Dense GQA Paged Attention 算子方案，以及四轮 `ncu`/`nsys` Roofline 调优与双卡端到端实测数据。
- `docs/qwen4_moe/`
  1. [qwen4_moe/architecture.md](qwen4_moe/architecture.md) — Qwen4-35B-A3B-NVFP4 模块维度、Plan-B（TP2+EP2）切分与显存模型、Host RAM PLE 异步查表、30 层 GDN 的 MTP 回滚与双层 GPU+Host prefix cache、双阶段 KV 预算计算及 `--qwen4-*` 插件选项。
  2. [qwen4_moe/codec.md](qwen4_moe/codec.md) — Qwen4 模板编码器及从 `edgeng-model-qwen3_5` 单向复用的特殊 token 表、流式解析器与图像预处理协同。
  3. [qwen4_moe/sm86.md](qwen4_moe/sm86.md) — `qwen4_moe` 在 `sm_86`（`2 × RTX 3080 20GB`）上的算子与 `pcie_dual` 通信实现，以及单算子 `ncu`/`nsys` Roofline 分析、双卡端到端基准、Claude Code 实测与 KV Pool 预算验证数据。
