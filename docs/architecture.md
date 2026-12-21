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
|  - C++ model backend (`libedgeng_model_<model>.so`, dlopen or static register)  |
|  - Parallel topology, weight repacking, prefix cache, and KV memory planner     |
|  - Rust codec crate (`rust/`, tokenizer, chat template, tool parser, CLI opts)  |
+---------------------------------------------------------------------------------+
                                       |
+---------------------------------------------------------------------------------+
| L4: Architecture Kernels & Comm Backends                                        |
|  - packages/kernels/<arch>/  (e.g. sm86; extensible to sm89, sm120)             |
|  - packages/comm/<backend>/  (e.g. pcie_dual; extensible to nvlink)             |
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
       │ (Rust codec trait)         │
       └────────┬───────────────────┴───────────────────┐
                │                                       │
     packages/models/<model>                 packages/comm/<backend>
     (C++ runner + memory planner +          (e.g. pcie_dual: Direct P2P /
      Rust codec crate under rust/)           host-mapped SHM)
                │
                ▼
     packages/kernels/<arch>
     (e.g. sm86)
```

包边界约束如下：
1. **单向依赖与可定制单二进制装配**：`packages/core/` 与 `packages/serve/` 不直接依赖任何模型专有逻辑、硬件架构代码或通信后端；交互限定在 SPI（`IServingBackend`、`IModelRunner`、`ICommunicator`、`ModelCodecPlugin`、`ModelCodec`）与 `model_options` 字符串键值表内。顶层 `Cargo.toml` + `bin/edgeng.rs` 作为统一构建入口，通过 Cargo features 自由组合模型（如 `model-qwen4-moe`）、消费级 GPU SM 架构（`sm86` / `sm89` / `sm120`，支持多架构 fatbin）和通信后端（如 `comm-pcie-dual`），由各层 `build.rs` 驱动 CMake + Ninja 静态编译 `.a` 并链接为单一自包含 `target/release/edgeng` 二进制（运行时零 `libedgeng_*.so` 依赖）。
2. **模型内聚**：单个模型包同时包含 C++ 推理后端与对应的 Rust Codec crate（`packages/models/<model>/rust/`，包含 tokenizer、chat template、tool call 解析、多模态预处理、模型专属 CLI 参数及内存估算器），新增模型无需修改 L1/L2。
3. **编译隔离**：修改 `packages/kernels/<arch>/` 仅重新编译对应的共享库与单算子测试/基准，不触发 `core` 或 `serve` 重编。

---

## 3. 目录结构

```text
edgeng/
├── CMakeLists.txt                           # 顶层构建编排与 LLVM clang-format 目标
├── CMakePresets.json                        # CMake 预设（如 p0-sm86）
├── Cargo.toml                               # Rust Workspace 与顶层薄 `edgeng` 二进制装配
├── bin/edgeng.rs                            # 按 Cargo feature 注册模型插件并启动 CLI
├── AGENTS.md                                # 语言、包边界、profiling 与提交规范
├── docs/                                    # 通用文档（根目录）+ 模型专项文档（子目录）
│   ├── architecture.md                      # 总体架构、多包边界与文档索引
│   ├── parallelism.md                       # 组件级并行规划、DeviceMesh 与边界转换设计
│   ├── runtime.md                           # 通用 C++20 Runtime、KV Pool 预分配与 CUDA Graph
│   ├── serving.md                           # 通用 Rust Serving、cxx 绑定、API 协议与分组 CLI
│   └── <model>/                             # 模型专项目录（如 qwen4_moe/）
│       ├── architecture.md                  # 模型结构、并行方案、状态管理与内存模型（架构无关）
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
    ├── kernels/
    │   └── sm86/                            # [L4] sm_86 CUDA/PTX 算子库
    └── models/
        └── qwen4_moe/                       # [L3] Qwen4-MoE C++ 后端与 Rust Codec crate (`rust/`)
```

---

## 4. 文档索引

### 通用文档（`docs/`）
1. [runtime.md](file:///home/iori/workspace/edgeng/docs/runtime.md) — C++20 Runtime Core、`IServingBackend` / `ICommunicator` SPI、连续批处理与自适应 MTP 调度、双阶段 GPU/Host KV Pool 预分配与自动 `max_seq_len` 推导、分层 offloading 与 `CudaGraphPool`。
2. [serving.md](file:///home/iori/workspace/edgeng/docs/serving.md) — Rust `cxx` + Tokio `AsyncFd(eventfd)` 异步桥接、Anthropic Messages / OpenAI Chat / OpenAI Responses 协议适配、`ModelCodecPlugin` 插件 SPI、Hugging Face Hub 自动下载、分组子命令 CLI（`edgeng serve | inspect | bench`）及 agent harness 协议行为。
3. [parallelism.md](file:///home/iori/workspace/edgeng/docs/parallelism.md) — 组件级并行规划（`ParallelPlan`）、`DeviceMesh` / `CommGroup`、Init 期静态解析为 `RankShardDesc` 以及零热路径开销的边界转换演进设计。

### 模型专项文档（`docs/<model>/`）
- `docs/qwen4_moe/`
  1. [qwen4_moe/architecture.md](file:///home/iori/workspace/edgeng/docs/qwen4_moe/architecture.md) — Qwen4-35B-A3B-NVFP4 模块维度、Plan-B（TP2+EP2）切分与显存模型、Host RAM PLE 异步查表、30 层 GDN 的 MTP 回滚与双层 GPU+Host prefix cache、双阶段 KV 预算计算及 `--qwen4-*` 插件选项。
  2. [qwen4_moe/codec.md](file:///home/iori/workspace/edgeng/docs/qwen4_moe/codec.md) — Qwen4 特殊 token 表、分段编码器、基于 token ID 的 `<think>` 与 XML `<tool_call>` 流式 JSON 解析器、图像预处理与 3D MRoPE。
  3. [qwen4_moe/sm86.md](file:///home/iori/workspace/edgeng/docs/qwen4_moe/sm86.md) — `qwen4_moe` 在 `sm_86`（`2 × RTX 3080 20GB`）上的算子与 `pcie_dual` 通信实现，以及单算子 `ncu`/`nsys` Roofline 分析、双卡端到端基准、Claude Code 实测与 KV Pool 预算验证数据。
