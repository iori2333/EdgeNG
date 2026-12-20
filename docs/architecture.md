# EdgeNG 总体架构

EdgeNG 是面向消费级 GPU 的 C++20 + CUDA LLM 推理引擎，运行时不依赖 PyTorch 或 NCCL。系统将稳定的通用基础设施（Serving 前端与 Runtime Core）与可独立替换、重写的专化扩展（模型实现、硬件算子、通信后端）分离，通过单向 SPI 降低耦合。

---

## 1. 分层结构

```text
+---------------------------------------------------------------------------------+
| L1: Python Serving Frontend (packages/serve, FastAPI/Starlette + AsyncIO)       |
|  - Protocol Adapters:                                                           |
|      * Anthropic Messages API (/v1/messages, /v1/messages/count_tokens)         |
|      * OpenAI Chat Completions API (/v1/chat/completions)                       |
|      * OpenAI Responses API (/v1/responses)                                     |
|  - CanonicalRequest / CanonicalDelta IR & SSE state machine                     |
|  - Grouped plugin-aware CLI (`edgeng serve | inspect | bench`)                  |
|  - Model Codec SPI (`BaseModelCodec` / `BaseStreamParser`)                      |
+---------------------------------------------------------------------------------+
                                       | nanobind (zero-copy ndarray / Linux eventfd)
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
|  - Python codec plugin (tokenizer, chat template, tool parser, CLI options)     |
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

EdgeNG 采用多包 workspace 与单向 SPI 依赖反转：

```text
  [Shared layers L1 / L2]                           [Specialized layers L3 / L4]

  packages/serve (L1) ──────▶ packages/core (L2 + SPI)
  (FastAPI + nanobind               ▲
   + API adapters + CLI             │  implement & register SPI:
   + BaseModelCodec SPI)            │  IServingBackend / IModelRunner / ICommunicator
                                    │
                ┌───────────────────┴───────────────────┐
                │                                       │
     packages/comm/<backend>                 packages/models/<model>
     (e.g. pcie_dual: Direct P2P /           (C++ runner + memory planner + weight repack
      host-mapped SHM)                        + Python codec & model-specific CLI options)
                                                        │
                                                        ▼
                                             packages/kernels/<arch>
                                             (e.g. sm86)
```

包边界约束如下：
1. **单向依赖**：`packages/core/` 与 `packages/serve/` 不直接依赖任何模型专有逻辑、硬件架构代码或通信后端，交互限定在 SPI（`IServingBackend`、`IModelRunner`、`ICommunicator`、`BaseModelCodec`）与 `model_options` 字符串键值表内。
2. **模型内聚**：单个模型包同时包含 C++ 推理后端与对应的 Python Codec（tokenizer、chat template、tool call 解析、多模态预处理、模型专属 CLI 参数及内存估算器），新增模型无需修改 L1/L2。
3. **编译隔离**：修改 `packages/kernels/<arch>/` 仅重新编译对应的共享库与单算子测试/基准，不触发 `core` 或 `serve` 重编。

---

## 3. 目录结构

```text
edgeng/
├── CMakeLists.txt                           # 顶层构建编排与 LLVM clang-format 目标
├── CMakePresets.json                        # CMake 预设（如 p0-sm86）
├── AGENTS.md                                # 语言、包边界、profiling 与提交规范
├── docs/                                    # 通用文档（根目录）+ 模型专项文档（子目录）
│   ├── architecture.md                      # 总体架构、多包边界与文档索引
│   ├── parallelism.md                       # 组件级并行规划、DeviceMesh 与边界转换设计
│   ├── runtime.md                           # 通用 C++20 Runtime、KV Pool 预分配与 CUDA Graph
│   ├── serving.md                           # 通用 nanobind 绑定、API 协议与分组 CLI
│   └── <model>/                             # 模型专项目录（如 qwen4_moe/）
│       ├── architecture.md                  # 模型结构、并行方案、状态管理与内存模型（架构无关）
│       ├── codec.md                         # 模板编码、流式解析与多模态预处理（架构无关）
│       └── sm<arch>.md                      # 特定 SM 架构上的算子实现与实测记录（如 sm86.md）
│
└── packages/
    ├── core/                                # [L2] libedgeng_core.so（Runtime Core + SPI）
    │   ├── include/edgeng/
    │   │   ├── spi/                         # types.h, comm.h, model_runner.h, serving_engine.h
    │   │   ├── memory/                      # StaticArena, UnifiedStatePool
    │   │   ├── runtime/                     # AsyncServingEngine, Scheduler, MtpController, WorkerGroup, GraphPool
    │   │   └── io/                          # Safetensors mmap reader
    │   ├── src/
    │   └── tests/
    ├── serve/                               # [L1] _edgeng_ext + edgeng_serve + `edgeng` CLI
    │   ├── pyproject.toml                   # console_scripts: edgeng = edgeng_serve.cli:main
    │   ├── csrc/nanobind_module.cpp         # nanobind + eventfd 绑定（仅链接 edgeng_core）
    │   ├── python/edgeng_serve/
    │   │   ├── app.py                       # FastAPI 应用与路由注册
    │   │   ├── async_engine.py              # AsyncIO eventfd 桥接封装
    │   │   ├── cli.py                       # 分组子命令 CLI (`serve | inspect | bench`)
    │   │   ├── codec_base.py                # BaseModelCodec / BaseStreamParser SPI 与插件发现
    │   │   ├── ir.py                        # CanonicalRequest / CanonicalDelta IR
    │   │   └── adapters/                    # anthropic.py, openai_chat.py, openai_responses.py
    │   ├── benchmarks/                      # 低并发端到端与 prefix cache 基准
    │   └── tests/
    ├── comm/
    │   └── pcie_dual/                       # [L4] 消费级双卡通信后端（无 NCCL 依赖）
    ├── kernels/
    │   └── sm86/                            # [L4] sm_86 CUDA/PTX 算子库
    └── models/
        └── qwen4_moe/                       # [L3] Qwen4-MoE C++ 后端与 Python Codec 插件
```

---

## 4. 文档索引

### 通用文档（`docs/`）
1. [runtime.md](file:///home/iori/workspace/edgeng/docs/runtime.md) — C++20 Runtime Core、`IServingBackend` / `ICommunicator` SPI、连续批处理与自适应 MTP 调度、双阶段 GPU/Host KV Pool 预分配与自动 `max_seq_len` 推导、分层 offloading 与 `CudaGraphPool`。
2. [serving.md](file:///home/iori/workspace/edgeng/docs/serving.md) — `nanobind` + `eventfd` 异步桥接、Anthropic Messages / OpenAI Chat / OpenAI Responses 协议适配、`BaseModelCodec` 插件 SPI、分组子命令 CLI（`edgeng serve | inspect | bench`）及 agent harness 协议行为。
3. [parallelism.md](file:///home/iori/workspace/edgeng/docs/parallelism.md) — 组件级并行规划（`ParallelPlan`）、`DeviceMesh` / `CommGroup`、Init 期静态解析为 `RankShardDesc` 以及零热路径开销的边界转换演进设计。

### 模型专项文档（`docs/<model>/`）
- `docs/qwen4_moe/`
  1. [qwen4_moe/architecture.md](file:///home/iori/workspace/edgeng/docs/qwen4_moe/architecture.md) — Qwen4-35B-A3B-NVFP4 模块维度、Plan-B（TP2+EP2）切分与显存模型、Host RAM PLE 异步查表、30 层 GDN 的 MTP 回滚与双层 GPU+Host prefix cache、双阶段 KV 预算计算及 `--qwen4-*` 插件选项。
  2. [qwen4_moe/codec.md](file:///home/iori/workspace/edgeng/docs/qwen4_moe/codec.md) — Qwen4 特殊 token 表、分段编码器、基于 token ID 的 `<think>` 与 XML `<tool_call>` 流式 JSON 解析器、图像预处理与 3D MRoPE。
  3. [qwen4_moe/sm86.md](file:///home/iori/workspace/edgeng/docs/qwen4_moe/sm86.md) — `qwen4_moe` 在 `sm_86`（`2 × RTX 3080 20GB`）上的算子与 `pcie_dual` 通信实现，以及单算子 `ncu`/`nsys` Roofline 分析、双卡端到端基准、Claude Code 实测与 KV Pool 预算验证数据。
