# EdgeNG

EdgeNG is a C++20, CUDA, and Rust LLM inference engine designed for consumer GPUs without PyTorch, NCCL, or Python runtime dependencies. It separates a stable, model- and architecture-agnostic serving/runtime core from pluggable model, kernel, and communication packages via one-way SPI interfaces.

---

## Key Features

- **Pluggable Kernel & Model Extensions (`packages/kernels/`, `packages/models/<model>/`)**
  - Unified kernel package (`include/` + `src/{common,arch/<sm>}/`) with compile-time devirtualized `final` architecture backends and optional model-local SM specializations.
  - Fused quantized compute kernels, hybrid recurrent/attention sequence operators, speculative decoding, and whole-step CUDA Graph capture.
- **Zero-NCCL Pluggable Communication (`packages/comm/<backend>/`)**
  - Multi-GPU communicator backends supporting direct P2P or host-mapped shared memory over consumer PCIe topologies without P2P, designed for CUDA Graph replay, compute/communication overlap, and fused collective epilogues.
- **Unified Paged KV Pool & Two-Tier Prefix Cache (`packages/core/`)**
  - Two-phase memory planner supporting explicit per-GPU `--max-vram` and `--host-kv-cache-size` budgets with automatic `effective_max_seq_len` derivation.
  - Active batch slots and GPU prefix cache share one unified physical paged KV pool (zero-copy GPU prefix hits); cold pages and recurrent snapshots spill to Tier-2 pinned Host RAM via asynchronous dual-stream D2H/H2D pipelining.
- **Component-Scoped Parallelism (`ParallelPlan` & `DeviceMesh`)**
  - Declarative JSON (`--parallel-plan`) and CLI (`--parallel`) sharding per model component (tensor, expert, pipeline, data, replicated, and host-offloaded placement), compiled once during initialization into zero-overhead rank descriptors.
- **Multi-Protocol Async Serving Frontend (`packages/serve/`)**
  - Pure-Rust (`axum` + `tokio`) frontend with a `cxx` C++20 bridge and Linux `eventfd` (`tokio::io::unix::AsyncFd`) notification — zero Python runtime dependencies and zero host polling overhead.
  - Compatible with Anthropic Messages (`/v1/messages`, `/v1/messages/count_tokens`), OpenAI Chat Completions (`/v1/chat/completions`), and OpenAI Responses (`/v1/responses`), including reasoning/effort controls, streaming tool calls, multimodal image inputs, and coding-agent harness integration.
  - Native Hugging Face Hub resolution in `edgeng serve` / `edgeng inspect`: accepts local paths or repo IDs (`org/repo`, `org/repo@rev`, `hf://org/repo`) with resumable downloads sharing the standard HF Hub cache layout.
  - Continuous batching, chunked-prefill interleaving with active decode steps, startup warmup, immediate RAII cancellation on client disconnect, and graceful `SIGINT`/`SIGTERM` shutdown.

---

## Architecture & Workspace Layout

```text
Cargo.toml / bin/edgeng.rs # Workspace root & feature-gated `edgeng` binary assembly
packages/
├── serve/                # [L1] Rust Axum adapters, cxx + eventfd bridge (`ffi/`), grouped CLI & bench
├── core/                 # [L2] C++20 runtime, SPI headers, AsyncServingEngine, WorkerGroup, GraphPool
├── models/
│   └── <model>/          # [L3] Pluggable model C++ backend, optional `src/arch/<sm>/`, Rust codec (`rust/`)
├── kernels/              # [L4] Unified `edgeng::kernels` (`include/` + `src/{common,arch/<sm>}/`)
└── comm/
    └── <backend>/        # [L4] Zero-NCCL multi-GPU communicator backends

recipes/                  # Ready-to-run per-(model, hardware profile) recipes, plans, and benchmarks
docs/                     # Core architecture docs and per-model / per-SM profiling docs
```

Shared packages (`packages/core/`, `packages/serve/`) never depend on model-, architecture-, or comm-specific code. Extensions plug in through `IServingBackend`, `IModelRunner`, `ICommunicator`, and `ModelCodecPlugin` / `ModelCodec`.

---

## Quick Start

### Prerequisites

- Linux x86_64 with NVIDIA Driver and CUDA Toolkit (`>= 12.x`)
- CMake `>= 3.24`, Ninja, C++20 compiler, `clang-format` (optional, for formatting targets)
- Rust toolchain (`rustc` / `cargo`, edition 2021)

### 1. Build Single-Binary `edgeng` (Unified Cargo Entrypoint)

```bash
# Default build (see Cargo.toml `[features]` for enabled models, SM architectures, and comm backends)
cargo build --release

# Customize included models, target CUDA SM architectures (combinable for fatbins), and comm backends:
cargo build --release --no-default-features --features <model-feature>,<arch-feature>,<comm-feature>

# Inspect compiled models and CUDA SM architectures:
./target/release/edgeng --version
```

Cargo drives CMake + Ninja under the hood to compile the selected static C++/CUDA libraries (`libedgeng_core.a`, `libedgeng_comm_*.a`, `libedgeng_kernels.a`, `libedgeng_model_*.a`) and links everything into a single self-contained binary at `target/release/edgeng` with zero `libedgeng_*.so` runtime dependencies. (`EDGENG_CUDA_ARCHS` can also override SM targets directly if needed.)

For C++/CUDA kernel microbenchmarks, unit tests, and `clang-format` targets, CMake presets are available directly (`cmake --list-presets`):

```bash
cmake --preset <preset> && cmake --build build/<preset> -j"$(nproc)"
```

### 2. Inspect Hardware Budget & Launch Server

Browse [`recipes/README.md`](recipes/README.md) for supported models, hardware profiles, memory layouts, launch recipes, and measured reference performance:

```bash
# Dry-run VRAM / Host KV Pool and auto max_seq_len inspection (no weight load)
./recipes/<model>/<hardware_profile>/inspect.sh

# Launch server with platform defaults and plan.json (supports --dry-run and env overrides)
./recipes/<model>/<hardware_profile>/serve.sh

# Run low-concurrency HTTP/SSE benchmark against a running server
./recipes/<model>/<hardware_profile>/bench.sh
```

Or invoke `edgeng` directly with either a local directory or a Hugging Face repo ID (automatically cached under `HF_HUB_CACHE` / `~/.cache/huggingface/hub`):

```bash
edgeng inspect --model <org/repo-or-local-path> --max-vram 18G
edgeng serve --model <org/repo-or-local-path> --max-vram 18G --max-batch-size 4
```

### 3. Client Usage

**Anthropic Messages (`/v1/messages`)**:

```bash
curl -s http://127.0.0.1:8000/v1/messages \
  -H "content-type: application/json" \
  -d '{
    "model": "<model-name>",
    "max_tokens": 256,
    "thinking": {"type": "enabled", "budget_tokens": 128},
    "messages": [{"role": "user", "content": "Explain PCIe bandwidth bounds concisely."}]
  }'
```

**OpenAI Chat Completions (`/v1/chat/completions`)**:

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "content-type: application/json" \
  -d '{
    "model": "<model-name>",
    "max_tokens": 256,
    "reasoning_effort": "low",
    "messages": [{"role": "user", "content": "Explain CUDA warp divergence in two sentences."}]
  }'
```

**Coding Agent Harness (e.g., Claude Code)**:

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8000 \
ANTHROPIC_AUTH_TOKEN=edgeng-local \
claude --model <model-name> --effort medium -p "Summarize CMakeLists.txt."
```

---

## Testing, Formatting & Profiling

```bash
# Rust serve, cxx FFI, and model codec tests (builds static C++/CUDA automatically)
cargo test --workspace

# C++/CUDA unit tests (via CMake preset)
cmake --preset <preset> && cmake --build build/<preset> -j"$(nproc)"
ctest --test-dir build/<preset> --output-on-failure

# CUDA memory safety check
compute-sanitizer --tool memcheck --error-exitcode=1 ./build/<preset>/packages/core/test_core

# LLVM clang-format check and auto-format
cmake --build build/<preset> --target format-check
cmake --build build/<preset> --target format
```

---

## Documentation & Recipes

- **Launch Recipes & Measured Benchmarks**: [`recipes/README.md`](recipes/README.md)
- **Engineering Guidelines**: [`AGENTS.md`](AGENTS.md)
- **Core Design Docs (Chinese)** (see [`docs/architecture.md`](docs/architecture.md) for the complete index including per-model and per-SM docs under `docs/<model>/`):
  - [`docs/architecture.md`](docs/architecture.md) — Layered workspace structure, package boundaries, and document index
  - [`docs/runtime.md`](docs/runtime.md) — C++20 runtime, SPI, KV Pool pre-allocation, offloading, and CUDA Graph
  - [`docs/serving.md`](docs/serving.md) — Rust `cxx` + `eventfd` bridge, Axum API adapters, HF Hub CLI, and harness compatibility
  - [`docs/parallelism.md`](docs/parallelism.md) — Component-scoped `ParallelPlan` and `DeviceMesh` architecture

---

## License

EdgeNG is licensed under the [Apache License 2.0](LICENSE).
