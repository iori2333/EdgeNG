# EdgeNG

EdgeNG is a C++20 and CUDA LLM inference engine designed for consumer GPUs (`sm_86` / `sm_89` / `sm_120`) without PyTorch or NCCL runtime dependencies. It separates a stable, model- and architecture-agnostic serving/runtime core from pluggable model, kernel, and communication packages via one-way SPI interfaces.

---

## Key Features

- **Specialized Consumer-GPU Kernels (`packages/kernels/sm86/`)**
  - Persistent NVFP4-to-INT8 Tensor Core MoE kernels (`mma.m16n8k32.s32.s8`), W8A8 INT8 linear projections (long-K GEMV, fused-SiLU short-K MMA, tiled prefill MMA), and batched INT4-G64 draft LMHead GEMV.
  - Hybrid sequence operators: 30-layer Gated DeltaNet (Chunk-32 WY prefill, read-only verify, graph-safe fast commit) and 10-layer QSA Sparse Attention (Top-512 compressed-key indexer, INT8 KV FlashDecode with batched multi-slot execution and Host UVA cold-page fusion).
  - Whole-Step CUDA Graph capture across both speculative MTP drafting (pinned UVA `embed_tokens` + Whole-Draft Graph) and verification (40-layer Verify + fused device-gated MTP KV catch-up).
- **Zero-NCCL Dual-GPU PCIe Communication (`packages/comm/pcie_dual/`)**
  - Pinned `host_mapped_shm` dual-GPU communicator for PCIe 4.0 x8 topologies without P2P support, using 8-chunk full-duplex split-CTA AllReduce and Copy-Engine async D2H push overlapped with Shared Expert MLP.
- **Unified Paged KV Pool & Two-Tier Prefix Cache**
  - Two-phase memory planner supporting explicit per-GPU `--max-vram` and `--host-kv-cache-size` budgets with automatic `effective_max_seq_len` derivation.
  - All active batch slots and GPU prefix cache share one unified physical 16-token paged KV pool (zero-copy GPU prefix hits); cold pages and recurrent snapshots spill to Tier-2 pinned Host RAM via async dual-stream D2H/H2D pipelining.
  - Pipeline-split (PP2) 27-layer ViT vision encoder balancing VRAM across dual GPUs while avoiding PCIe AllReduce overhead.
- **Multi-Protocol Async Serving Frontend (`packages/serve/`)**
  - Pure-Rust (`axum` + `tokio`) frontend with a `cxx` C++20 bridge and Linux `eventfd` (`tokio::io::unix::AsyncFd`) notification — zero Python runtime dependencies and zero host polling overhead.
  - Compatible with Anthropic Messages (`/v1/messages`, `/v1/messages/count_tokens`), OpenAI Chat Completions (`/v1/chat/completions`), and OpenAI Responses (`/v1/responses`), including reasoning/effort controls, streaming tool calls, multimodal image inputs, and Claude Code harness integration.
  - Native Hugging Face Hub resolution in `edgeng serve` / `edgeng inspect`: accepts local paths or repo IDs (`org/repo`, `org/repo@rev`, `hf://org/repo`) with resumable downloads sharing the standard HF Hub cache layout.
  - Continuous batching (`B = 1..4`), chunked-prefill interleaving with active decode steps, startup prefill/graph/ViT warmup, immediate RAII cancellation on client disconnect, and graceful `SIGINT`/`SIGTERM` shutdown.

---

## Architecture & Workspace Layout

```text
Cargo.toml / bin/edgeng.rs # Workspace root & feature-gated `edgeng` binary assembly
packages/
├── serve/                # [L1] Rust Axum adapters, cxx + eventfd bridge (`ffi/`), grouped CLI & bench
├── core/                 # [L2] C++20 runtime, SPI headers, AsyncServingEngine, WorkerGroup, GraphPool
├── models/
│   └── qwen4_moe/        # [L3] Qwen4-35B-A3B-NVFP4 C++ backend, PP2 ViT, prefix cache, Rust codec (`rust/`)
├── kernels/
│   └── sm86/             # [L4] sm_86 CUDA/PTX kernels (NVFP4 MoE, INT8 Linear, GDN, SparseAttn, mHC)
└── comm/
    └── pcie_dual/        # [L4] Zero-NCCL dual-GPU PCIe communicator (P2P / host_mapped_shm)

recipes/                  # Ready-to-run per-(model, platform) launch, inspect, and benchmark scripts
docs/                     # Architecture, runtime, serving, parallelism, and per-SM profiling docs
```

Shared packages (`packages/core/`, `packages/serve/`) never depend on model-, architecture-, or comm-specific code. Extensions plug in through `IServingBackend`, `IModelRunner`, `ICommunicator`, and `ModelCodecPlugin` / `ModelCodec`.

---

## Reference Performance (`Qwen4-35B-A3B-NVFP4` on `2 x RTX 3080 20GB`)

Measured on `2 x RTX 3080 20GB` (`sm_86`, PCIe 4.0 x8 without P2P, 62.3 GiB Host RAM) with `--max-vram 18G --max-batch-size 4 --mtp-k 3`:

- **Memory Footprint**: GPU 0 `17,987 MiB` / GPU 1 `18,009 MiB` (`22 MiB` delta); Unified GPU KV Pool `5.57 GiB/GPU` (`56,841` shared pages / `909,312` auto context tokens); Host PLE mmap `20.48 GiB`; Tier-2 pinned Host KV Pool `~6.0 GiB` (`auto`); startup warmup `~257 ms`.

| Workload | Metric |
| :--- | :--- |
| Offline 16K cold prefill / Tier-2 HostHit (+256 suffix) | `2,521 ms` (`~6.6K tok/s`) / `54.6–56.4 ms` |
| Offline decode `B=1, K=0` / `B=1, K=3` (`ctx=4K`) | `5.70 ms/step` (`175.6 tok/s`) / `8.42 ms/step` (`302.8 tok/s`, TPOT `3.30 ms`) |
| Offline batched decode `B=2, K=2` / `B=4, K=1` (`ctx=4K`) | `8.60 ms/step` (`488.6 tok/s` agg) / `9.30 ms/step` (`752.5 tok/s` agg) |
| Live HTTP/SSE `WarmPrefix C=1` (`~6.3K` in, `128` out) | TTFT `38.2 ms`, TPOT `3.70 ms` (`270.4 tok/s/req`), multi-turn `294–335 tok/s` |
| Live HTTP/SSE `WarmPrefix C=2` (`~6.3K` in, `128` out) | TTFT `65.0 ms` mean, TPOT `4.22 ms` (`237.2 tok/s/req`), E2E `414.1 tok/s` |
| Live HTTP/SSE `WarmPrefix C=4` (`~6.3K` in, `128` out) | TTFT `104.1 ms` mean, TPOT `5.95 ms` (`167.9 tok/s/req`), E2E `584.3 tok/s` |
| Concurrent 9.7K cold prefill during active decode (`R1`) | `R1` ITL `p50=8.2 ms`, `p95=81.3 ms`, `max_ITL=83.0 ms` |

---

## Quick Start

### Prerequisites

- Linux x86_64 with NVIDIA Driver and CUDA Toolkit (`>= 12.x`; tested on CUDA 13.5)
- CMake `>= 3.24`, Ninja, C++20 compiler, `clang-format` (optional, for formatting targets)
- Rust toolchain (`rustc` / `cargo`, edition 2021)

### 1. Build Single-Binary `edgeng` (Unified Cargo Entrypoint)

```bash
# Default build: model-qwen4-moe + sm86 + comm-pcie-dual
cargo build --release

# Customize target consumer GPU SM architecture (sm86 / sm89 / sm120) and models:
cargo build --release --no-default-features --features model-qwen4-moe,sm89,comm-pcie-dual
cargo build --release --no-default-features --features model-qwen4-moe,sm120,comm-pcie-dual

# Multi-SM fatbin (e.g., sm_86 + sm_89) or model-free core binary:
cargo build --release --no-default-features --features model-qwen4-moe,sm86,sm89,comm-pcie-dual
cargo build --release --no-default-features --features sm86

# Inspect models and CUDA SM archs compiled into the binary:
./target/release/edgeng --version
```

Cargo drives CMake + Ninja under the hood to compile the selected static C++/CUDA libraries (`libedgeng_core.a`, `libedgeng_comm_*.a`, `libedgeng_kernels_*.a`, `libedgeng_model_*.a`) and links everything into a single self-contained binary at `target/release/edgeng` with zero `libedgeng_*.so` runtime dependencies. (`EDGENG_CUDA_ARCHS` can also override SM targets directly if needed.)

For C++/CUDA kernel microbenchmarks, unit tests, and `clang-format` targets, CMake presets remain available directly:

```bash
cmake --preset p0-sm86 && cmake --build build/p0-sm86 -j"$(nproc)"
```

### 2. Inspect Hardware Budget & Launch Server

Use the platform recipe for `Qwen4-35B-A3B-NVFP4` on dual RTX 3080 20GB (see [`recipes/`](recipes/README.md)):

```bash
# Dry-run VRAM / Host KV Pool and auto max_seq_len inspection (no weight load)
./recipes/qwen4_moe/2x_rtx3080_20g_sm86/inspect.sh

# Launch server (set MODEL_DIR to a local path or HF repo ID if not under the default HF cache)
MODEL_DIR=/path/to/Qwen4-35B-A3B-NVFP4 \
  ./recipes/qwen4_moe/2x_rtx3080_20g_sm86/serve.sh
```

Or invoke `edgeng` directly with either a local directory or a Hugging Face repo ID (automatically cached under `HF_HUB_CACHE` / `~/.cache/huggingface/hub`):

```bash
edgeng inspect --model RadixArk/Qwen4-35B-A3B-NVFP4 --max-vram 18G
edgeng serve --model RadixArk/Qwen4-35B-A3B-NVFP4 --max-vram 18G --max-batch-size 4 --mtp-k 3
edgeng serve --model-dir /path/to/Qwen4-35B-A3B-NVFP4 --max-vram 18G --max-batch-size 4 --mtp-k 3
```

### 3. Client Usage

**Anthropic Messages (`/v1/messages`)**:

```bash
curl -s http://127.0.0.1:8000/v1/messages \
  -H "content-type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b-nvfp4",
    "max_tokens": 256,
    "thinking": {"type": "enabled", "budget_tokens": 128},
    "messages": [{"role": "user", "content": "Explain PCIe 4.0 x8 bandwidth bounds concisely."}]
  }'
```

**OpenAI Chat Completions (`/v1/chat/completions`)**:

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "content-type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b-nvfp4",
    "max_tokens": 256,
    "reasoning_effort": "low",
    "messages": [{"role": "user", "content": "Explain CUDA warp divergence in two sentences."}]
  }'
```

**Claude Code**:

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8000 \
ANTHROPIC_AUTH_TOKEN=edgeng-local \
claude --model qwen4-35b-a3b-nvfp4 --effort high -p "Summarize CMakeLists.txt."
```

---

## Testing, Formatting & Profiling

```bash
# Rust serve, cxx FFI, and Qwen4 codec tests (builds static C++/CUDA automatically)
cargo test --workspace

# C++/CUDA unit tests (via CMake preset)
cmake --preset p0-sm86 && cmake --build build/p0-sm86 -j"$(nproc)"
ctest --test-dir build/p0-sm86 --output-on-failure

# Low-concurrency live HTTP benchmark (with server running)
./recipes/qwen4_moe/2x_rtx3080_20g_sm86/bench.sh

# CUDA memory safety check
compute-sanitizer --tool memcheck --error-exitcode=1 ./build/p0-sm86/packages/core/test_core

# LLVM clang-format check and auto-format
cmake --build build/p0-sm86 --target format-check
cmake --build build/p0-sm86 --target format
```

---

## Documentation & Recipes

- **Launch Recipes**: [`recipes/README.md`](recipes/README.md) | [`recipes/qwen4_moe/2x_rtx3080_20g_sm86/README.md`](recipes/qwen4_moe/2x_rtx3080_20g_sm86/README.md)
- **Engineering Guidelines**: [`AGENTS.md`](AGENTS.md)
- **Design & Optimization Docs (Chinese)**:
  - [`docs/architecture.md`](docs/architecture.md) — Layered workspace structure and package boundaries
  - [`docs/runtime.md`](docs/runtime.md) — C++20 runtime, SPI, KV Pool pre-allocation, offloading, CUDA Graph
  - [`docs/serving.md`](docs/serving.md) — Rust `cxx` + `eventfd` bridge, Axum API adapters, HF Hub CLI, harness compatibility
  - [`docs/parallelism.md`](docs/parallelism.md) — Planned component-scoped `ParallelPlan` and `DeviceMesh` architecture
  - [`docs/qwen4_moe/architecture.md`](docs/qwen4_moe/architecture.md) — Qwen4-35B-A3B-NVFP4 model layout, memory plan, and prefix cache
  - [`docs/qwen4_moe/codec.md`](docs/qwen4_moe/codec.md) — Tokenizer, chat templates, tool parser, and multimodal preprocessing
  - [`docs/qwen4_moe/sm86.md`](docs/qwen4_moe/sm86.md) — `sm_86` kernels, `pcie_dual` communicator, `ncu`/`nsys` Roofline analysis, and E2E benchmarks

---

## License

EdgeNG is licensed under the [Apache License 2.0](LICENSE).
