# AGENTS.md

General engineering, optimization, and contribution guidelines for **EdgeNG**.
See `docs/` for architecture designs and milestone-specific specifications.

---

## 1. Language Policy

- **Everything outside `docs/` MUST be written in English**, including source code, identifiers, comments, docstrings, error messages, logs, tests, benchmarks, build scripts, and git commit messages.
- Only design documentation under `docs/` may be written in Chinese.

---

## 2. Package Boundaries & Dependency Isolation

EdgeNG separates stable shared infrastructure from pluggable, rewritable specializations via one-way dependency inversion:

- **Shared, model- and architecture-agnostic packages (`packages/core/`, `packages/serve/`):**
  - Own the generic runtime, memory/offload management, scheduling, CUDA Graph orchestration, SPI interfaces, bindings, and serving protocol layers.
  - **Rule:** NEVER pull model-specific logic or architecture/backend-specific implementations into shared packages or common dependencies. Interact strictly through SPI interfaces, registries, and plugin entry points.
- **Specialized extension packages (`packages/models/<model>/`, `packages/kernels/<arch>/`, `packages/comm/<backend>/`):**
  - Keep all model-specific, hardware-architecture-specific, and communication-backend-specific code strictly scoped within their respective package paths so they can be independently optimized, extended, or rewritten without impacting shared layers.

---

## 3. Performance Engineering & Kernel Optimization

- **Profile-driven optimization (Roofline first):**
  - Establish theoretical memory/compute Roofline bounds before optimizing, and validate kernel and runtime changes with **`ncu` (Nsight Compute)** and **`nsys` (Nsight Systems)**.
  - Base tuning decisions on measured hardware bottlenecks (bandwidth utilization, compute throughput, pipeline stalls, communication latency, launch gaps) rather than assumptions.
- **Minimize host & kernel launch overhead:**
  - Keep inference hot paths free of dynamic device allocations, unnecessary host-device synchronizations, and interpreter/GIL contention.
  - Prefer CUDA Graph capture, persistent kernels, device-side scheduling/counters, and asynchronous CPU/GPU or compute/communication overlap to eliminate host and launch overhead.
- **Aggressive fusion & inline PTX are encouraged:**
  - Fuse adjacent memory-bound operations aggressively to cut global memory traffic and launch count.
  - Inline PTX is explicitly encouraged inside architecture- and communication-specific packages whenever it improves throughput, register pressure, instruction scheduling, or memory coalescing.
- **Correctness gate:**
  - Validate every fused, quantized, or low-level kernel against a high-precision reference implementation in unit tests/benchmarks, and verify end-to-end quality metrics alongside throughput improvements.

---

## 4. Git Commit Conventions

- **Title format (mandatory):** `<slug>: <message>`
  - Keep the title concise, imperative, and in English.
  - Use clear package or domain slugs (e.g., `core`, `serve`, `kernels`, `comm`, `models`, `docs`, `build`, `bench`, `tools`).
- **Description (optional):** A brief, factual body explaining *why* and summarizing key profiling or benchmark results is allowed.
- **No AI attribution:** NEVER include AI markers, tool names, or trailers (no `Co-Authored-By`, no `Generated with ...`, no AI tags or badges).
