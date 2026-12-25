# Qwen3.8-27B-NVFP4 (`qwen3_5`) on Dual RTX 3080 20GB (`sm_86`)

Launch recipe for serving `RadixArk/Qwen3.8-27B-NVFP4` (64L dense hybrid `48 GDN : 16 Dense GQA FullAttn`, native NVFP4 Dense SwiGLU MLP + NVFP4 LMHead, built-in 1L MTP drafter, and shared 27L ViT) on two consumer RTX 3080 20GB GPUs without PCIe P2P.

## Target Hardware & Runtime Profile

- **GPUs**: `2 x NVIDIA GeForce RTX 3080 20GB` (`sm_86`, 68 SMs, 760 GB/s GDDR6X / `721.8 GB/s` empirical RO peak, PCIe 4.0 x8 per GPU, P2P = NO)
- **Host RAM**: `>= 32 GiB` recommended (`2.37 GiB` pinned UVA `embed_tokens` + `2.00 GiB` Tier-2 pinned Host KV Pool by default)
- **Parallelism**:
  - TP2 for GDN (48L, `8K/24V` local), Dense GQA Full Attention (16L, `12Q/2KV` local, `D=256`), Native NVFP4 Dense SwiGLU MLP (64L, `inter=8704` local), Native NVFP4 LMHead (`vocab=124,160` local), and built-in 1L MTP (`mtp.fc` + 1L Attn + 1L MLP)
  - PP2 for shared 27L ViT (`blocks 0..13` on GPU 0, `blocks 14..26` + PatchMerger on GPU 1; single host-staged handoff balances VRAM across ranks)
  - Zero-NCCL `host_mapped_shm` PCIe communicator with fused four-in-one `AllReduce + ResidualAdd + RMSNorm + INT8 Quant` (`M=1..2`) and 1024T register-cached AllReduce (`M=3..4`)
- **Default Memory Layout (`--max-vram 18G --max-batch-size 4 --max-seq-len auto`, built-in 1L MTP + PP2 ViT ON)**:
  - GPU 0 fixed weights + ViT stage 0 + scratch: `~9.96 GiB` estimated (`8.39 GiB` text+MTP weights + `~0.44 GiB` ViT + scratch)
  - GPU 1 fixed weights + ViT stage 1 + scratch: `~10.00 GiB` estimated (`8.39 GiB` text+MTP weights + `~0.44 GiB` ViT + scratch)
  - Unified GPU Physical KV Pool (17L INT8 KV): `~5.70–7.02 GiB/GPU` (`21,631–26,643` shared 16-token pages / `346K–426K` tokens across active slots and GPU prefix cache, plus 4 hot GDN snapshots)
  - Auto-derived `effective_max_seq_len`: `262,144` tokens (full native 256K context)
  - Tier-2 Pinned Host KV Pool (`--host-kv-cache-size auto`): `2.00 GiB` (`4` snapshots, `2,707` deduped pages / `43,312` tokens)

## Quick Start

### 1. Dry-Run Memory Plan Inspection (No Weight Load)

```bash
./recipes/qwen3_5/2x_rtx3080_20g_sm86/inspect.sh
```

Override budgets to check feasibility before launching:

```bash
MAX_VRAM=18G HOST_KV_CACHE_SIZE=8G ./recipes/qwen3_5/2x_rtx3080_20g_sm86/inspect.sh --json
```

### 2. Launch Server

```bash
./recipes/qwen3_5/2x_rtx3080_20g_sm86/serve.sh
```

If the checkpoint is not in the standard Hugging Face cache (`$HF_HUB_CACHE`, `$HF_HOME/hub`, or `~/.cache/huggingface/hub`), set `MODEL_DIR` explicitly:

```bash
MODEL_DIR=/path/to/Qwen3.8-27B-NVFP4 ./recipes/qwen3_5/2x_rtx3080_20g_sm86/serve.sh
```

Verify readiness and memory metrics:

```bash
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/metrics | python3 -m json.tool
```

### 3. Run Low-Concurrency E2E Benchmark

With `serve.sh` running in another terminal:

```bash
./recipes/qwen3_5/2x_rtx3080_20g_sm86/bench.sh
```

## Configuration Overrides

Environment variables supported by `serve.sh` (and `inspect.sh` where applicable):

| Variable | Default | Notes |
| :--- | :--- | :--- |
| `MODEL_DIR` | `RadixArk/Qwen3.8-27B-NVFP4` | Local checkpoint directory or Hugging Face repo ID (`org/repo[@rev]`, auto-resolved from local HF cache or downloaded on demand) |
| `MODEL_NAME` | `qwen3.8-27b-nvfp4` | Public model ID returned by `/v1/models` |
| `HOST` / `PORT` | `127.0.0.1` / `8000` | HTTP bind address and listen port |
| `DEVICES` | `0,1` | CUDA device IDs |
| `PARALLEL_PLAN` | `./plan.json` | Component-level `ParallelPlan` JSON file (`auto` / `none` uses model auto-planner) |
| `MAX_VRAM` | `18G` | Per-GPU VRAM cap (`18G` or `18G,18G`) for KV Pool pre-allocation |
| `HOST_KV_CACHE_SIZE` | `auto` | Tier-2 pinned Host RAM KV Pool (`auto` = `2G`, `8G`, `16G`, or `0` to disable) |
| `MAX_SEQ_LEN` | `auto` | `auto` derives max context from GPU KV Pool (up to `262,144`), or explicit count (e.g., `65536`, `128k`) |
| `MAX_BATCH_SIZE` | `4` | Concurrent continuous-batching slots (`1..4`) |
| `MTP_K` | plugin default (`3`) | Built-in 1L MTP speculative draft horizon `K` (`0..3`) |
| `ENABLE_MTP` | `1` | Set `0` to disable built-in 1L MTP (`--no-mtp`, frees `~0.20 GiB/GPU`) |
| `ENABLE_VISION` | `1` | Set `0` to disable 27L ViT (`--no-vision`, frees `~0.44 GiB/GPU`) |
| `ENABLE_PREFIX_CACHE` | `1` | Set `0` to disable GPU + Host prefix cache (`--no-prefix-cache`) |
| `ENABLE_CUDA_GRAPH` | `1` | Set `0` to disable CUDA Graph capture (`--no-cuda-graph`) |
| `ENABLE_WARMUP` | `1` | Set `0` to skip startup prefill/graph/ViT warmup (`--no-warmup`) |

Trailing arguments are forwarded directly to `edgeng serve`, and `--dry-run` prints the resolved command without executing:

```bash
# Preview exact command
./recipes/qwen3_5/2x_rtx3080_20g_sm86/serve.sh --dry-run

# Dense baseline without speculative MTP
ENABLE_MTP=0 ./recipes/qwen3_5/2x_rtx3080_20g_sm86/serve.sh

# Text-only mode with explicit 8 GiB Host KV Pool on port 8080
ENABLE_VISION=0 HOST_KV_CACHE_SIZE=8G PORT=8080 ./recipes/qwen3_5/2x_rtx3080_20g_sm86/serve.sh

# Customize GPU prefix GDN snapshots or force Host SHM communicator
./recipes/qwen3_5/2x_rtx3080_20g_sm86/serve.sh --qwen3-5-gpu-snapshots 6 --qwen3-5-force-host-shm
```

## Client Usage

### Anthropic Messages API (`/v1/messages`)

```bash
curl -s http://127.0.0.1:8000/v1/messages \
  -H "content-type: application/json" \
  -d '{
    "model": "qwen3.8-27b-nvfp4",
    "max_tokens": 256,
    "thinking": {"type": "enabled", "budget_tokens": 128},
    "messages": [{"role": "user", "content": "Explain PCIe 4.0 x8 bandwidth bounds concisely."}]
  }'
```

### OpenAI Chat Completions API (`/v1/chat/completions`)

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "content-type: application/json" \
  -d '{
    "model": "qwen3.8-27b-nvfp4",
    "max_tokens": 256,
    "reasoning_effort": "low",
    "messages": [{"role": "user", "content": "Explain CUDA warp divergence in two sentences."}]
  }'
```

### Claude Code Harness

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8000 \
ANTHROPIC_AUTH_TOKEN=edgeng-local \
claude --model qwen3.8-27b-nvfp4 --effort medium -p "Summarize the build layout in CMakeLists.txt."
```

Reasoning controls mapped by the Qwen3.5 codec (`off` / `low` / `medium` / `xhigh`):
- `MAX_THINKING_TOKENS=0` or `thinking.type=disabled`: disables thinking (`effort=off`)
- `--effort low`: maps to `low`
- `--effort medium | high`: maps to `medium`
- `--effort max` (or default when thinking is enabled): maps to `xhigh`

## Measured Reference Performance

Measured on `2 x RTX 3080 20GB` (`sm_86`, PCIe 4.0 x8 without P2P, `host_mapped_shm`, CUDA Graph ON, `bench_qwen3_5_e2e` on `RadixArk/Qwen3.8-27B-NVFP4`):

| Workload | Step Latency | Output / Acceptance | Measured Throughput |
| :--- | :---: | :---: | :---: |
| `B=1, K=0` (Dense baseline, `584` Graph nodes) | `14.73 ms/step` | `1.00 tok/step` | **`67.9 tok/s`** |
| `B=1, K=1` (Built-in 1L MTP) | `15.88 ms/step` | `1.81 tok/step` (`acc=81.4%`) | **`114.2 tok/s`** |
| `B=1, K=2` (Built-in 1L MTP) | `17.38 ms/step` | `2.40 tok/step` (`acc=71.7%`) | **`137.9 tok/s`** |
| `B=1, K=3` (Built-in 1L MTP, `783` Graph nodes, 128 tok) | `18.67 ms/step` | `2.76 tok/step` (`acc=60.1%`) | **`147.9 tok/s`** |
| `B=1, K=3` (`T=0.8, top_p=0.95, top_k=20`, unbiased Graph) | `18.72 ms/step` | `2.74 tok/step` (`acc=60.9%`) | **`146.3 tok/s`** |
| `B=2, K=0` (Continuous batching) | `15.29 ms/step` | `2.00 tok/step` | **`130.8 tok/s`** (`65.4 tok/s/req`) |
| `B=2, K=2` (Batched MTP draft + KV catch-up) | `19.10 ms/step` | `4.38 tok/step` (`acc=68.8%`) | **`229.0 tok/s`** (`114.5 tok/s/req`) |
| `B=4, K=0` (Continuous batching) | `16.90 ms/step` | `4.00 tok/step` | **`236.7 tok/s`** (`59.2 tok/s/req`) |
| `B=4, K=1` (Batched MTP draft + KV catch-up) | `23.61 ms/step` | `7.17 tok/step` (`acc=79.2%`) | **`303.6 tok/s`** (`75.9 tok/s/req`) |
| Tier-2 Async Dual-Stream Host Prefix Hit (`1024 + 64`) | `105.89 ms` (vs `690.40 ms` cold) | Exact match (`GPUHit 85.93 ms`) | **`6.52×`** prefill speedup |

- **Bit-Exact Verification**: `K=0` vs `K=3` greedy decoding passes **128/128 bit-exact token match**; Chunked Prefill (`len=1152`) and Tier-2 Async Host Prefix Hit match cold monolithic prefill bit-for-bit.
