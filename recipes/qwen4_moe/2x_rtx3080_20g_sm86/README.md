# Qwen4-35B-A3B-NVFP4 on Dual RTX 3080 20GB (`sm_86`)

Launch recipe for serving `RadixArk/Qwen4-35B-A3B-NVFP4` (40L hybrid `30 GDN : 10 FullAttn` + 27L ViT) with `RadixArk/Qwen4-35B-A3B-Dflash2` (5L block-diffusion speculative drafter, enabled by default when present) on two consumer RTX 3080 20GB GPUs without PCIe P2P.

## Target Hardware & Runtime Profile

- **GPUs**: `2 x NVIDIA GeForce RTX 3080 20GB` (`sm_86`, 68 SMs, 760 GB/s GDDR6X, PCIe 4.0 x8 per GPU, P2P = NO)
- **Host RAM**: `>= 64 GiB` recommended (`20.48 GiB` mmap PLE table + `~0.97 GiB` pinned UVA `embed_tokens` + `242.5 MiB` pinned UVA DFlash2 selector codebooks + `~6-8 GiB` Tier-2 pinned Host KV Pool)
- **Parallelism**:
  - TP2 for GDN (30L), Full Sparse Attention (10L), DFlash2 5L sliding-window drafter, and W8A8/INT4-G64 LMHead
  - EP2 for NVFP4 Routed Experts (`128` local experts/GPU)
  - PP2 for 27L ViT (`blocks 0..13` on GPU 0, `blocks 14..26` + PatchMerger on GPU 1; single host-staged handoff avoids 55 PCIe AllReduces and balances VRAM within `~22 MiB`)
  - Zero-NCCL `host_mapped_shm` PCIe communicator (full-duplex split-CTA + Copy Engine async D2H push)
- **Default Memory Layout (`--max-vram 18G --max-batch-size 4 --max-seq-len auto`, DFlash2 ON)**:
  - GPU 0 fixed weights + ViT stage 0 + scratch: `~11.63 GiB` (runtime VRAM `~17.56 GiB` / `17,983 MiB`)
  - GPU 1 fixed weights + ViT stage 1 + scratch: `~11.65 GiB` (runtime VRAM `~17.58 GiB` / `18,005 MiB`)
  - Unified GPU Physical KV Pool: `5.53 GiB/GPU` (`61,514` shared 16-token pages / `984,224` tokens across active slots and GPU prefix cache, plus 8 hot GDN + DFlash2 ring snapshots)
  - Auto-derived `effective_max_seq_len`: `984,064` tokens (`909,312` when using built-in 1L MTP via `DRAFT_MODEL_DIR=0`)
  - Tier-2 Pinned Host KV Pool (`--host-kv-cache-size auto`): `~6.0 GiB` (`~21` snapshots, `~27,000` deduped pages / `~433K` tokens)

## Quick Start

### 1. Dry-Run Memory Plan Inspection (No Weight Load)

```bash
./recipes/qwen4_moe/2x_rtx3080_20g_sm86/inspect.sh
```

Override budgets to check feasibility before launching:

```bash
MAX_VRAM=18G HOST_KV_CACHE_SIZE=8G ./recipes/qwen4_moe/2x_rtx3080_20g_sm86/inspect.sh --json
```

### 2. Launch Server

```bash
./recipes/qwen4_moe/2x_rtx3080_20g_sm86/serve.sh
```

If the checkpoint is not in the standard Hugging Face cache (`$HF_HUB_CACHE`, `$HF_HOME/hub`, or `~/.cache/huggingface/hub`), set `MODEL_DIR` explicitly:

```bash
MODEL_DIR=/path/to/Qwen4-35B-A3B-NVFP4 ./recipes/qwen4_moe/2x_rtx3080_20g_sm86/serve.sh
```

Verify readiness and memory metrics:

```bash
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/metrics | python3 -m json.tool
```

### 3. Run Low-Concurrency E2E Benchmark

With `serve.sh` running in another terminal:

```bash
./recipes/qwen4_moe/2x_rtx3080_20g_sm86/bench.sh
```

## Configuration Overrides

Environment variables supported by `serve.sh` (and `inspect.sh` where applicable):

| Variable | Default | Notes |
| :--- | :--- | :--- |
| `MODEL_DIR` | `RadixArk/Qwen4-35B-A3B-NVFP4` | Local checkpoint directory or Hugging Face repo ID (`org/repo[@rev]`, auto-resolved from local HF cache or downloaded on demand) |
| `MODEL_NAME` | `qwen4-35b-a3b-nvfp4` | Public model ID returned by `/v1/models` |
| `HOST` / `PORT` | `127.0.0.1` / `8000` | HTTP bind address and listen port |
| `DEVICES` | `0,1` | CUDA device IDs |
| `PARALLEL_PLAN` | `./plan.json` | Component-level `ParallelPlan` JSON file (`auto` / `none` uses model auto-planner) |
| `MAX_VRAM` | `18G` | Per-GPU VRAM cap (`18G` or `18G,18G`) for KV Pool pre-allocation |
| `HOST_KV_CACHE_SIZE` | `auto` | Tier-2 pinned Host RAM KV Pool (`auto`, `8G`, `16G`, or `0` to disable) |
| `MAX_SEQ_LEN` | `auto` | `auto` derives max context from GPU KV Pool, or explicit count (e.g., `65536`, `128k`) |
| `MAX_BATCH_SIZE` | `4` | Concurrent continuous-batching slots (`1..4`) |
| `DRAFT_MODEL_DIR` | `auto` | Auto-detects `RadixArk/Qwen4-35B-A3B-Dflash2` (falls back to built-in 1L MTP if absent); set `0` / `off` to disable DFlash2, or an explicit checkpoint path |
| `MTP_K` | plugin default (`7` with DFlash2, `3` builtin) | Speculative draft horizon `K` (adaptive per batch: `B=2 -> K=3` DFlash2 / `K=2` builtin, `B>=3 -> K=1`) |
| `ENABLE_VISION` | `1` | Set `0` to disable 27L ViT (`--no-vision`, frees `~0.60 GiB/GPU`) |
| `ENABLE_WARMUP` | `1` | Set `0` to skip `~251 ms` startup prefill/graph/ViT warmup (`--no-warmup`) |
| `PREFAULT_HOST_TABLES` | `1` | Set `0` to skip 20.5 GiB Host PLE prefault (`--qwen4-no-prefault`, faster dev restart) |

Trailing arguments are forwarded directly to `edgeng serve`, and `--dry-run` prints the resolved command without executing:

```bash
# Preview exact command (DFlash2 enabled by default when snapshot is present)
./recipes/qwen4_moe/2x_rtx3080_20g_sm86/serve.sh --dry-run

# Fall back to built-in 1L MTP instead of DFlash2
DRAFT_MODEL_DIR=0 ./recipes/qwen4_moe/2x_rtx3080_20g_sm86/serve.sh

# Text-only mode with explicit 8 GiB Host KV Pool on port 8080
ENABLE_VISION=0 HOST_KV_CACHE_SIZE=8G PORT=8080 ./recipes/qwen4_moe/2x_rtx3080_20g_sm86/serve.sh

# Fast developer restart without Host PLE prefault
PREFAULT_HOST_TABLES=0 ./recipes/qwen4_moe/2x_rtx3080_20g_sm86/serve.sh --qwen4-gpu-snapshots 4

# Override specific components on top of plan.json (e.g. heterogeneous VRAM split)
./recipes/qwen4_moe/2x_rtx3080_20g_sm86/inspect.sh --parallel moe_routed=ep:152,104 --parallel vision=pp:20+7
```

## Client Usage

### Anthropic Messages API (`/v1/messages`)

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

### OpenAI Chat Completions API (`/v1/chat/completions`)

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

### Claude Code Harness

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8000 \
ANTHROPIC_AUTH_TOKEN=edgeng-local \
claude --model qwen4-35b-a3b-nvfp4 --effort high -p "Summarize the build layout in CMakeLists.txt."
```

Reasoning controls mapped by the Qwen4 codec:
- `MAX_THINKING_TOKENS=0`: disables thinking (`effort=off`)
- `--effort low | medium | high | max`: selects corresponding thinking effort levels

## Measured Reference Performance

Measured on `2 x RTX 3080 20GB` (`MAX_VRAM=18G`, `MAX_BATCH_SIZE=4`, `ENABLE_WARMUP=1`):

| Workload | Metric |
| :--- | :--- |
| DFlash2 `B=1, K=7` steady-state (`4K` ctx, `nsys`) | `8.60 ms/step` (`Draft 775 us`, `Verify 7.47 ms`, `95.8%` GPU Graph busy) |
| DFlash2 `B=1, K=7` (GSM8K math / Python coding) | `507.6 tok/s` (`AL=4.69`) / `421-513 tok/s` (`AL=3.88-4.72`) |
| DFlash2 `B=2, K=3` (`W=4, T=8`) | `573.5-637.6 tok/s` agg (`287-319 tok/s/req`) |
| DFlash2 online multi-turn code (`cached=878`, `C=1`) | `avg_decode_tps=533.4 tok/s` (`draft_acc=61.1%`) |
| DFlash2 `4.2K` wrapped window (`>2048`) cold / prefix hit | `AL=4.31` (`469.5 tok/s`) / `cached=4,096`, `AL=3.91` (`423.4 tok/s`) |
| 8K Prefix Tier-2 HostHit #1 / #2 (+256 suffix, DFlash2) | `47.6-50.0 ms` (`restore=0.20-0.36 ms`) |
| Built-in 1L MTP (`DRAFT_MODEL_DIR=0`) offline `B=1 K=0 / K=3` & `B=2 K=2 / B=4 K=1` (`4K` ctx) | `5.70 ms` (`175.6 tok/s`) / `8.42 ms` (`302.8 tok/s`); `8.60 ms` (`488.6 tok/s`) / `9.30 ms` (`752.5 tok/s` agg) |
| Built-in 1L MTP (`DRAFT_MODEL_DIR=0`) `WarmPrefix C=1 / C=2 / C=4` (`~6.3K` in, `128` out) | E2E `252.0 / 414.1 / 584.3 tok/s` (`C=1` TTFT `38.2 ms`, multi-turn `294–335 tok/s`) |
| Offline 16K cold prefill / Tier-2 HostHit (+256 suffix) | `2,521 ms` (`~6.6K tok/s`) / `54.6–56.4 ms` |
| Startup warmup (`512`-tok prefill + `B=1` graphs + ViT) | `251.0 ms` (`+34 MiB/GPU`, first `64x64` PNG TTFT `48.8 ms`) |
| Concurrent 9.7K cold prefill during active decode (`R1`) | `R1` ITL `p50=8.2 ms`, `p95=81.3 ms`, `max_ITL=83.0 ms` |
