# Qwen4-35B-A3B-NVFP4 on Dual RTX 3080 20GB (`sm_86`)

Launch recipe for serving `nvidia/Qwen4-35B-A3B-NVFP4` (40L hybrid `30 GDN : 10 FullAttn` + 1L MTP + 27L ViT) on two consumer RTX 3080 20GB GPUs without PCIe P2P.

## Target Hardware & Runtime Profile

- **GPUs**: `2 x NVIDIA GeForce RTX 3080 20GB` (`sm_86`, 68 SMs, 760 GB/s HBM/GDDR6X, PCIe 4.0 x8 per GPU, P2P = NO)
- **Host RAM**: `>= 64 GiB` recommended (`20.48 GiB` mmap PLE table + `~0.97 GiB` pinned UVA `embed_tokens` + `~6-8 GiB` Tier-2 pinned Host KV Pool)
- **Parallelism**:
  - TP2 for GDN (30L), Full Sparse Attention (10L + 1L MTP), and W8A8/INT4-G64 LMHead
  - EP2 for NVFP4 Routed Experts (`128` local experts/GPU) and MTP W8A8 Experts
  - PP2 for 27L ViT (`blocks 0..13` on GPU 0, `blocks 14..26` + PatchMerger on GPU 1; single host-staged handoff avoids 55 PCIe AllReduces and balances VRAM within `~22 MiB`)
  - Zero-NCCL `host_mapped_shm` PCIe communicator (full-duplex split-CTA + Copy Engine async D2H push)
- **Default Memory Layout (`--max-vram 18G --max-batch-size 4 --max-seq-len auto`)**:
  - GPU 0 fixed weights + ViT stage 0 + scratch: `~11.90 GiB` (runtime VRAM `~17.57 GiB` / `17,987 MiB`)
  - GPU 1 fixed weights + ViT stage 1 + scratch: `~11.92 GiB` (runtime VRAM `~17.59 GiB` / `18,009 MiB`)
  - Unified GPU Physical KV Pool: `5.57 GiB/GPU` (`56,841` shared 16-token pages / `909,456` tokens across active slots and GPU prefix cache, plus 8 hot GDN snapshots)
  - Auto-derived `effective_max_seq_len`: `909,312` tokens
  - Tier-2 Pinned Host KV Pool (`--host-kv-cache-size auto`): `~6.0 GiB` (`~24-25` GDN snapshots, `~25,000` deduped pages / `~400K` tokens)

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

If the checkpoint is not under `/data/models/huggingface/hub/models--nvidia--Qwen4-35B-A3B-NVFP4/snapshots/`, set `MODEL_DIR` explicitly:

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
| `MODEL_DIR` | Auto-detected HF snapshot | Path containing `config.json` and safetensors shards |
| `MODEL_NAME` | `qwen4-35b-a3b-nvfp4` | Public model ID returned by `/v1/models` |
| `HOST` / `PORT` | `127.0.0.1` / `8000` | HTTP bind address and listen port |
| `DEVICES` | `0,1` | CUDA device IDs |
| `MAX_VRAM` | `18G` | Per-GPU VRAM cap (`18G` or `18G,18G`) for KV Pool pre-allocation |
| `HOST_KV_CACHE_SIZE` | `auto` | Tier-2 pinned Host RAM KV Pool (`auto`, `8G`, `16G`, or `0` to disable) |
| `MAX_SEQ_LEN` | `auto` | `auto` derives max context from GPU KV Pool, or explicit count (e.g., `65536`, `128k`) |
| `MAX_BATCH_SIZE` | `4` | Concurrent continuous-batching slots (`1..4`) |
| `DRAFT_MODEL_DIR` | empty | Optional DFlash2 draft checkpoint path (or `auto` to locate `RadixArk/Qwen4-35B-A3B-Dflash2`) |
| `MTP_K` | plugin default (`3`, or `7` with DFlash2) | Speculative draft horizon `K` (adaptive per batch: `B=2 -> K=2` builtin / `K=3` DFlash2, `B>=3 -> K=1`) |
| `ENABLE_VISION` | `1` | Set `0` to disable 27L ViT (`--no-vision`, frees `~0.60 GiB/GPU`) |
| `ENABLE_WARMUP` | `1` | Set `0` to skip `~251 ms` startup prefill/graph/ViT warmup (`--no-warmup`) |
| `PREFAULT_HOST_TABLES` | `1` | Set `0` to skip 20.5 GiB Host PLE prefault (`--qwen4-no-prefault`, faster dev restart) |

Trailing arguments are forwarded directly to `edgeng serve`, and `--dry-run` prints the resolved command without executing:

```bash
# Preview exact command
./recipes/qwen4_moe/2x_rtx3080_20g_sm86/serve.sh --dry-run

# Launch with DFlash2 block-diffusion speculative decoding (auto-selects K=7, ~984K unified KV context)
DRAFT_MODEL_DIR=auto ./recipes/qwen4_moe/2x_rtx3080_20g_sm86/serve.sh

# Text-only mode with explicit 8 GiB Host KV Pool on port 8080
ENABLE_VISION=0 HOST_KV_CACHE_SIZE=8G PORT=8080 ./recipes/qwen4_moe/2x_rtx3080_20g_sm86/serve.sh

# Fast developer restart without Host PLE prefault
PREFAULT_HOST_TABLES=0 ./recipes/qwen4_moe/2x_rtx3080_20g_sm86/serve.sh --qwen4-gpu-snapshots 4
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

Measured on `2 x RTX 3080 20GB` with the default recipe (`MAX_VRAM=18G`, `MAX_BATCH_SIZE=4`, `MTP_K=3`, `ENABLE_WARMUP=1`):

| Workload | Metric |
| :--- | :--- |
| Startup warmup (`512`-tok prefill + 11 `B=1` graphs + ViT) | `251.0 ms` (`+34 MiB/GPU`, zero prefix-cache/metrics pollution) |
| First multimodal image request (`64x64` PNG) | TTFT `48.8 ms` (vs `126.2 ms` with `--no-warmup`) |
| 16K cold prefill / Tier-2 HostHit (+256 suffix) | `2,521 ms` (`~6.6K tok/s`) / `54.6-56.4 ms` |
| Multi-turn Agent (`~6.3K-6.5K` prefix hit, `C=1`) | TTFT `27.2-37.6 ms`, decode `294-335 tok/s` |
| `WarmPrefix C=1` (`~6.3K` in, `128` out) | TTFT `38.2 ms`, TPOT `3.70 ms` (`270.4 tok/s/req`), E2E `252.0 tok/s` |
| `WarmPrefix C=2` (`~6.3K` in, `128` out) | TTFT `65.0 ms` mean, TPOT `4.22 ms` (`237.2 tok/s/req`), E2E `414.1 tok/s` |
| `WarmPrefix C=4` (`~6.3K` in, `128` out) | TTFT `104.1 ms` mean, TPOT `5.95 ms` (`167.9 tok/s/req`), E2E `584.3 tok/s` (pure decode `752.5 tok/s`) |
| Concurrent 9.7K cold prefill during active decode (`R1`) | `R1` ITL `p50=8.2 ms`, `p95=81.3 ms`, `max_ITL=83.0 ms` (chunked-prefill interleaving) |
