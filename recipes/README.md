# EdgeNG Launch Recipes

Ready-to-run launch scripts, memory-plan inspection helpers, and platform-specific tuning notes organized by model and hardware profile.

## Directory Convention

```text
recipes/
  <model_type>/
    <hardware_profile>/
      README.md     # Hardware assumptions, memory budget, client usage, measured baselines
      plan.json     # Component-level ParallelPlan configuration for this hardware profile
      inspect.sh    # Dry-run GPU/Host KV Pool and auto max_seq_len check (no weight load)
      serve.sh      # Launch `edgeng serve` with platform defaults and env/flag overrides
      bench.sh      # Run the low-concurrency E2E benchmark against a running server
```

All recipe scripts follow a shared interface:
- Resolve the repository root and the single-binary Rust `edgeng` executable (`target/release/edgeng`, `target/debug/edgeng`, or `PATH`; override via `EDGENG_BIN`).
- Accept configuration overrides via environment variables (e.g., `MODEL_DIR`, `MAX_VRAM`, `PORT`) or trailing CLI arguments forwarded directly via `"$@"`.
- Support `--dry-run` in `serve.sh` to print the resolved `edgeng serve` command without starting the server.

## Available Recipes

| Model | Platform Profile | Parallelism & Quantization | Path |
| :--- | :--- | :--- | :--- |
| `qwen4_moe` (`Qwen4-35B-A3B-NVFP4`) | `2 x RTX 3080 20GB` (`sm_86`, PCIe 4.0 x8, no P2P, 64 GiB Host RAM) | TP2 GDN/Attn/LMHead + EP2 NVFP4 MoE + Host PLE + MTP (`K=3`) + 27L ViT | [`qwen4_moe/2x_rtx3080_20g_sm86/`](qwen4_moe/2x_rtx3080_20g_sm86/README.md) |
| `qwen3_5` (`Qwen3.8-27B-NVFP4`) | `2 x RTX 3080 20GB` (`sm_86`, PCIe 4.0 x8, no P2P, 64 GiB Host RAM) | TP2 GDN/Attn/NVFP4 Dense MLP/NVFP4 LMHead + Host UVA Embed + MTP (`K=3`) + PP2 27L ViT | [`qwen3_5/2x_rtx3080_20g_sm86/`](qwen3_5/2x_rtx3080_20g_sm86/README.md) |
