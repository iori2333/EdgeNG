"""Low-concurrency (C = 1..4) E2E HTTP benchmark and Prefix Cache validator.

Measures realistic single-user / Claude Code workloads on live EdgeNG server:
  1. Prefix Cache exactness gate (greedy output match: Cold vs Cached on 3.5K & 6K sparse prompts)
  2. Multi-turn Claude Code agent loop TTFT & cache_read_input_tokens growth
  3. Low-concurrency C = 1, 2, 4 streaming SSE benchmark (TTFT, TPOT, per-user tok/s,
     aggregate tok/s) comparing Cold vs Prefix-Cached execution
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from dataclasses import dataclass
from typing import Any

import httpx


def build_shared_system_prompt(target_words: int = 2400) -> str:
    """Build a deterministic ~3.5K-token coding assistant system + codebase context."""
    header = (
        "You are an expert C++20 and CUDA performance engineer working on EdgeNG, "
        "a consumer-GPU LLM inference engine targeting sm_86 (RTX 3080 20GB). "
        "Answer questions accurately and concisely based on the workspace context below.\n\n"
    )
    chunk = (
        "### Architecture Module Notes\n"
        "- packages/core/: StaticArena, UnifiedStatePool (GPU+Host paged KV and GDN snapshots), "
        "SpeculativeScheduler, CudaGraphPool (CUDA 13.5 conditional WHILE graphs), "
        "WorkerGroup (1-thread-per-GPU), SafetensorsArchive (zero-copy mmap), AsyncServingEngine (Linux eventfd).\n"
        "- packages/kernels/sm86/: NVFP4->INT8 Tensor Core persistent MoE kernel, "
        "W8A8 INT8 Linear (long-K GEMV, short-K MMA, tiled prefill), "
        "Gated DeltaNet (30L Chunk-32 WY prefill + BF16/FP32 read-only verify + fast commit), "
        "Sparse Indexer + INT8 KV FlashDecode (10L QSA Top-512 active blocks), "
        "mHC Hyper-Connection fused post+pre-mix and TP2 Top-K rejection sampler.\n"
        "- packages/comm/pcie_dual/: Zero-NCCL dual-GPU AllReduce over pinned host_mapped_shm "
        "with split-phase compute/communication overlap.\n"
        "- packages/models/qwen4_moe/: 40-layer hybrid Qwen4-35B-A3B-NVFP4 runner, "
        "20.48GB Host RAM mmap PLE N-gram table, 1-layer MTP speculative draft with INT4-G64 LMHead, "
        "27-layer CUDA/cuBLAS ViT vision encoder with 3D MRoPE, and two-tier GPU+Host Prefix Cache.\n\n"
    )
    parts = [header]
    wcount = len(header.split())
    sec = 1
    while wcount < target_words:
        block = f"## Section {sec}\n" + chunk
        parts.append(block)
        wcount += len(block.split())
        sec += 1
    return "".join(parts)


USER_PROMPTS = [
    "Summarize in 4 short bullet points how EdgeNG minimizes PCIe communication latency on dual RTX 3080.",
    "Explain in 4 short bullet points how EdgeNG fits Qwen4-35B-A3B-NVFP4 into 2x20GB VRAM while supporting long context.",
    "List 4 key CUDA sm_86 kernel optimizations used in EdgeNG for GDN and Sparse Attention.",
    "Describe in 4 short bullet points how EdgeNG integrates Python serving with C++ without GIL contention.",
]


@dataclass
class RequestResult:
    req_idx: int
    prompt_tokens: int
    cached_tokens: int
    output_tokens: int
    ttft_ms: float
    e2e_ms: float
    tpot_ms: float
    decode_tps: float
    text: str


async def send_anthropic_stream(
    client: httpx.AsyncClient,
    model: str,
    system_text: str,
    messages: list[dict[str, Any]],
    max_tokens: int,
    req_idx: int = 0,
    thinking_enabled: bool = False,
) -> RequestResult:
    payload: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "stream": True,
        "temperature": 0.0,
        "system": [{"type": "text", "text": system_text, "cache_control": {"type": "ephemeral"}}],
        "thinking": {"type": "enabled", "budget_tokens": 128}
        if thinking_enabled
        else {"type": "disabled"},
        "messages": messages,
    }
    t0 = time.perf_counter()
    first_tok_t: float | None = None
    text_parts: list[str] = []
    prompt_tokens = 0
    cached_tokens = 0
    output_tokens = 0

    async with client.stream("POST", "/v1/messages", json=payload) as resp:
        if resp.status_code != 200:
            body = await resp.aread()
            raise RuntimeError(f"HTTP {resp.status_code}: {body.decode('utf-8', 'replace')}")
        ev_name = ""
        async for line in resp.aiter_lines():
            if line.startswith("event: "):
                ev_name = line[7:].strip()
            elif line.startswith("data: "):
                data = json.loads(line[6:])
                if ev_name == "message_start":
                    u = data.get("message", {}).get("usage", {})
                    cached_tokens = int(u.get("cache_read_input_tokens", 0))
                    prompt_tokens = int(u.get("input_tokens", 0)) + cached_tokens
                elif ev_name == "content_block_delta":
                    d = data.get("delta", {})
                    dtype = d.get("type")
                    if dtype in ("text_delta", "thinking_delta", "input_json_delta"):
                        if first_tok_t is None:
                            first_tok_t = time.perf_counter()
                        if dtype == "text_delta":
                            text_parts.append(d.get("text", ""))
                elif ev_name == "message_delta":
                    u = data.get("usage", {})
                    cached_tokens = int(u.get("cache_read_input_tokens", cached_tokens))
                    if "input_tokens" in u:
                        prompt_tokens = int(u["input_tokens"]) + cached_tokens
                    output_tokens = int(u.get("output_tokens", 0))

    t1 = time.perf_counter()
    e2e_ms = (t1 - t0) * 1000.0
    ttft_ms = ((first_tok_t - t0) * 1000.0) if first_tok_t is not None else e2e_ms
    decode_ms = max(0.001, e2e_ms - ttft_ms)
    gen_after_first = max(1, output_tokens - 1)
    tpot_ms = decode_ms / gen_after_first
    decode_tps = (gen_after_first * 1000.0) / decode_ms
    return RequestResult(
        req_idx=req_idx,
        prompt_tokens=prompt_tokens,
        cached_tokens=cached_tokens,
        output_tokens=output_tokens,
        ttft_ms=ttft_ms,
        e2e_ms=e2e_ms,
        tpot_ms=tpot_ms,
        decode_tps=decode_tps,
        text="".join(text_parts),
    )


async def run_concurrency_wave(
    client: httpx.AsyncClient,
    model: str,
    system_prompts: list[str],
    user_prompts: list[str],
    max_tokens: int,
    label: str,
) -> dict[str, Any]:
    t_wave0 = time.perf_counter()
    tasks = [
        send_anthropic_stream(
            client,
            model,
            system_prompts[i],
            [{"role": "user", "content": user_prompts[i]}],
            max_tokens=max_tokens,
            req_idx=i,
        )
        for i in range(len(user_prompts))
    ]
    results = await asyncio.gather(*tasks)
    wall_s = time.perf_counter() - t_wave0

    ttfts = [r.ttft_ms for r in results]
    tpots = [r.tpot_ms for r in results]
    e2es = [r.e2e_ms for r in results]
    total_out = sum(r.output_tokens for r in results)
    total_in = sum(r.prompt_tokens for r in results)
    total_cached = sum(r.cached_tokens for r in results)
    agg_out_tps = total_out / wall_s
    agg_all_tps = (total_in + total_out) / wall_s

    print(
        f"[{label}] C={len(results)} | wall={wall_s*1000:.1f}ms | "
        f"TTFT(mean/max)={statistics.mean(ttfts):.1f}/{max(ttfts):.1f}ms | "
        f"TPOT(mean)={statistics.mean(tpots):.2f}ms ({1000.0/statistics.mean(tpots):.1f} tok/s/req) | "
        f"E2E(mean/max)={statistics.mean(e2es):.1f}/{max(e2es):.1f}ms | "
        f"cached={total_cached}/{total_in} ({100.0*total_cached/max(1,total_in):.1f}%) | "
        f"agg_out={agg_out_tps:.1f} tok/s",
        flush=True,
    )
    return {
        "label": label,
        "concurrency": len(results),
        "wall_ms": round(wall_s * 1000.0, 2),
        "ttft_mean_ms": round(statistics.mean(ttfts), 2),
        "ttft_max_ms": round(max(ttfts), 2),
        "tpot_mean_ms": round(statistics.mean(tpots), 2),
        "e2e_mean_ms": round(statistics.mean(e2es), 2),
        "e2e_max_ms": round(max(e2es), 2),
        "prompt_tokens": total_in,
        "cached_tokens": total_cached,
        "output_tokens": total_out,
        "agg_output_tps": round(agg_out_tps, 2),
        "agg_total_tps": round(agg_all_tps, 2),
        "results": results,
    }


async def run_benchmark(base_url: str, model: str, max_tokens: int) -> None:
    async with httpx.AsyncClient(base_url=base_url, timeout=180.0) as client:
        health = (await client.get("/health")).json()
        m_start = (await client.get("/metrics")).json()
        print(f"=== EdgeNG Low-Concurrency E2E Benchmark ({base_url}) ===", flush=True)
        print(f"Health: {health} | Initial Metrics: {m_start}", flush=True)

        # Warm up CUDA graphs with a tiny request first so measurements are steady-state.
        await send_anthropic_stream(
            client, model, "You are concise.", [{"role": "user", "content": "Say ok."}], max_tokens=16
        )

        # =====================================================================
        # 1. Exactness Gate: Cold vs Prefix-Cached Greedy Generation (3.5K & 6K)
        # =====================================================================
        sys_3k5 = build_shared_system_prompt(target_words=2300)
        print("\n--- [1] Prefix Cache Exactness Gate (3.5K Shared System+Repo Context) ---", flush=True)
        r_cold = await send_anthropic_stream(
            client, model, sys_3k5, [{"role": "user", "content": USER_PROMPTS[0]}], max_tokens=96
        )
        # Interleave a different query sharing sys_3k5 to overwrite active GPU KV suffix!
        r_other = await send_anthropic_stream(
            client, model, sys_3k5, [{"role": "user", "content": USER_PROMPTS[1]}], max_tokens=64
        )
        # Re-run exact prompt 0 -> restores sys_3k5 from Prefix Cache!
        r_cached = await send_anthropic_stream(
            client, model, sys_3k5, [{"role": "user", "content": USER_PROMPTS[0]}], max_tokens=96
        )
        exact_3k5 = r_cold.text == r_cached.text
        print(
            f"  Cold  : in={r_cold.prompt_tokens} cached={r_cold.cached_tokens} "
            f"TTFT={r_cold.ttft_ms:.1f}ms out={r_cold.output_tokens} ({r_cold.decode_tps:.1f} tok/s)",
            flush=True,
        )
        print(
            f"  Other : in={r_other.prompt_tokens} cached={r_other.cached_tokens} "
            f"TTFT={r_other.ttft_ms:.1f}ms out={r_other.output_tokens} ({r_other.decode_tps:.1f} tok/s)",
            flush=True,
        )
        print(
            f"  Cached: in={r_cached.prompt_tokens} cached={r_cached.cached_tokens} "
            f"TTFT={r_cached.ttft_ms:.1f}ms out={r_cached.output_tokens} ({r_cached.decode_tps:.1f} tok/s) "
            f"| TTFT speedup={r_cold.ttft_ms/max(0.1, r_cached.ttft_ms):.1f}x | exact_match={exact_3k5}",
            flush=True,
        )
        if not exact_3k5:
            print(f"  [WARN] Diff!\n  Cold  : {r_cold.text[:200]!r}\n  Cached: {r_cached.text[:200]!r}")

        # 6K Sparse-Attention Prefix Exactness Gate (>2048 indexer threshold!)
        sys_6k = build_shared_system_prompt(target_words=4100)
        print("\n--- [2] Long-Context Sparse Prefix Cache Gate (~6K > 2048 Indexer) ---", flush=True)
        r6_cold = await send_anthropic_stream(
            client, model, sys_6k, [{"role": "user", "content": USER_PROMPTS[2]}], max_tokens=64
        )
        r6_other = await send_anthropic_stream(
            client, model, sys_6k, [{"role": "user", "content": USER_PROMPTS[3]}], max_tokens=32
        )
        r6_cached = await send_anthropic_stream(
            client, model, sys_6k, [{"role": "user", "content": USER_PROMPTS[2]}], max_tokens=64
        )
        exact_6k = r6_cold.text == r6_cached.text
        print(
            f"  6K Cold  : in={r6_cold.prompt_tokens} cached={r6_cold.cached_tokens} TTFT={r6_cold.ttft_ms:.1f}ms",
            flush=True,
        )
        print(
            f"  6K Cached: in={r6_cached.prompt_tokens} cached={r6_cached.cached_tokens} TTFT={r6_cached.ttft_ms:.1f}ms "
            f"| TTFT speedup={r6_cold.ttft_ms/max(0.1, r6_cached.ttft_ms):.1f}x | exact_match={exact_6k}",
            flush=True,
        )

        # =====================================================================
        # 3. Multi-Turn Agent Continuation (Turn 1 -> Turn 2 -> Turn 3)
        # =====================================================================
        print("\n--- [3] Multi-Turn Agent Continuation (Growing Prefix Hit) ---", flush=True)
        mt_sys = build_shared_system_prompt(target_words=2350) + "\n[Session: multi-turn-demo]"
        msgs: list[dict[str, Any]] = [{"role": "user", "content": USER_PROMPTS[0]}]
        for turn in range(1, 4):
            rt = await send_anthropic_stream(client, model, mt_sys, msgs, max_tokens=80)
            print(
                f"  Turn {turn}: in={rt.prompt_tokens} cached={rt.cached_tokens} "
                f"({100.0*rt.cached_tokens/max(1,rt.prompt_tokens):.1f}%) "
                f"TTFT={rt.ttft_ms:.1f}ms out={rt.output_tokens} ({rt.decode_tps:.1f} tok/s)",
                flush=True,
            )
            msgs.append({"role": "assistant", "content": rt.text})
            msgs.append({"role": "user", "content": f"Follow-up {turn}: {USER_PROMPTS[turn % len(USER_PROMPTS)]}"})

        # =====================================================================
        # 4. Low-Concurrency C = 1, 2, 4 E2E Benchmark (Warm Shared 3.5K Prefix)
        # =====================================================================
        print(f"\n--- [4] Low-Concurrency C=1, 2, 4 Benchmark (Shared 3.5K Prefix, out={max_tokens}) ---", flush=True)
        # Prime the shared prefix once and warm up batched CUDA graphs (C=2, C=4).
        shared_sys = build_shared_system_prompt(target_words=2320) + "\n[Session: concurrency-bench]"
        await send_anthropic_stream(
            client, model, shared_sys, [{"role": "user", "content": "Prime cache."}], max_tokens=8
        )
        for wc in (2, 4):
            await asyncio.gather(
                *[
                    send_anthropic_stream(
                        client,
                        model,
                        shared_sys,
                        [{"role": "user", "content": f"Warmup C={wc} req {i}"}],
                        max_tokens=12,
                        req_idx=i,
                    )
                    for i in range(wc)
                ]
            )

        for c in (1, 2, 4):
            w = await run_concurrency_wave(
                client,
                model,
                [shared_sys] * c,
                [f"[Wave C={c} Req {i}] {USER_PROMPTS[i]}" for i in range(c)],
                max_tokens=max_tokens,
                label=f"WarmPrefix-C{c}",
            )
            if c == 4:
                print("  [C=4 Output Coherence Sanity Check]:", flush=True)
                for r in w["results"]:
                    snippet = r.text.replace("\n", " ")[:95]
                    print(f"    Req {r.req_idx} (in={r.prompt_tokens}, cached={r.cached_tokens}, out={r.output_tokens}): {snippet!r}", flush=True)

        # Also measure Cold-Prefix C=1, 2, 4 (unique system prefix per request) for contrast!
        print(f"\n--- [5] Low-Concurrency C=1, 2, 4 Benchmark (Cold Unique 3.5K Prefix, out={max_tokens}) ---", flush=True)
        for c in (1, 2, 4):
            await run_concurrency_wave(
                client,
                model,
                [f"[UniqueCold C={c} Req {i}]\n" + sys_3k5 for i in range(c)],
                [USER_PROMPTS[i] for i in range(c)],
                max_tokens=max_tokens,
                label=f"ColdPrefix-C{c}",
            )

        m_end = (await client.get("/metrics")).json()
        print("\n=== Final Server /metrics ===", flush=True)
        print(json.dumps(m_end, indent=2), flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="EdgeNG Low-Concurrency E2E Benchmark")
    p.add_argument("--base-url", default="http://127.0.0.1:18090")
    p.add_argument("--model", default="qwen4-35b-a3b-nvfp4")
    p.add_argument("--max-tokens", type=int, default=128)
    args = p.parse_args()
    asyncio.run(run_benchmark(args.base_url, args.model, args.max_tokens))


if __name__ == "__main__":
    main()
