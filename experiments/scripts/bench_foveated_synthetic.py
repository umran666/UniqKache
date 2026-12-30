"""Synthetic interleaved benchmark for FoveatedKV (lossless fused SDPA + exact top-k, int8 variants).

Declared criteria (before measurement):
* Quality gate: PPL <= full_cache * 1.01 (diagnostic random-weight model).
* Correctness gate: FoveatedKVCache(evict_block=0, sieve_enabled=False, fused_dense=False)
  with non-evicting budget matches reference KVCache token IDs bit-for-bit.
* Win gate: candidate beating token_importance + FastKVCache(B=16) median TPOT by >=1.5x
  while passing the quality gate.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from uniqkache.cache.fast_cache import FastKVCache
from uniqkache.cache.foveated import FoveatedKVCache
from uniqkache.cache.kv_cache import KVCache
from uniqkache.cache.stream_quant import StreamingQuantKVCache
from uniqkache.metrics.quality import perplexity, random_token_ids
from uniqkache.models.synthetic import build_model
from uniqkache.policies import build_policy
from uniqkache.runtime.generation import GenerationConfig, GenerationEngine
from uniqkache.utils.device import describe_hardware, resolve_device
from uniqkache.utils.seed import set_seed

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
QUALITY_TOLERANCE = 0.01


@dataclass(frozen=True)
class Arm:
    name: str
    backend: str
    policy: str
    capacity: int | None
    evict_block: int = 0
    fkwargs: dict[str, Any] | None = None

    def make_cache(self, config: Any) -> Any:
        policy_obj = None if self.policy == "full_cache" else build_policy(self.policy)
        if self.backend == "reference":
            return KVCache(config, policy=policy_obj)
        if self.backend == "fast":
            return FastKVCache(config, policy=policy_obj, evict_block=self.evict_block)
        if self.backend == "stream_quant":
            return StreamingQuantKVCache(config, policy=policy_obj, evict_block=self.evict_block)
        if self.backend == "foveated":
            return FoveatedKVCache(config, policy=policy_obj, **(self.fkwargs or {}))
        raise ValueError(f"unknown backend {self.backend!r}")


def build_arms(capacity: int) -> list[Arm]:
    return [
        Arm("full_cache (reference)", "reference", "full_cache", None),
        Arm("token_importance (reference)", "reference", "token_importance", capacity),
        Arm("token_importance + fast (B=16)", "fast", "token_importance", capacity, evict_block=16),
        Arm("streaming_int8 (full)", "stream_quant", "full_cache", None),
        Arm(
            "foveated fused dense (lossless)",
            "foveated", "full_cache", None,
            fkwargs={"compression": "none", "fused_dense": True, "sieve_enabled": False},
        ),
        Arm(
            "foveated fused exact_topk=128 (lossless)",
            "foveated", "full_cache", None,
            fkwargs={
                "compression": "none", "fused_dense": True,
                "sieve_enabled": True, "sieve_mode": "exact_topk",
                "sieve_top_tokens": 128, "sieve_min_tokens": 256,
            },
        ),
        Arm(
            "foveated int8 dense (lossless)",
            "foveated", "full_cache", None,
            fkwargs={"compression": "int8", "sieve_enabled": False},
        ),
        Arm(
            "foveated int8 exact_topk=128 (lossless)",
            "foveated", "full_cache", None,
            fkwargs={
                "compression": "int8", "sieve_enabled": True, "sieve_mode": "exact_topk",
                "sieve_top_tokens": 128, "sieve_min_tokens": 256,
            },
        ),
    ]


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def _measure_latency(model, arm: Arm, device, dtype, prompt, new_tokens: int) -> dict[str, Any]:
    cfg = model.config.cache_config(
        capacity=arm.capacity,
        attention_sinks=4 if arm.capacity else 0,
        dtype=dtype,
        device=str(device),
        batch_size=1,
    )
    cache = arm.make_cache(cfg)
    engine = GenerationEngine(
        model, cache, GenerationConfig(max_new_tokens=new_tokens, seed=0), record_attention=False
    )
    _sync(device)
    t0 = time.perf_counter()
    result = engine.generate(prompt)
    _sync(device)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    stats = cache.stats()
    return {
        "tpot_ms": result.tpot_ms,
        "total_ms": wall_ms,
        "cache_payload_bytes": stats.payload_bytes,
        "cache_final_tokens": stats.total_tokens,
        "generated_ids": result.generated_ids.reshape(-1).tolist(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--context", type=int, default=512)
    ap.add_argument("--new-tokens", type=int, default=32)
    ap.add_argument("--capacity", type=int, default=256)
    ap.add_argument("--name", default="foveated_synthetic")
    args = ap.parse_args()

    device = resolve_device(args.device)
    dtype = torch.float32
    set_seed(0)
    model = build_model("small", device=str(device), dtype=dtype)
    prompt = random_token_ids(model.config.vocab_size, args.context, seed=0, batch_size=1).to(device)

    arms = build_arms(args.capacity)
    # Path warmup
    for arm in arms:
        cfg = model.config.cache_config(
            capacity=arm.capacity, attention_sinks=4 if arm.capacity else 0,
            dtype=dtype, device=str(device), batch_size=1,
        )
        c = arm.make_cache(cfg)
        with torch.no_grad():
            model.forward(prompt, cache=c, start_pos=0)
            model.forward(prompt[:, :1], cache=c, start_pos=args.context)
        c.clear()
    _sync(device)

    samples = {a.name: [] for a in arms}
    for rep in range(args.reps):
        order = arms if rep % 2 == 0 else list(reversed(arms))
        for arm in order:
            samples[arm.name].append(_measure_latency(model, arm, device, dtype, prompt, args.new_tokens))

    quality = {}
    for arm in arms:
        cfg = model.config.cache_config(
            capacity=arm.capacity, attention_sinks=4 if arm.capacity else 0,
            dtype=dtype, device=str(device), batch_size=1,
        )
        cache = arm.make_cache(cfg)
        q = perplexity(model, prompt, cache=cache, chunk_size=1, device=str(device))
        quality[arm.name] = float(q.value)

    ref_ppl = quality["full_cache (reference)"]
    ref_tpot = statistics.median(s["tpot_ms"] for s in samples["full_cache (reference)"])
    bounded_tpot = statistics.median(s["tpot_ms"] for s in samples["token_importance + fast (B=16)"])

    # Bit-exactness gate: non-evicting, non-compacting FoveatedKV (reference attention path)
    # matches reference KVCache token IDs bit-for-bit.
    ref_ids = samples["full_cache (reference)"][0]["generated_ids"]
    non_evict_cfg = model.config.cache_config(
        capacity=None, attention_sinks=0, dtype=dtype, device=str(device), batch_size=1
    )
    exact_cache = FoveatedKVCache(
        non_evict_cfg, policy=None, evict_block=0, sieve_enabled=False, fused_dense=False
    )
    exact_res = GenerationEngine(
        model, exact_cache, GenerationConfig(max_new_tokens=args.new_tokens, seed=0), record_attention=False
    ).generate(prompt)
    bit_exact = exact_res.generated_ids.reshape(-1).tolist() == ref_ids

    rows = []
    for arm in arms:
        ts = [s["tpot_ms"] for s in samples[arm.name]]
        med = statistics.median(ts)
        mean = statistics.fmean(ts)
        cv = (statistics.pstdev(ts) / mean) if mean else 0.0
        ppl = quality[arm.name]
        gate = ppl <= ref_ppl * (1.0 + QUALITY_TOLERANCE)
        payload = int(statistics.median(s["cache_payload_bytes"] for s in samples[arm.name]))
        ref_payload = int(statistics.median(s["cache_payload_bytes"] for s in samples["full_cache (reference)"]))
        rows.append({
            "name": arm.name,
            "tpot_median_ms": med,
            "tpot_cv": cv,
            "total_median_ms": statistics.median(s["total_ms"] for s in samples[arm.name]),
            "payload_bytes": payload,
            "payload_reduction_vs_full_pct": 100.0 * (1.0 - payload / ref_payload),
            "perplexity": ppl,
            "perplexity_delta_pct": 100.0 * (ppl - ref_ppl) / ref_ppl,
            "passes_quality_gate": gate,
            "speedup_vs_full_cache": ref_tpot / med,
            "speedup_vs_token_importance_fast": bounded_tpot / med,
        })

    from dataclasses import asdict, is_dataclass
    hw = describe_hardware(device)
    out = {
        "experiment": "foveated-synthetic",
        "hardware": asdict(hw) if is_dataclass(hw) else str(hw),
        "context": args.context,
        "new_tokens": args.new_tokens,
        "capacity": args.capacity,
        "reps": args.reps,
        "dtype": str(dtype),
        "bit_exact_non_evicting": bit_exact,
        "rows": rows,
    }
    out_json = RESULTS_DIR / f"{args.name}.json"
    out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    md = [
        f"# FoveatedKV synthetic benchmark (ctx={args.context}, new={args.new_tokens}, capacity={args.capacity})",
        "",
        f"Bit-exact non-evicting check: `{bit_exact}`",
        "",
        "| Arm | TPOT median (ms) | CV | vs full_cache | vs TI+fast | Payload B | Payload Δ | ΔPPL % | Gate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        md.append(
            f"| {r['name']} | {r['tpot_median_ms']:.2f} | {r['tpot_cv']:.3f} | "
            f"{r['speedup_vs_full_cache']:.2f}x | {r['speedup_vs_token_importance_fast']:.2f}x | "
            f"{r['payload_bytes']:,} | {r['payload_reduction_vs_full_pct']:+.1f}% | "
            f"{r['perplexity_delta_pct']:+.3f}% | {'PASS' if r['passes_quality_gate'] else 'FAIL'} |"
        )
    out_md = out_json.with_suffix(".md")
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"wrote {out_json}")


if __name__ == "__main__":
    main()
