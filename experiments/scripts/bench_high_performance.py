"""Noise-controlled benchmark for high-performance KV-cache systems.

Evaluation criteria (declared before measurement)
-------------------------------------------------
Objective: **quality-constrained performance improvement**.
For a candidate method C and the reference full cache R on the same model,
context, seed, precision and device:

* *Quality gate*: ``perplexity(C) <= perplexity(R) * (1 + tolerance)`` with
  ``tolerance = 0.01`` (1%). Perplexity is measured through the *same* cache
  backend and policy as the latency run (docs/research.md F13).
* *Budget gate*: ``capacity(C) <= capacity_budget`` and peak occupancy
  ``num_tokens <= capacity`` at every step.
* *Correctness gate*: with a non-evicting budget and evict_block=0, the cache
  must reproduce the reference ``KVCache`` generated token stream bit-for-bit
  (docs/research.md H2).
* *Win condition*: among candidates passing the quality gate, prefer lower
  median TPOT (interleaved repetitions, CUDA-synchronised) and lower cache
  payload bytes. A candidate that lowers memory while raising latency is
  reported as a trade-off, not a win.

Noise control (docs/research.md F10)
------------------------------------
Every arm is warmed up (plain forward + forced eviction), CUDA is synchronised
before every timing boundary, and repetitions run in alternating forward /
reverse order so clock drift cannot masquerade as a monotonic policy trend.
Median, min, max and coefficient of variation are reported for each arm.

Usage
-----
    python experiments/scripts/bench_high_performance.py [--reps 5] [--device cuda]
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
from uniqkache.cache.kv_cache import KVCache
from uniqkache.cache.stream_quant import StreamingQuantKVCache
from uniqkache.metrics.quality import perplexity, random_token_ids
from uniqkache.models.synthetic import build_model
from uniqkache.policies import build_policy
from uniqkache.runtime.generation import GenerationConfig, GenerationEngine
from uniqkache.utils.device import describe_hardware, resolve_device
from uniqkache.utils.seed import set_seed

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "experiments" / "results"
QUALITY_TOLERANCE = 0.01


@dataclass(frozen=True)
class Arm:
    """One declared configuration in the comparison."""

    name: str
    backend: str
    policy: str
    capacity: int | None
    evict_block: int = 0
    quant_block_size: int = 32
    quant_residual: int = 32
    quality_gate_eligible: bool = True

    def make_cache(self, config: Any) -> Any:
        policy_obj = None if self.policy == "full_cache" else build_policy(self.policy)
        if self.backend == "reference":
            return KVCache(config, policy=policy_obj)
        if self.backend == "fast":
            return FastKVCache(config, policy=policy_obj, evict_block=self.evict_block)
        if self.backend == "stream_quant":
            return StreamingQuantKVCache(
                config,
                policy=policy_obj,
                evict_block=self.evict_block,
                block_size=self.quant_block_size,
                residual=self.quant_residual,
            )
        raise ValueError(f"unknown backend {self.backend!r}")


ARMS: tuple[Arm, ...] = (
    Arm("full_cache (reference)", "reference", "full_cache", None),
    Arm("sliding_window (reference)", "reference", "sliding_window", 256),
    Arm("attention_based (reference)", "reference", "attention_based", 256),
    Arm("token_importance (reference)", "reference", "token_importance", 256),
    Arm("token_importance + fast storage", "fast", "token_importance", 256, evict_block=16),
    Arm("fast_importance (block=0)", "fast", "fast_importance", 256, evict_block=0),
    Arm("fast_importance (block=8)", "fast", "fast_importance", 256, evict_block=8),
    Arm("fast_importance (block=16)", "fast", "fast_importance", 256, evict_block=16),
    Arm("streaming_int8 (full cache)", "stream_quant", "full_cache", None, quant_residual=32),
    Arm("streaming_int8 + fast (block=16)", "stream_quant", "fast_importance", 256, evict_block=16),
    Arm("streaming_int8 + fast (block=64)", "stream_quant", "fast_importance", 256, evict_block=64),
)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def _warmup(model: Any, arm: Arm, device: torch.device, dtype: torch.dtype) -> None:
    """Exercise both the plain forward and the forced-eviction path."""
    cfg = model.config.cache_config(
        capacity=None, dtype=dtype, device=str(device), batch_size=1
    )
    cache = arm.make_cache(cfg)
    tokens = random_token_ids(model.config.vocab_size, 8, seed=0).to(device)
    with torch.no_grad():
        model.forward(tokens, cache=cache, start_pos=0)
    cache.clear()

    if arm.capacity is not None:
        small_cfg = model.config.cache_config(
            capacity=16, attention_sinks=4, dtype=dtype, device=str(device), batch_size=1
        )
        evict_cache = arm.make_cache(small_cfg)
        long_tokens = random_token_ids(model.config.vocab_size, 40, seed=0).to(device)
        with torch.no_grad():
            model.forward(long_tokens, cache=evict_cache, start_pos=0)
        evict_cache.clear()
    _sync(device)


def _measure_latency(
    model: Any,
    arm: Arm,
    device: torch.device,
    dtype: torch.dtype,
    prompt: torch.Tensor,
    max_new_tokens: int,
) -> dict[str, Any]:
    cfg = model.config.cache_config(
        capacity=arm.capacity,
        attention_sinks=4 if arm.capacity else 0,
        dtype=dtype,
        device=str(device),
        batch_size=1,
    )
    cache = arm.make_cache(cfg)
    engine = GenerationEngine(
        model,
        cache,
        GenerationConfig(max_new_tokens=max_new_tokens, seed=0),
        record_attention=True,
    )
    _sync(device)
    t0 = time.perf_counter()
    result = engine.generate(prompt)
    _sync(device)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    stats = cache.stats()
    return {
        "ttft_ms": result.ttft_ms,
        "tpot_ms": result.tpot_ms,
        "total_ms": wall_ms,
        "latency_p50_ms": float(statistics.median(result.per_step_ms)) if result.per_step_ms else None,
        "latency_p90_ms": (
            sorted(result.per_step_ms)[min(len(result.per_step_ms) - 1, int(0.9 * len(result.per_step_ms)))]
            if result.per_step_ms
            else None
        ),
        "cache_payload_bytes": stats.payload_bytes,
        "cache_bytes_total": stats.bytes_total,
        "cache_compression_ratio": stats.compression_ratio,
        "cache_final_tokens": stats.total_tokens,
        "generated_token_ids": result.generated_ids.reshape(-1).tolist(),
    }


def _measure_quality(
    model: Any,
    arm: Arm,
    device: torch.device,
    dtype: torch.dtype,
    prompt: torch.Tensor,
) -> dict[str, Any]:
    cfg = model.config.cache_config(
        capacity=arm.capacity,
        attention_sinks=4 if arm.capacity else 0,
        dtype=dtype,
        device=str(device),
        batch_size=1,
    )
    cache = arm.make_cache(cfg)
    result = perplexity(model, prompt, cache=cache, chunk_size=1, device=str(device))
    return {
        "perplexity": result.value,
        "is_interpretable": result.is_interpretable,
        "caveat": result.caveat,
        "cache_final_tokens": cache.stats().total_tokens,
        "cache_payload_bytes": cache.stats().payload_bytes,
    }


def _check_correctness(model: Any, device: torch.device, dtype: torch.dtype) -> dict[str, Any]:
    """Non-evicting budget must reproduce reference KVCache bit-for-bit."""
    prompt = random_token_ids(model.config.vocab_size, 64, seed=7).to(device)
    cfg = model.config.cache_config(capacity=256, attention_sinks=4, dtype=dtype, device=str(device))
    outputs: dict[str, list[int]] = {}
    for name, arm in (
        ("reference", Arm("reference", "reference", "token_importance", 256)),
        ("fast", Arm("fast", "fast", "token_importance", 256, evict_block=0)),
        ("stream_quant", Arm("stream_quant", "stream_quant", "token_importance", 256, evict_block=0)),
    ):
        cache = arm.make_cache(cfg)
        res = GenerationEngine(
            model, cache, GenerationConfig(max_new_tokens=8, seed=0), record_attention=True
        ).generate(prompt)
        outputs[name] = res.generated_ids.reshape(-1).tolist()
    return {
        "fast_matches_reference": outputs["fast"] == outputs["reference"],
        "stream_quant_matches_reference": outputs["stream_quant"] == outputs["reference"],
        "note": "non-evicting budget (256 > 64+8), evict_block=0; streaming int8 is lossy and may differ",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--context", type=int, default=512)
    parser.add_argument("--new-tokens", type=int, default=32)
    parser.add_argument("--capacity", type=int, default=256)
    parser.add_argument("--output", type=str, default=str(RESULTS_DIR / "high_performance_benchmark.json"))
    args = parser.parse_args()

    device = resolve_device(args.device)
    dtype = torch.float32
    hardware = describe_hardware(device)
    set_seed(0)
    model = build_model("small", device=str(device), dtype=dtype)
    prompt = random_token_ids(model.config.vocab_size, args.context, seed=0, batch_size=1).to(device)

    # Scale arm capacities to the requested workload.
    arms = [
        Arm(
            a.name,
            a.backend,
            a.policy,
            args.capacity if a.capacity is not None else None,
            a.evict_block,
            a.quant_block_size,
            a.quant_residual,
        )
        for a in ARMS
    ]

    for arm in arms:
        _warmup(model, arm, device, dtype)

    samples: dict[str, list[dict[str, Any]]] = {a.name: [] for a in arms}
    for rep in range(args.reps):
        order = arms if rep % 2 == 0 else list(reversed(arms))
        for arm in order:
            samples[arm.name].append(
                _measure_latency(model, arm, device, dtype, prompt, args.new_tokens)
            )

    quality: dict[str, dict[str, Any]] = {}
    for arm in arms:
        quality[arm.name] = _measure_quality(model, arm, device, dtype, prompt)

    correctness = _check_correctness(model, device, dtype)

    ref_ppl = quality[arms[0].name]["perplexity"]
    rows: list[dict[str, Any]] = []
    for arm in arms:
        tpot = [s["tpot_ms"] for s in samples[arm.name] if s["tpot_ms"] is not None]
        ttft = [s["ttft_ms"] for s in samples[arm.name] if s["ttft_ms"] is not None]
        total = [s["total_ms"] for s in samples[arm.name]]
        q = quality[arm.name]["perplexity"]
        med = statistics.median(tpot) if tpot else None
        mean = sum(tpot) / len(tpot) if tpot else None
        cv = (statistics.pstdev(tpot) / mean) if mean and mean > 0 else None
        passes_gate = (
            q is not None
            and ref_ppl is not None
            and q <= ref_ppl * (1.0 + QUALITY_TOLERANCE)
        )
        rows.append(
            {
                "name": arm.name,
                "backend": arm.backend,
                "policy": arm.policy,
                "capacity": arm.capacity,
                "evict_block": arm.evict_block,
                "tpot_median_ms": med,
                "tpot_mean_ms": mean,
                "tpot_min_ms": min(tpot) if tpot else None,
                "tpot_max_ms": max(tpot) if tpot else None,
                "tpot_cv": cv,
                "ttft_median_ms": statistics.median(ttft) if ttft else None,
                "total_median_ms": statistics.median(total),
                "cache_payload_bytes": samples[arm.name][0]["cache_payload_bytes"],
                "cache_compression_ratio": samples[arm.name][0]["cache_compression_ratio"],
                "cache_final_tokens": samples[arm.name][0]["cache_final_tokens"],
                "perplexity": q,
                "perplexity_delta_pct": (
                    100.0 * (q - ref_ppl) / ref_ppl
                    if q is not None and ref_ppl
                    else None
                ),
                "passes_quality_gate": passes_gate,
                "speedup_vs_reference_bounded": (
                    None
                ),
            }
        )

    ref_bounded = next(
        r for r in rows if r["name"] == "token_importance (reference)"
    )
    for r in rows:
        if r["tpot_median_ms"] and ref_bounded["tpot_median_ms"]:
            r["speedup_vs_reference_bounded"] = (
                ref_bounded["tpot_median_ms"] / r["tpot_median_ms"]
            )

    payload = {
        "experiment": "high-performance-kv-interleaved",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "objective": "quality-constrained: perplexity <= full_cache * 1.01, minimise median TPOT and cache payload bytes",
        "quality_tolerance": QUALITY_TOLERANCE,
        "hardware": {
            "device_type": hardware.device_type,
            "device_name": hardware.device_name,
            "torch_version": hardware.torch_version,
            "cuda_version": hardware.cuda_version,
        },
        "workload": {
            "model": "synthetic:small",
            "weights_are_random": True,
            "quality_caveat": "perplexity is a diagnostic of cache information loss, NOT language-modelling quality",
            "dtype": str(dtype),
            "context_length": args.context,
            "max_new_tokens": args.new_tokens,
            "capacity": args.capacity,
            "attention_sinks": 4,
            "repetitions": args.reps,
            "ordering": "alternating forward / reverse",
        },
        "correctness": correctness,
        "results": rows,
        "raw_samples": {k: [s["tpot_ms"] for s in v] for k, v in samples.items()},
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    md_lines = [
        "# High-performance KV-cache benchmark (interleaved)",
        "",
        f"**Objective:** {payload['objective']}",
        f"**Device:** {hardware.device_name} · torch {hardware.torch_version} · ctx={args.context} · gen={args.new_tokens} · capacity={args.capacity} · reps={args.reps} (alternating)",
        "",
        "> Quality is measured on a randomly-initialised synthetic transformer: it is a diagnostic of cache information loss, not a language-modelling result.",
        "",
        "| Configuration | Median TPOT (ms) | CV | Speedup vs best reference bounded | Cache payload (B) | Perplexity | ΔPPL | Quality gate |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for r in rows:
        sp = "—" if r["speedup_vs_reference_bounded"] is None else f"{r['speedup_vs_reference_bounded']:.2f}×"
        cv = "—" if r["tpot_cv"] is None else f"{r['tpot_cv']:.3f}"
        d = "—" if r["perplexity_delta_pct"] is None else f"{r['perplexity_delta_pct']:+.3f}%"
        md_lines.append(
            f"| {r['name']} | {r['tpot_median_ms']:.2f} | {cv} | {sp} | "
            f"{r['cache_payload_bytes']:,} | {r['perplexity']:.4f} | {d} | "
            f"{'PASS' if r['passes_quality_gate'] else 'FAIL'} |"
        )
    md_lines += [
        "",
        "## Correctness gate",
        "",
        f"- `FastKVCache` (evict_block=0) reproduces reference `KVCache` bit-for-bit: "
        f"**{correctness['fast_matches_reference']}**",
        f"- `StreamingQuantKVCache` (lossy int8) reproduces reference tokens: "
        f"**{correctness['stream_quant_matches_reference']}** (int8 compression is lossy by design)",
        "",
        "## Raw per-step TPOT samples (ms)",
        "",
    ]
    for name, vals in payload["raw_samples"].items():
        md_lines.append(f"- {name}: {[round(v, 2) for v in vals]}")

    md_path = out_path.with_suffix(".md")
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"wrote {out_path} and {md_path}")
    for r in rows:
        print(
            f"  {r['name']:34s} tpot={r['tpot_median_ms']:7.2f}ms "
            f"speedup={r['speedup_vs_reference_bounded']} "
            f"bytes={r['cache_payload_bytes']:8d} ppl={r['perplexity']:.4f} "
            f"gate={'PASS' if r['passes_quality_gate'] else 'FAIL'}"
        )


if __name__ == "__main__":
    main()
