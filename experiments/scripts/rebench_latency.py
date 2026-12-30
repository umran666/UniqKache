"""Latency-only interleaved re-benchmark for a declared arm config (uses the same model and metric code as bench_real_model.py).

Combines cleanly with quality measurements from bench_real_model.py when only decode timing was disturbed by OS noise.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_real_model as B  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm-config", required=True)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--new-tokens", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--name", required=True)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    B.set_seed(0)
    model, loaded_id = B.load_model(B.MODEL_CANDIDATES[0], torch.float16)
    corpus = B.load_corpus(model.tokenizer)
    ids = corpus["token_ids"]
    ctx = args.ctx
    b = args.batch_size
    latency_ids = torch.tensor(
        [ids[20000 + i * ctx : 20000 + (i + 1) * ctx] for i in range(b)],
        dtype=torch.long, device="cuda",
    )

    arms = B.load_arm_config(Path(args.arm_config))
    if not any(a.name == "full_cache" for a in arms):
        arms = [B.Arm("full_cache", "reference", "full_cache", None)] + arms
    for a in arms:
        B.warmup(model, a, torch.float16, 4, b)
    B._sync()

    samples = {a.name: [] for a in arms}
    for rep in range(args.reps):
        order = arms if rep % 2 == 0 else list(reversed(arms))
        for arm in order:
            samples[arm.name].append(
                B.measure_latency(
                    model, arm, torch.float16, 4, latency_ids,
                    args.new_tokens, 256, b,
                )
            )
        print(f"[latency] rep {rep + 1}/{args.reps} done", flush=True)

    lat = {a.name: B._summarize_latency(samples[a.name]) for a in arms}
    ref = lat["full_cache"]
    rows = []
    for a in arms:
        s = lat[a.name]
        rows.append({
            "name": a.name,
            "prefill_median_ms": s["prefill_median_ms"],
            "prefill_cv": s["prefill_cv"],
            "tpot_median_ms": s["tpot_median_ms"],
            "tpot_cv": s["tpot_cv"],
            "total_median_ms": s["total_median_ms"],
            "total_cv": s["total_cv"],
            "live_payload_bytes": s["live_payload_bytes"],
            "prefill_speedup_vs_full_cache": ref["prefill_median_ms"] / s["prefill_median_ms"],
            "tpot_speedup_vs_full_cache": ref["tpot_median_ms"] / s["tpot_median_ms"],
            "total_speedup_vs_full_cache": ref["total_median_ms"] / s["total_median_ms"],
        })
    out = {"model": loaded_id, "ctx": ctx, "new_tokens": args.new_tokens, "batch_size": b, "reps": args.reps, "rows": rows}
    path = RESULTS_DIR / f"{args.name}.json"
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    for r in rows:
        print(
            f"{r['name']:32s} prefill={r['prefill_median_ms']:8.1f} (cv {r['prefill_cv']:.3f}, {r['prefill_speedup_vs_full_cache']:.2f}x) "
            f"tpot={r['tpot_median_ms']:6.2f} (cv {r['tpot_cv']:.3f}, {r['tpot_speedup_vs_full_cache']:.2f}x) "
            f"total={r['total_median_ms']:8.1f} (cv {r['total_cv']:.3f}, {r['total_speedup_vs_full_cache']:.2f}x)",
            flush=True,
        )


if __name__ == "__main__":
    main()
