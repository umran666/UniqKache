"""Modal.com competitive real-model KV-cache benchmark.

Mounts the local ``src/uniqkache`` package and runs pinned pretrained models
across contexts 2K/4K/8K/16K, batch 1/4, decode 32/128 with matched physical
memory budgets, comparing FoveatedKV, full-cache eager/SDPA-FlashAttention,
and faithful published baselines.

Run (proxy env vars MUST be cleared for Modal gRPC):
    HTTP_PROXY= HTTPS_PROXY= http_proxy= https_proxy= \
      python -m modal run experiments/scripts/modal_competitive_bench.py -- --smoke

Full example:
    HTTP_PROXY= HTTPS_PROXY= http_proxy= https_proxy= \
      python -m modal run experiments/scripts/modal_competitive_bench.py -- \
      --gpu H100 --model Qwen/Qwen2.5-3B-Instruct --contexts 2048,4096,8192 \
      --batches 1,4 --decode 32,128 --reps 5 --budget-mb 512 --name qwen3b_full
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import modal

# Inside the Modal container this file lives at /root/modal_competitive_bench.py,
# so parents[2] does not exist; use the mounted package root there.
if Path("/root/uniqkache_src/uniqkache").exists():
    REPO_ROOT = Path("/root/uniqkache_src")
else:
    REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "experiments" / "results" / "modal"

app = modal.App("uniqkache-competitive-bench")

image = (
    modal.Image.debian_slim(python_version="3.10")
    .pip_install(
        "torch==2.7.1+cu126",
        "numpy<2",
        "transformers==5.10.4",
        "datasets==4.3.0",
        "accelerate==1.15.0",
        "safetensors==0.8.0",
        extra_index_url="https://download.pytorch.org/whl/cu126",
    )
    .add_local_dir(
        str(REPO_ROOT / "src" / "uniqkache"),
        remote_path="/root/uniqkache_src/uniqkache",
        copy=False,
    )
    .add_local_file(
        str(REPO_ROOT / "experiments" / "scripts" / "modal_competitive_worker.py"),
        remote_path="/root/uniqkache_src/modal_competitive_worker.py",
        copy=False,
    )
)


def _remote_run(cfg: dict) -> dict:
    sys.path.insert(0, "/root/uniqkache_src")
    import modal_competitive_worker as worker
    return worker.run(cfg)


@app.function(gpu="H100", image=image, timeout=7200)
def run_h100(cfg: dict) -> dict:
    return _remote_run(cfg)


@app.function(gpu="L40S", image=image, timeout=7200)
def run_l40s(cfg: dict) -> dict:
    return _remote_run(cfg)


@app.function(gpu="A100-80GB", image=image, timeout=7200)
def run_a100_80gb(cfg: dict) -> dict:
    return _remote_run(cfg)


@app.function(gpu="A100-40GB", image=image, timeout=7200)
def run_a100_40gb(cfg: dict) -> dict:
    return _remote_run(cfg)


@app.function(gpu="L4", image=image, timeout=7200)
def run_l4(cfg: dict) -> dict:
    return _remote_run(cfg)


@app.function(gpu="A10G", image=image, timeout=7200)
def run_a10g(cfg: dict) -> dict:
    return _remote_run(cfg)


@app.function(gpu="T4", image=image, timeout=7200)
def run_t4(cfg: dict) -> dict:
    return _remote_run(cfg)


RUNNERS = {
    "H100": run_h100,
    "L40S": run_l40s,
    "A100-80GB": run_a100_80gb,
    "A100-40GB": run_a100_40gb,
    "L4": run_l4,
    "A10G": run_a10g,
    "T4": run_t4,
}

SMOKE_METHODS = [
    # full_cache_eager is excluded: on torch 2.7.1+cu126/H100 eager attention
    # produces non-finite logits for Qwen2.5 fp16; all competitive arms use the
    # matched SDPA/FlashAttention backend (full_cache_prod) per AD-05.
    "full_cache_prod",
    "foveated_fused_dense",
    "foveated_int8_dense",
    "streamingllm",
    "h2o",
    "snapkv",
    "pyramidkv",
    "quest",
    "kivi_style_int8",
    "restkv",
    "vllm_style_fp8_kv",
    "aatc_style_bits",
]


@app.local_entrypoint()
def main(
    gpu: str = "H100",
    model: str = "Qwen/Qwen2.5-1.5B-Instruct",
    contexts: str = "2048",
    batches: str = "1",
    decode: str = "32",
    reps: int = 2,
    budget_mb: float = 256.0,
    prefill_chunk: int = 512,
    ppl_tokens: int = 768,
    needle_trials: int = 2,
    quality_seeds: str = "0",
    methods: str = "",
    name: str = "modal_smoke",
    smoke: bool = False,
):
    if smoke:
        gpu = gpu or "H100"
        contexts = "2048"
        batches = "1"
        decode = "32"
        reps = 2
        methods_list = SMOKE_METHODS
        needle_trials = 1
        quality_seeds_list = [0]
        name = "modal_smoke_qwen15b"
    else:
        methods_list = [m.strip() for m in methods.split(",") if m.strip()] or None
        quality_seeds_list = [int(s) for s in quality_seeds.split(",") if s.strip()]

    cfg = {
        "gpu": gpu,
        "model_id": model,
        "contexts": [int(c) for c in contexts.split(",") if c.strip()],
        "batches": [int(b) for b in batches.split(",") if b.strip()],
        "decode_tokens": [int(d) for d in decode.split(",") if d.strip()],
        "reps": reps,
        "budget_mb": budget_mb,
        "prefill_chunk": prefill_chunk,
        "ppl_tokens": ppl_tokens,
        "needle_trials_per_depth": needle_trials,
        "quality_seeds": quality_seeds_list,
        "methods": methods_list,
        "output_name": name,
    }
    print(f"[modal] launching gpu={gpu} cfg={json.dumps(cfg)}", flush=True)
    runner = RUNNERS.get(gpu)
    if runner is None:
        raise ValueError(f"unknown gpu {gpu!r}; choices={sorted(RUNNERS)}")
    payload = runner.remote(cfg)

    def _clean(value: object) -> object:
        """Replace NaN/inf floats with None so JSON stays compliant."""
        if isinstance(value, float):
            return None if (value != value or value in (float("inf"), float("-inf"))) else value
        if isinstance(value, dict):
            return {k: _clean(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [_clean(v) for v in value]
        return value

    payload = _clean(payload)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_json = RESULTS_DIR / f"{name}.json"
    out_md = RESULTS_DIR / f"{name}.md"
    out_json.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    out_md.write_text(payload["markdown"], encoding="utf-8")
    print(f"[modal] wrote {out_json} and {out_md}", flush=True)
    print(f"[modal] elapsed={payload['elapsed_seconds']}s failures={len(payload['failures'])}", flush=True)
    for r in payload["results"]:
        q = r.get("quality") or {}
        ppl = (q.get("perplexity") or {}).get("perplexity")
        print(
            f"  {r['method']:24s} ctx={r['ctx']} b={r['batch']} "
            f"ttft={r['ttft_median_ms']:8.2f} tpot={r['tpot_median_ms']:7.2f} "
            f"payload={r['cache_payload_bytes']:12,d} "
            f"ppl={ppl if ppl is not None else float('nan'):.4f} "
            f"needle={q.get('needle_accuracy', 0):.2f}",
            flush=True,
        )
    for f in payload["failures"]:
        print(f"  FAILURE {f}", flush=True)
