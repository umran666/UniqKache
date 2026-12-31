"""Probe which GPU types the Modal workspace can actually allocate.

Run with proxy env vars cleared:
    HTTP_PROXY= HTTPS_PROXY= http_proxy= https_proxy= \
        python -m modal run experiments/scripts/modal_gpu_probe.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import modal

app = modal.App("uniqkache-gpu-probe")
image = (
    modal.Image.debian_slim(python_version="3.10")
    .pip_install(
        "torch==2.5.1+cu121",
        "numpy<2",
        "transformers",
        "datasets",
        "accelerate",
        "safetensors",
        extra_index_url="https://download.pytorch.org/whl/cu121",
    )
)

GPU_TYPES = ("T4", "L4", "A10G", "L40S", "A100-40GB", "A100-80GB", "H100")


@app.function(gpu="T4", image=image, timeout=600)
def _probe_t4():
    return _probe_body()


@app.function(gpu="L4", image=image, timeout=600)
def _probe_l4():
    return _probe_body()


@app.function(gpu="A10G", image=image, timeout=600)
def _probe_a10g():
    return _probe_body()


@app.function(gpu="L40S", image=image, timeout=600)
def _probe_l40s():
    return _probe_body()


@app.function(gpu="A100-40GB", image=image, timeout=600)
def _probe_a100_40gb():
    return _probe_body()


@app.function(gpu="A100-80GB", image=image, timeout=600)
def _probe_a100_80gb():
    return _probe_body()


@app.function(gpu="H100", image=image, timeout=600)
def _probe_h100():
    return _probe_body()


def _probe_body() -> dict:
    import torch

    if not torch.cuda.is_available():
        return {"cuda_available": False}
    p = torch.cuda.get_device_properties(0)
    # Measure a small fp16 matmul to confirm the GPU actually executes kernels.
    a = torch.randn(1024, 1024, device="cuda", dtype=torch.float16)
    b = torch.randn(1024, 1024, device="cuda", dtype=torch.float16)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(20):
        c = a @ b
    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / 20.0
    return {
        "cuda_available": True,
        "device_name": p.name,
        "vram_gb": round(p.total_memory / 1e9, 2),
        "compute_capability": f"{p.major}.{p.minor}",
        "sm_count": p.multi_processor_count,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "matmul_1024_ms": round(elapsed_ms, 4),
    }


@app.local_entrypoint()
def main():
    funcs = {
        "T4": _probe_t4,
        "L4": _probe_l4,
        "A10G": _probe_a10g,
        "L40S": _probe_l40s,
        "A100-40GB": _probe_a100_40gb,
        "A100-80GB": _probe_a100_80gb,
        "H100": _probe_h100,
    }
    results = {}
    for gpu, fn in funcs.items():
        t0 = time.time()
        try:
            info = fn.remote()
            info["status"] = "ok"
            print(f"[probe] {gpu}: OK {info}", flush=True)
        except Exception as exc:
            info = {"status": "failed", "error": f"{type(exc).__name__}: {str(exc)[:600]}"}
            print(f"[probe] {gpu}: FAILED {info['error']}", flush=True)
        info["wall_seconds"] = round(time.time() - t0, 1)
        results[gpu] = info
    ok = {k: v for k, v in results.items() if v["status"] == "ok"}
    if ok:
        fastest = min(ok, key=lambda k: ok[k]["matmul_1024_ms"])
        largest = max(ok, key=lambda k: ok[k]["vram_gb"])
        summary = {"fastest_matmul_gpu": fastest, "largest_vram_gpu": largest}
    else:
        summary = {"fastest_matmul_gpu": None, "largest_vram_gpu": None}
    out = {"gpu_types_requested": list(GPU_TYPES), "results": results, "summary": summary}
    out_dir = Path("experiments/results/modal")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "gpu_probe.json"
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[probe] wrote {path}; summary={summary}", flush=True)
