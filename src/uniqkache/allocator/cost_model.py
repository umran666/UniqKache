"""Hardware-calibrated byte and latency cost model for block actions.

The model never guesses bandwidth or launch overhead. :meth:`calibrate` runs
microbenchmarks on the target device; any action whose cost depends on an
uncalibrated quantity (host transfer on a single-tier machine, recompute time,
INT4 kernels) is refused with :class:`UncalibratedActionError`.
"""

from __future__ import annotations

import time
from typing import Any

import torch

from uniqkache.allocator.errors import UncalibratedActionError
from uniqkache.allocator.types import BlockAction, BlockRecord, Precision, Recovery, Residency, Retention
from uniqkache.utils.device import resolve_device, synchronize

_PRECISION_BYTES = {Precision.FP16: 2.0, Precision.INT8: 1.0, Precision.INT4: 0.5}


class HardwareCostModel:
    """Calibrated GPU bandwidth, launch overhead and host transfer bandwidth."""

    def __init__(
        self,
        *,
        gpu_bandwidth_bps: float | None = None,
        launch_overhead_ms: float | None = None,
        host_bandwidth_bps: float | None = None,
        recompute_ms_per_token: float | None = None,
        int4_bandwidth_bps: float | None = None,
    ) -> None:
        self.gpu_bandwidth_bps = gpu_bandwidth_bps
        self.launch_overhead_ms = launch_overhead_ms
        self.host_bandwidth_bps = host_bandwidth_bps
        self.recompute_ms_per_token = recompute_ms_per_token
        self.int4_bandwidth_bps = int4_bandwidth_bps
        self.calibrated = False
        self.calibration_device: str | None = None

    def calibrate_from(
        self,
        *,
        gpu_bandwidth_bps: float,
        launch_overhead_ms: float,
        host_bandwidth_bps: float | None = None,
        recompute_ms_per_token: float | None = None,
        int4_bandwidth_bps: float | None = None,
    ) -> HardwareCostModel:
        """Install previously measured calibration constants (deterministic tests)."""
        if gpu_bandwidth_bps <= 0 or launch_overhead_ms < 0:
            raise ValueError("gpu_bandwidth_bps must be > 0 and launch_overhead_ms >= 0")
        self.gpu_bandwidth_bps = float(gpu_bandwidth_bps)
        self.launch_overhead_ms = float(launch_overhead_ms)
        self.host_bandwidth_bps = (
            float(host_bandwidth_bps) if host_bandwidth_bps is not None else None
        )
        self.recompute_ms_per_token = recompute_ms_per_token
        self.int4_bandwidth_bps = int4_bandwidth_bps
        self.calibrated = True
        return self

    def calibrate(self, device: Any = "auto") -> HardwareCostModel:
        """Measure effective bandwidth and kernel-launch overhead by microbenchmark."""
        dev = resolve_device(device)
        size = 2 * 1024 * 1024  # 8 MB fp32
        src = torch.arange(size, dtype=torch.float32, device=dev)
        dst = torch.empty_like(src)
        # Warm up allocator and kernels.
        for _ in range(3):
            dst.copy_(src)
        synchronize(dev)
        iters = 12
        t0 = time.perf_counter()
        for _ in range(iters):
            dst.copy_(src)
        synchronize(dev)
        seconds = max(1e-9, time.perf_counter() - t0)
        gpu_bps = (2 * src.numel() * src.element_size() * iters) / seconds

        tiny = torch.ones(16, dtype=torch.float32, device=dev)
        launch_iters = 200
        for _ in range(10):
            _ = tiny + 1.0
        synchronize(dev)
        t0 = time.perf_counter()
        for _ in range(launch_iters):
            _ = tiny + 1.0
        synchronize(dev)
        launch_ms = max(0.0, (time.perf_counter() - t0) / launch_iters * 1000.0)

        host_bps: float | None = None
        if dev.type == "cuda":
            host = torch.empty_like(src, device="cpu")
            for _ in range(2):
                host.copy_(src)
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            for _ in range(6):
                host.copy_(src)
            torch.cuda.synchronize(dev)
            host_seconds = max(1e-9, time.perf_counter() - t0)
            host_bps = (src.numel() * src.element_size() * 6) / host_seconds

        return self.calibrate_from(
            gpu_bandwidth_bps=gpu_bps,
            launch_overhead_ms=launch_ms,
            host_bandwidth_bps=host_bps,
        )

    def bytes_and_time(
        self, record: BlockRecord, action: BlockAction
    ) -> tuple[int, int, float]:
        """Return ``(gpu_bytes, host_bytes, est_ms)`` or raise if uncalibrated."""
        if not self.calibrated:
            raise UncalibratedActionError("cost model must be calibrated before planning")
        if action.precision is Precision.INT4 and self.int4_bandwidth_bps is None:
            raise UncalibratedActionError(
                "INT4 action requires calibrated int4_bandwidth_bps (unsupported until M5)"
            )
        if action.recovery is Recovery.RECOMPUTE and self.recompute_ms_per_token is None:
            raise UncalibratedActionError(
                "RECOMPUTE action requires calibrated recompute_ms_per_token (unsupported until M5)"
            )
        if action.residency is Residency.HOST and self.host_bandwidth_bps is None:
            raise UncalibratedActionError(
                "HOST action requires calibrated host_bandwidth_bps (single-tier device)"
            )
        if action.retention is not Retention.KEEP and action.residency is Residency.HOST:
            raise UncalibratedActionError("HOST non-KEEP actions have no calibrated cost")

        scaled = record.weight_bytes_fp16 * _PRECISION_BYTES[action.precision] / 2.0
        if action.retention is Retention.EVICT:
            return 0, 0, float(self.launch_overhead_ms or 0.0)
        if action.residency is Residency.HOST:
            bw = self.host_bandwidth_bps
            assert bw is not None
            est_ms = float(self.launch_overhead_ms or 0.0) + (scaled / bw) * 1000.0
            return 0, int(round(scaled)), est_ms
        bw = (
            self.int4_bandwidth_bps
            if action.precision is Precision.INT4
            else self.gpu_bandwidth_bps
        )
        assert bw is not None
        est_ms = float(self.launch_overhead_ms or 0.0) + (scaled / bw) * 1000.0
        return int(round(scaled)), 0, est_ms


__all__ = ["HardwareCostModel", "UncalibratedActionError"]
