"""Calibrated quality-sensitivity estimation (AATC-style distortion + conformal UCB).

The allocator must not treat INT8, merging and eviction as interchangeable.
This module estimates an upper confidence bound on the quality distortion of
each block action from observable signals (attention mass, output sensitivity,
K/V norms), an analytic attention-output distortion bound, and split-conformal
calibration on observed residuals.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import torch

from uniqkache.allocator.types import BlockAction, BlockRecord, Precision, Retention, Residency


def _as_float_tensor(value: Any, device: torch.device | None = None) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        t = value.detach().to(dtype=torch.float32)
        return t.to(device) if device is not None else t
    if isinstance(value, (list, tuple)):
        return torch.tensor([float(v) for v in value], dtype=torch.float32, device=device)
    return torch.tensor(float(value), dtype=torch.float32, device=device)


class CalibratedSensitivityEstimator:
    """Ridge-calibrated mean/sigma plus split-conformal UCB over block actions."""

    def __init__(self, *, ridge: float = 1e-3, conformal_quantile: float = 0.0) -> None:
        if ridge < 0:
            raise ValueError(f"ridge must be >= 0, got {ridge}")
        self.ridge = float(ridge)
        self.coef_: torch.Tensor | None = None
        self.residual_sigma_: float = 0.0
        self.conformal_quantile: float = float(conformal_quantile)
        self.calibration_residuals: list[float] = []
        self.fitted = False

    def fit(
        self, features: Any, targets: Any
    ) -> tuple[float, float]:
        """Ridge regression from block features to observed quality distortion.

        Returns ``(mu, sigma)`` for the fitted calibration set.
        """
        x = _as_float_tensor(features)
        y = _as_float_tensor(targets).reshape(-1)
        if x.dim() == 1:
            x = x.unsqueeze(1)
        if x.shape[0] != y.shape[0] or x.shape[0] == 0:
            raise ValueError("features and targets must have the same nonzero row count")
        ones = torch.ones((x.shape[0], 1), dtype=torch.float32, device=x.device)
        design = torch.cat([ones, x], dim=1)
        d = design.shape[1]
        gram = design.T @ design + self.ridge * torch.eye(d, dtype=torch.float32, device=x.device)
        rhs = design.T @ y
        coef = torch.linalg.solve(gram, rhs)
        pred = design @ coef
        residuals = y - pred
        sigma = float(torch.sqrt((residuals ** 2).mean()).item())
        self.coef_ = coef
        self.residual_sigma_ = sigma
        self.fitted = True
        return float(pred.mean().item()), sigma

    def predict(self, features: Any) -> torch.Tensor:
        """Predicted mean distortion for ``[N, F]`` features."""
        if self.coef_ is None:
            raise RuntimeError("estimator must be fitted before predict()")
        x = _as_float_tensor(features, device=self.coef_.device)
        if x.dim() == 1:
            x = x.unsqueeze(1)
        if x.shape[1] != self.coef_.shape[0] - 1:
            raise ValueError(
                f"feature width {x.shape[1]} != fitted width {self.coef_.shape[0] - 1}"
            )
        ones = torch.ones((x.shape[0], 1), dtype=torch.float32, device=x.device)
        return torch.cat([ones, x], dim=1) @ self.coef_

    def calibrate_conformal(
        self, residuals: Sequence[float] | torch.Tensor, *, alpha: float = 0.05
    ) -> float:
        """Split-conformal quantile for coverage ``1 - alpha``.

        Uses the finite-sample-corrected order statistic
        ``ceil((n + 1) * (1 - alpha)) / n`` on absolute residuals.
        """
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        r = _as_float_tensor(list(residuals) if isinstance(residuals, (list, tuple)) else residuals)
        r = r.reshape(-1).abs()
        n = int(r.numel())
        if n == 0:
            raise ValueError("calibrate_conformal requires at least one residual")
        level = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / n)
        sorted_r = torch.sort(r).values
        idx = min(n - 1, max(0, int(math.ceil(level * n)) - 1))
        quantile = float(sorted_r[idx].item())
        self.conformal_quantile = quantile
        self.calibration_residuals = [float(v) for v in r.tolist()]
        return quantile

    @staticmethod
    def estimate_distortion_attn(
        attn_probs: Any,
        v_out: Any,
        o: Any,
        w_o_cov: Any,
        k_var: float,
        v_var: float,
        bits_k: int,
        bits_v: int,
    ) -> float:
        """AATC attention-output distortion bound.

        ``sum_i a_i^2 ||v_i W_O - o||^2 q_c^2 E[δk^2] + a_i^2 E[δv^2] ||W_O_c||_F^2``
        with quantization error variance scaled by ``2^(-2b)``.
        """
        a = _as_float_tensor(attn_probs)
        v = _as_float_tensor(v_out)
        out = _as_float_tensor(o)
        w = _as_float_tensor(w_o_cov)
        if bits_k < 1 or bits_v < 1:
            raise ValueError("bits_k and bits_v must be >= 1")
        # Flatten attention to [..., Tk] and align the key axis with v_out.
        a2 = a ** 2
        if a2.dim() >= 3:
            a2 = a2.reshape(-1, a2.shape[-1]).sum(dim=0)
        else:
            a2 = a2.reshape(-1)
        if v.dim() == 1:
            v = v.unsqueeze(0)
        tk = int(a2.shape[0])
        if int(v.shape[-2]) != tk:
            raise ValueError(
                f"attention key axis ({tk}) != v_out key axis ({v.shape[-2]})"
            )
        # Broadcast o to each token's value projection and compute residual norm^2.
        v_flat = v.reshape(-1, tk, v.shape[-1])
        o_flat = out.reshape(-1, out.shape[-1])
        if o_flat.shape[0] == 1:
            o_flat = o_flat.expand(v_flat.shape[0], -1)
        if w.dim() == 2:
            w_norm_f2 = float((w ** 2).sum().item())
        else:
            w_norm_f2 = float((w.reshape(-1) ** 2).sum().item())
        q_c2 = w_norm_f2
        res = v_flat - o_flat.unsqueeze(1)
        res_norm2 = (res ** 2).sum(dim=-1).mean(dim=0)
        dk2 = max(0.0, float(k_var)) * (2.0 ** (-2 * bits_k))
        dv2 = max(0.0, float(v_var)) * (2.0 ** (-2 * bits_v))
        key_term = float((a2 * res_norm2 * q_c2 * dk2).sum().item())
        val_term = float((a2 * dv2 * (w_norm_f2 ** 2)).sum().item())
        return max(0.0, key_term + val_term)

    @staticmethod
    def retrieval_risk(attn_mass: float, output_sensitivity: float) -> float:
        """Risk of retrieval failure if this block is discarded, in ``[0, 1]``."""
        return min(1.0, max(0.0, float(attn_mass) * (1.0 + float(output_sensitivity))))

    @staticmethod
    def _feature_vector(record: BlockRecord) -> torch.Tensor:
        return torch.tensor(
            [
                record.attn_mass_ema,
                record.output_sensitivity,
                record.k_norm_ema,
                record.v_norm_ema,
                record.q_ema,
            ],
            dtype=torch.float32,
        )

    def analytic_distortion(self, record: BlockRecord, bits: int) -> float:
        scale = 2.0 ** (-2 * bits)
        norm_product = max(0.0, record.k_norm_ema * record.v_norm_ema)
        # Attention mass weights the output-sensitivity residual; key/value
        # norm product weights the quantization noise contribution.
        distortion = (
            record.output_sensitivity * (1.0 + norm_product)
            + record.attn_mass_ema * norm_product
        ) * scale
        return min(1.0, max(0.0, distortion))

    def ucb(self, record: BlockRecord, action: BlockAction) -> float:
        """Upper confidence bound on quality distortion for ``action``."""
        if action.retention is Retention.EVICT:
            return 1.0
        if action.retention is Retention.MERGE:
            p_ret = min(1.0, max(0.0, record.attn_mass_ema))
            merge_cost = 1.0 - p_ret
            if action.precision is Precision.FP16:
                return min(1.0, merge_cost)
            bits = 8 if action.precision is Precision.INT8 else 4
            return min(1.0, merge_cost + self.analytic_distortion(record, bits))
        if action.residency is Residency.HOST:
            # Offloading preserves bits; its cost is a small latency/system term.
            return 0.0
        if action.precision is Precision.FP16:
            return 0.0
        bits = 8 if action.precision is Precision.INT8 else 4
        if self.fitted and self.coef_ is not None:
            mu_model = float(self.predict(self._feature_vector(record)).item())
        else:
            mu_model = 0.0
        mu_analytic = self.analytic_distortion(record, bits)
        mu = max(record.mu_quality, mu_analytic, mu_model)
        sigma = record.sigma_quality if record.sigma_quality > 0 else self.residual_sigma_
        bound = min(1.0, max(0.0, mu + self.conformal_quantile * sigma))
        return bound

    def observe(self, predicted: float, observed: float) -> float:
        """Record one conformal residual and update the quantile."""
        residual = float(observed) - float(predicted)
        self.calibration_residuals.append(abs(residual))
        if self.calibration_residuals:
            self.conformal_quantile = self.calibrate_conformal(
                self.calibration_residuals, alpha=0.05
            )
        return residual


__all__ = ["CalibratedSensitivityEstimator"]
