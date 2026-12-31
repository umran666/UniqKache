"""Execution, validation and feedback loop for block-action allocation plans.

Validation is deliberately strict: every plan is checked against hardware and
UCB quality budgets, monotone absolute positions, sink/hot protection, and the
currently supported action space before any cache state is mutated.
"""

from __future__ import annotations

from typing import Any

from uniqkache.allocator.errors import (
    AllocationValidationError,
    UnsupportedActionError,
)
from uniqkache.allocator.sensitivity import CalibratedSensitivityEstimator
from uniqkache.allocator.types import (
    AllocationPlan,
    BlockAction,
    FeedbackRecord,
    HardwareBudget,
    KEEP_FP16_GPU,
    Precision,
    QualityBudget,
    Recovery,
    Residency,
    Retention,
)


class BlockActionExecutor:
    """Validate, apply and observe one :class:`AllocationPlan` at a time."""

    def __init__(
        self,
        *,
        estimator: CalibratedSensitivityEstimator | None = None,
        hardware_budget: HardwareBudget | None = None,
        quality_budget: QualityBudget | None = None,
        ema_alpha: float = 0.3,
    ) -> None:
        if not 0.0 < ema_alpha <= 1.0:
            raise ValueError(f"ema_alpha must be in (0, 1], got {ema_alpha}")
        self.estimator = estimator or CalibratedSensitivityEstimator()
        self.hardware_budget = hardware_budget
        self.quality_budget = quality_budget
        self.ema_alpha = float(ema_alpha)
        self.epoch = 0
        self.history: list[FeedbackRecord] = []

    def validate(self, plan: AllocationPlan, cache: Any) -> bool:
        """Hard-assert plan legality; raise on any violation."""
        records = {
            (r.layer_idx, r.block_idx): r
            for layer in range(cache.num_layers)
            for r in cache.blocks(layer)
        }
        for (layer_idx, block_idx), action in sorted(plan.actions.items()):
            key = (layer_idx, block_idx)
            if key not in records:
                raise AllocationValidationError(f"plan references missing block {key}")
            if action.retention is Retention.EVICT and (
                action.precision is not Precision.FP16 or action.residency is not Residency.GPU
            ):
                raise AllocationValidationError("EVICT implies FP16/GPU")
            if (
                action.residency is Residency.HOST
                or action.recovery is Recovery.RECOMPUTE
                or action.precision is Precision.INT4
                or action.retention is Retention.MERGE
            ):
                raise UnsupportedActionError(
                    f"action {action.to_dict()} is declared but unsupported until M5"
                )
            record = records[key]
            if record.is_sink or record.is_hot:
                if action is not KEEP_FP16_GPU:
                    raise AllocationValidationError(
                        f"protected sink/hot block {key} cannot take {action.to_dict()}"
                    )
            if action.retention is Retention.EVICT and record.is_digest and record.is_sink:
                raise AllocationValidationError("cannot evict sink digest")

        # Monotone absolute positions across blocks in every layer.
        for layer_idx in range(cache.num_layers):
            last_end = -1
            for rec in cache.blocks(layer_idx):
                if rec.start_pos < 0 or rec.end_pos < rec.start_pos:
                    raise AllocationValidationError(
                        f"non-monotone block positions at {rec.key}: "
                        f"[{rec.start_pos}, {rec.end_pos}]"
                    )
                if rec.start_pos < last_end:
                    raise AllocationValidationError(
                        f"absolute positions are not monotone in layer {layer_idx} "
                        f"at block {rec.block_idx}"
                    )
                last_end = rec.end_pos

        stats = cache.allocator_stats()
        gpu_bytes = int(stats.get("gpu_bytes", plan.gpu_bytes))
        host_bytes = int(stats.get("host_bytes", plan.host_bytes))
        if self.hardware_budget is not None:
            if gpu_bytes > self.hardware_budget.hbm_bytes:
                raise AllocationValidationError(
                    f"HBM budget exceeded: {gpu_bytes} > {self.hardware_budget.hbm_bytes}"
                )
            if host_bytes > self.hardware_budget.host_bytes:
                raise AllocationValidationError(
                    f"host budget exceeded: {host_bytes} > {self.hardware_budget.host_bytes}"
                )
        if plan.gpu_bytes > gpu_bytes and gpu_bytes > 0 and self.hardware_budget is not None:
            # Plan may address a subset of blocks; the cache's realized HBM is
            # authoritative and must never exceed the plan's predicted HBM.
            if plan.gpu_bytes > self.hardware_budget.hbm_bytes:
                raise AllocationValidationError("plan HBM exceeds hardware budget")
        if self.quality_budget is not None and plan.ucb_quality > self.quality_budget.delta_max + 1e-9:
            raise AllocationValidationError(
                f"UCB quality budget exceeded: {plan.ucb_quality} > {self.quality_budget.delta_max}"
            )
        return True

    def apply(self, plan: AllocationPlan, cache: Any) -> int:
        """Validate and execute ``plan`` on ``cache``; returns action count."""
        self.validate(plan, cache)
        self.epoch += 1
        plan.plan_epoch = self.epoch
        applied = cache.apply_plan(plan)
        return int(applied)

    def observe(
        self, plan: AllocationPlan, cache: Any, stats: dict[str, Any] | None = None
    ) -> FeedbackRecord:
        """Update EWMA mu/sigma and conformal residual buffer; return feedback."""
        stats = stats or {}
        records = [
            r for layer in range(cache.num_layers) for r in cache.blocks(layer)
        ]
        mu_before = sum(r.mu_quality for r in records) / len(records) if records else 0.0
        sigma_before = sum(r.sigma_quality for r in records) / len(records) if records else 0.0
        observed_delta = stats.get("observed_delta")
        predicted = plan.ucb_quality
        residual = 0.0
        if observed_delta is not None:
            observed = float(observed_delta)
            residual = self.estimator.observe(predicted, observed)
            if hasattr(cache, "update_block_signals"):
                cache.update_block_signals(
                    observed_delta=observed,
                    residual=residual,
                    alpha=self.ema_alpha,
                )
        # Re-read block records AFTER the EWMA update: blocks() returns fresh
        # snapshots, so post-update means must be recomputed from the cache.
        records_after = [
            r for layer in range(cache.num_layers) for r in cache.blocks(layer)
        ]
        mu_after = sum(r.mu_quality for r in records_after) / len(records_after) if records_after else 0.0
        sigma_after = sum(r.sigma_quality for r in records_after) / len(records_after) if records_after else 0.0
        alloc_stats = cache.allocator_stats()
        record = FeedbackRecord(
            plan_epoch=plan.plan_epoch,
            step=int(getattr(cache, "step", 0)),
            observed_delta=float(observed_delta) if observed_delta is not None else predicted,
            mu_before=mu_before,
            sigma_before=sigma_before,
            mu_after=mu_after,
            sigma_after=sigma_after,
            residual=residual,
            conformal_quantile=self.estimator.conformal_quantile,
            bytes_on_gpu=int(alloc_stats.get("gpu_bytes", plan.gpu_bytes)),
            bytes_on_host=int(alloc_stats.get("host_bytes", plan.host_bytes)),
            est_ms=plan.est_ms,
            observed_ms=stats.get("observed_ms"),
        )
        self.history.append(record)
        return record


__all__ = ["BlockActionExecutor", "AllocationValidationError", "UnsupportedActionError"]
