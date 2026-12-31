"""Core types for the Joint Block-Action Allocator (M3).

Every KV block carries a four-dimensional action
``(retention, precision, residency, recovery)`` so that no optimization can
silently trade information loss for a byte saving without naming which lever
it pulled. The enum ordering also defines the deterministic tie-break used by
the optimizer: lower precision rank, lower residency rank, lower retention
rank, lower recovery rank.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class Precision(str, Enum):
    FP16 = "fp16"
    INT8 = "int8"
    INT4 = "int4"


class Residency(str, Enum):
    GPU = "gpu"
    HOST = "host"


class Retention(str, Enum):
    KEEP = "keep"
    MERGE = "merge"
    EVICT = "evict"


class Recovery(str, Enum):
    DIRECT = "direct"
    RECOMPUTE = "recompute"


_PRECISION_RANK = {Precision.FP16: 0, Precision.INT8: 1, Precision.INT4: 2}
_RESIDENCY_RANK = {Residency.GPU: 0, Residency.HOST: 1}
_RETENTION_RANK = {Retention.KEEP: 0, Retention.MERGE: 1, Retention.EVICT: 2}
_RECOVERY_RANK = {Recovery.DIRECT: 0, Recovery.RECOMPUTE: 1}


@dataclass(frozen=True)
class BlockAction:
    """One block's joint retention / precision / residency / recovery action."""

    retention: Retention
    precision: Precision
    residency: Residency
    recovery: Recovery

    def __post_init__(self) -> None:
        if self.retention is Retention.EVICT:
            # Eviction discards the block: a precision, host tier or recompute
            # plan for it would be meaningless and unauditable.
            if self.precision is not Precision.FP16 or self.residency is not Residency.GPU:
                raise ValueError("EVICT implies FP16/GPU")
            if self.recovery is not Recovery.DIRECT:
                raise ValueError("EVICT implies DIRECT recovery")

    @property
    def tie_key(self) -> tuple[int, int, int, int]:
        return (
            _PRECISION_RANK[self.precision],
            _RESIDENCY_RANK[self.residency],
            _RETENTION_RANK[self.retention],
            _RECOVERY_RANK[self.recovery],
        )

    def to_dict(self) -> dict[str, str]:
        return {
            "retention": self.retention.value,
            "precision": self.precision.value,
            "residency": self.residency.value,
            "recovery": self.recovery.value,
        }


KEEP_FP16_GPU = BlockAction(Retention.KEEP, Precision.FP16, Residency.GPU, Recovery.DIRECT)
KEEP_INT8_GPU = BlockAction(Retention.KEEP, Precision.INT8, Residency.GPU, Recovery.DIRECT)
EVICT_ACTION = BlockAction(Retention.EVICT, Precision.FP16, Residency.GPU, Recovery.DIRECT)


@dataclass
class BlockRecord:
    """Observable state of one KV block, independent of the action chosen for it."""

    layer_idx: int
    block_idx: int
    start_pos: int
    end_pos: int
    token_count: int
    is_digest: bool = False
    is_sink: bool = False
    is_hot: bool = False
    attn_mass_ema: float = 0.0
    q_ema: float = 0.0
    k_norm_ema: float = 0.0
    v_norm_ema: float = 0.0
    output_sensitivity: float = 0.0
    last_access_step: int = 0
    weight_bytes_fp16: int = 0
    measured_xfer_ms: float | None = None
    measured_recompute_ms: float | None = None
    mu_quality: float = 0.0
    sigma_quality: float = 0.0
    action: BlockAction | None = None
    action_epoch: int = 0

    @property
    def key(self) -> tuple[int, int]:
        return (self.layer_idx, self.block_idx)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["action"] = self.action.to_dict() if self.action is not None else None
        data["key"] = list(self.key)
        return data


@dataclass
class AllocationPlan:
    """Deterministic block-action plan with its predicted budgets and risk."""

    actions: dict[tuple[int, int], BlockAction]
    gpu_bytes: int = 0
    host_bytes: int = 0
    ucb_quality: float = 0.0
    est_ms: float = 0.0
    binding_constraints: list[str] = field(default_factory=list)
    rejected_alternatives: dict[str, list[str]] = field(default_factory=dict)
    plan_epoch: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "actions": {
                f"{layer}:{block}": action.to_dict()
                for (layer, block), action in sorted(self.actions.items())
            },
            "gpu_bytes": self.gpu_bytes,
            "host_bytes": self.host_bytes,
            "ucb_quality": self.ucb_quality,
            "est_ms": self.est_ms,
            "binding_constraints": list(self.binding_constraints),
            "rejected_alternatives": {
                k: list(v) for k, v in sorted(self.rejected_alternatives.items())
            },
            "plan_epoch": self.plan_epoch,
        }


@dataclass(frozen=True)
class HardwareBudget:
    hbm_bytes: int
    host_bytes: int

    def __post_init__(self) -> None:
        if self.hbm_bytes < 0 or self.host_bytes < 0:
            raise ValueError("hardware budgets must be nonnegative")


@dataclass(frozen=True)
class QualityBudget:
    delta_max: float
    alpha: float = 0.05
    latency_max_ms: float | None = None

    def __post_init__(self) -> None:
        if self.delta_max < 0:
            raise ValueError("delta_max must be nonnegative")
        if not 0.0 < self.alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        if self.latency_max_ms is not None and self.latency_max_ms <= 0:
            raise ValueError("latency_max_ms must be positive")


@dataclass
class FeedbackRecord:
    """Observed quality/cost feedback for one plan execution."""

    plan_epoch: int
    step: int
    observed_delta: float
    mu_before: float
    sigma_before: float
    mu_after: float
    sigma_after: float
    residual: float
    conformal_quantile: float
    bytes_on_gpu: int
    bytes_on_host: int
    est_ms: float
    observed_ms: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


__all__ = [
    "AllocationPlan",
    "BlockAction",
    "BlockRecord",
    "EVICT_ACTION",
    "FeedbackRecord",
    "HardwareBudget",
    "KEEP_FP16_GPU",
    "KEEP_INT8_GPU",
    "Precision",
    "QualityBudget",
    "Recovery",
    "Residency",
    "Retention",
]
