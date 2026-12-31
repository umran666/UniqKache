"""Joint Block-Action Allocator (M3): per-block retention/precision/residency/recovery."""

from __future__ import annotations

from uniqkache.allocator.cost_model import HardwareCostModel
from uniqkache.allocator.errors import (
    AllocationValidationError,
    AllocatorError,
    InfeasibleAllocationError,
    UncalibratedActionError,
    UnsupportedActionError,
)
from uniqkache.allocator.executor import BlockActionExecutor
from uniqkache.allocator.optimizer import JointBlockActionAllocator
from uniqkache.allocator.sensitivity import CalibratedSensitivityEstimator
from uniqkache.allocator.types import (
    EVICT_ACTION,
    KEEP_FP16_GPU,
    KEEP_INT8_GPU,
    AllocationPlan,
    BlockAction,
    BlockRecord,
    FeedbackRecord,
    HardwareBudget,
    Precision,
    QualityBudget,
    Recovery,
    Residency,
    Retention,
)

__all__ = [
    "AllocationPlan",
    "AllocationValidationError",
    "AllocatorError",
    "BlockAction",
    "BlockActionExecutor",
    "BlockRecord",
    "EVICT_ACTION",
    "FeedbackRecord",
    "HardwareBudget",
    "HardwareCostModel",
    "InfeasibleAllocationError",
    "JointBlockActionAllocator",
    "KEEP_FP16_GPU",
    "KEEP_INT8_GPU",
    "CalibratedSensitivityEstimator",
    "Precision",
    "QualityBudget",
    "Recovery",
    "Residency",
    "Retention",
    "UncalibratedActionError",
    "UnsupportedActionError",
]
