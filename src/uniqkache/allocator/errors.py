"""Typed exceptions for the Joint Block-Action Allocator."""

from __future__ import annotations

from uniqkache.utils.errors import UniqKacheError


class AllocatorError(UniqKacheError):
    """Base class for allocator failures."""


class UncalibratedActionError(AllocatorError):
    """An action's cost model has not been calibrated; planning is refused."""


class InfeasibleAllocationError(AllocatorError):
    """No joint action assignment satisfies all hardware/quality/latency budgets."""


class UnsupportedActionError(AllocatorError):
    """An action is declared in the enum but not executable in this milestone."""


class AllocationValidationError(AllocatorError):
    """A plan violates structural invariants or cache budgets."""


__all__ = [
    "AllocationValidationError",
    "AllocatorError",
    "InfeasibleAllocationError",
    "UncalibratedActionError",
    "UnsupportedActionError",
]
