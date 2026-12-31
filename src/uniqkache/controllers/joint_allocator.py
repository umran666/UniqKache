"""Controller bridge from an :class:`AllocationPlan` to :class:`Decision`."""

from __future__ import annotations

from typing import Any

from uniqkache.allocator.cost_model import HardwareCostModel
from uniqkache.allocator.executor import BlockActionExecutor
from uniqkache.allocator.optimizer import JointBlockActionAllocator
from uniqkache.allocator.types import (
    AllocationPlan,
    HardwareBudget,
    Precision,
    QualityBudget,
    Retention,
)
from uniqkache.controllers.adaptive import AdaptiveController
from uniqkache.controllers.types import ActionKind, Constraints, ControllerState, Decision


class JointAllocatorController(AdaptiveController):
    """Drive a :class:`BlockActionKVCache` from a joint allocation plan.

    The planner solves the per-block constrained optimization; the bridge
    reports the resulting aggregate action as a :class:`Decision` with explicit
    reason and rejected alternatives, so the existing controller trace and
    action vocabulary remain auditable.
    """

    def __init__(
        self,
        planner: JointBlockActionAllocator,
        cost_model: HardwareCostModel,
        hardware_budget: HardwareBudget,
        quality_budget: QualityBudget,
        *,
        executor: BlockActionExecutor | None = None,
        constraints: Constraints | None = None,
        allow_recompute: bool = False,
    ) -> None:
        super().__init__(constraints, allow_recompute=allow_recompute)
        self.planner = planner
        self.cost_model = cost_model
        self.hardware_budget = hardware_budget
        self.quality_budget = quality_budget
        self.executor = executor
        self.last_plan: AllocationPlan | None = None

    def plan_and_decide(
        self, cache: Any, *, records: list[Any] | None = None
    ) -> Decision:
        """Plan, apply to ``cache``, and record the resulting decision."""
        if records is None:
            records = [
                r for layer in range(cache.num_layers) for r in cache.blocks(layer)
            ]
        plan = self.planner.plan(
            records, self.quality_budget, self.hardware_budget, self.cost_model
        )
        if self.executor is not None:
            self.executor.apply(plan, cache)
        else:
            cache.apply_plan(plan)
        self.last_plan = plan
        decision = self._decision_from_plan(plan)
        self.trace.append(decision)
        return decision

    @staticmethod
    def _decision_from_plan(plan: AllocationPlan) -> Decision:
        evicts = sum(1 for a in plan.actions.values() if a.retention is Retention.EVICT)
        if evicts:
            kind = ActionKind.EVICT
        elif any(a.precision is not Precision.FP16 for a in plan.actions.values()):
            kind = ActionKind.COMPRESS
        else:
            kind = ActionKind.RETAIN
        binding = ", ".join(plan.binding_constraints) or "none"
        alternatives = [
            f"{reason}: {len(blocks)} block(s)" for reason, blocks in plan.rejected_alternatives.items()
            if blocks
        ]
        return Decision(
            kind=kind,
            layer_idx=None,
            reason=(
                f"joint block-action plan epoch={plan.plan_epoch}: "
                f"gpu_bytes={plan.gpu_bytes}, ucb={plan.ucb_quality:.4f}, "
                f"est_ms={plan.est_ms:.3f}, evictions={evicts}, binding={binding}"
            ),
            binding_constraint=binding,
            alternatives=alternatives,
        )

    def decide(self, state: ControllerState) -> Decision:
        """Return the last plan's decision, or fall back to adaptive rules."""
        if self.last_plan is not None:
            decision = self._decision_from_plan(self.last_plan)
            self.trace.append(decision)
            return decision
        return super().decide(state)

    def state_dict(self) -> dict[str, object]:
        data = super().state_dict()
        data["joint_allocator"] = self.last_plan.to_dict() if self.last_plan else None
        return data


__all__ = ["JointAllocatorController"]
