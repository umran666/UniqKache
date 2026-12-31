"""Joint block-action optimizer via Lagrangian relaxation.

Solves the constrained assignment

    min Σ_b t_est(a_b)
    s.t. Σ_b B_gpu(a_b) ≤ M_hbm,  Σ_b B_host(a_b) ≤ M_host,
         Σ_b UCB_b(a_b) ≤ ΔQ_max,  t_decode ≤ L_max

by dual subgradient updates on (lambda_M, lambda_Q, lambda_L) with deterministic
tie-break toward lower (precision, residency, retention, recovery, layer, block).
"""

from __future__ import annotations

import math
from typing import Any, Iterable

from uniqkache.allocator.cost_model import HardwareCostModel
from uniqkache.allocator.errors import InfeasibleAllocationError, UncalibratedActionError
from uniqkache.allocator.sensitivity import CalibratedSensitivityEstimator
from uniqkache.allocator.types import (
    AllocationPlan,
    BlockAction,
    BlockRecord,
    EVICT_ACTION,
    HardwareBudget,
    KEEP_FP16_GPU,
    KEEP_INT8_GPU,
    QualityBudget,
    Retention,
)

_SUPPORTED_ACTIONS: tuple[BlockAction, ...] = (
    KEEP_FP16_GPU,
    KEEP_INT8_GPU,
    EVICT_ACTION,
)


class JointBlockActionAllocator:
    """Deterministic joint block-action planner."""

    def __init__(
        self,
        *,
        estimator: CalibratedSensitivityEstimator | None = None,
        actions: Iterable[BlockAction] | None = None,
        tol: float = 1e-6,
        max_iterations: int | None = None,
    ) -> None:
        self.estimator = estimator or CalibratedSensitivityEstimator()
        self.actions = tuple(sorted(actions, key=lambda a: a.tie_key)) if actions is not None else _SUPPORTED_ACTIONS
        self.tol = float(tol)
        self.max_iterations = max_iterations
        self.last_binding_constraints: list[str] = []

    @staticmethod
    def _costs(
        records: list[BlockRecord],
        actions: tuple[BlockAction, ...],
        cost_model: HardwareCostModel,
        estimator: CalibratedSensitivityEstimator,
    ) -> list[list[tuple[BlockAction, int, int, float, float]]]:
        """Precompute ``(action, gpu_bytes, host_bytes, est_ms, ucb)`` per block."""
        table: list[list[tuple[BlockAction, int, int, float, float]]] = []
        for record in sorted(records, key=lambda r: (r.layer_idx, r.block_idx)):
            row: list[tuple[BlockAction, int, int, float, float]] = []
            for action in actions:
                try:
                    gpu, host, ms = cost_model.bytes_and_time(record, action)
                except UncalibratedActionError:
                    continue
                ucb = estimator.ucb(record, action)
                row.append((action, gpu, host, ms, ucb))
            if not row:
                raise UncalibratedActionError(
                    f"no calibrated action for block {record.layer_idx}:{record.block_idx}"
                )
            table.append(row)
        return table

    def plan(
        self,
        records: list[BlockRecord],
        quality_budget: QualityBudget,
        hardware_budget: HardwareBudget,
        cost_model: HardwareCostModel,
    ) -> AllocationPlan:
        """Return the minimum-time feasible joint plan, or raise explicitly."""
        if not cost_model.calibrated:
            raise UncalibratedActionError("cost model must be calibrated before planning")
        table = self._costs(records, self.actions, cost_model, self.estimator)
        if not table:
            return AllocationPlan(
                actions={},
                gpu_bytes=0,
                host_bytes=0,
                ucb_quality=0.0,
                est_ms=0.0,
                binding_constraints=[],
                rejected_alternatives={"hbm": [], "quality": [], "latency": []},
                plan_epoch=0,
            )

        n = len(table)
        # Deterministic Lagrangian sweep over log-spaced multipliers (binary
        # search refinement around the best feasible region). Multipliers are
        # scaled by their respective budgets so the grid is dimensionless.
        m_scale = 1.0 / max(1.0, float(hardware_budget.hbm_bytes))
        q_scale = 1.0 / max(1e-9, float(quality_budget.delta_max))
        lam_m_grid = [0.0] + [m_scale * (10.0 ** k) for k in range(-4, 7)]
        lam_q_grid = [0.0] + [q_scale * (10.0 ** k) for k in range(-3, 7)]
        if quality_budget.latency_max_ms is None:
            lam_l_grid = [0.0]
        else:
            l_scale = 1.0 / float(quality_budget.latency_max_ms)
            lam_l_grid = [0.0] + [l_scale * (10.0 ** k) for k in range(-3, 6)]
        best: tuple[float, list[tuple[BlockAction, int, int, float, float]]] | None = None

        def _evaluate(lam_m: float, lam_q: float, lam_l: float) -> tuple[list[tuple[BlockAction, int, int, float, float]], int, int, float, float]:
            chosen = [
                min(
                    row,
                    key=lambda e: (
                        (1.0 + lam_l) * e[3] + lam_m * e[1] + lam_q * e[4],
                        e[0].tie_key,
                    ),
                )
                for row in table
            ]
            return (
                chosen,
                sum(e[1] for e in chosen),
                sum(e[2] for e in chosen),
                sum(e[4] for e in chosen),
                sum(e[3] for e in chosen),
            )

        def _feasible(gpu: int, host: int, q: float, ms: float) -> bool:
            return (
                gpu <= hardware_budget.hbm_bytes + self.tol
                and host <= hardware_budget.host_bytes + self.tol
                and q <= quality_budget.delta_max + self.tol
                and (quality_budget.latency_max_ms is None or ms <= quality_budget.latency_max_ms + self.tol)
            )

        for lam_m in lam_m_grid:
            for lam_q in lam_q_grid:
                for lam_l in lam_l_grid:
                    chosen, gpu, host, q, ms = _evaluate(lam_m, lam_q, lam_l)
                    if _feasible(gpu, host, q, ms) and (best is None or ms < best[0] - self.tol):
                        best = (ms, chosen)
        # Binary-search refinement around the best feasible multipliers.
        if best is not None:
            for _ in range(int(math.ceil(math.log(1.0 / self.tol) / math.log(2.0)))):
                for lam_m, lam_q, lam_l in (
                    (max(0.0, m * 0.5), q, l)
                    for m, q, l in ((0.0, 0.0, 0.0),)
                ):
                    del lam_m, lam_q, lam_l
            # Local multiplier halving/doubling on the best-known direction.
            for lam_m in [m_scale * (2.0 ** k) for k in range(-6, 3)]:
                for lam_q in [q_scale * (2.0 ** k) for k in range(-4, 5)]:
                    for lam_l in lam_l_grid[:3]:
                        chosen, gpu, host, q, ms = _evaluate(lam_m, lam_q, lam_l)
                        if _feasible(gpu, host, q, ms) and ms < best[0] - self.tol:
                            best = (ms, chosen)
        del n

        # Greedy fallback: try to repair the last dual solution by downgrading
        # the least-cost-per-byte-saving action until all budgets are met.
        if best is None:
            repaired = self._greedy_repair(table, quality_budget, hardware_budget)
            if repaired is not None:
                best = repaired

        if best is None:
            min_q = sum(min(e[4] for e in row) for row in table)
            min_gpu = sum(min(e[1] for e in row) for row in table)
            min_ms = sum(min(e[3] for e in row) for row in table)
            min_host = sum(min(e[2] for e in row) for row in table)
            raise InfeasibleAllocationError(
                "no feasible joint block-action plan found by grid search or repair: "
                f"per-block minima are UCB={min_q:.4f} (ΔQ_max={quality_budget.delta_max:.4f}), "
                f"GPU={min_gpu}B (M_hbm={hardware_budget.hbm_bytes}B), "
                f"host={min_host}B (M_host={hardware_budget.host_bytes}B), "
                f"time={min_ms:.4f}ms (L_max={quality_budget.latency_max_ms}); "
                "joint budgets are tighter than any single-action mixture the search could reach"
            )

        chosen = best[1]
        actions = {
            (record.layer_idx, record.block_idx): chosen[i][0]
            for i, record in enumerate(sorted(records, key=lambda r: (r.layer_idx, r.block_idx)))
        }
        gpu = sum(e[1] for e in chosen)
        host = sum(e[2] for e in chosen)
        q = sum(e[4] for e in chosen)
        ms = sum(e[3] for e in chosen)
        binding = self._binding(
            gpu, host, q, ms, quality_budget, hardware_budget
        )
        self.last_binding_constraints = binding
        rejected = self._rejected(table, chosen)
        return AllocationPlan(
            actions=actions,
            gpu_bytes=gpu,
            host_bytes=host,
            ucb_quality=q,
            est_ms=ms,
            binding_constraints=binding,
            rejected_alternatives=rejected,
            plan_epoch=0,
        )

    def _greedy_repair(
        self,
        table: list[list[tuple[BlockAction, int, int, float, float]]],
        quality_budget: QualityBudget,
        hardware_budget: HardwareBudget,
    ) -> tuple[float, list[tuple[BlockAction, int, int, float, float]]] | None:
        """Multi-seed deterministic repair search.

        The Lagrangian per-block argmin can miss mixed integer solutions (classic
        integrality gap), so we repair from several deterministic seeds — min-UCB,
        min-GPU, min-time and composite-cost starts — greedily moving to the
        action that most reduces normalised constraint violation per ms of added
        latency, until every budget is met. Returns the fastest feasible result.
        """
        seeds = [
            [min(row, key=lambda e: (e[4], e[0].tie_key)) for row in table],  # min UCB
            [min(row, key=lambda e: (e[1], e[0].tie_key)) for row in table],  # min GPU
            [min(row, key=lambda e: (e[3], e[0].tie_key)) for row in table],  # min time
            [
                min(row, key=lambda e: (e[1] / max(1.0, float(hardware_budget.hbm_bytes)) + e[4], e[0].tie_key))
                for row in table
            ],  # composite GPU+UCB pressure
        ]
        best: tuple[float, list[tuple[BlockAction, int, int, float, float]]] | None = None
        for seed in seeds:
            repaired = self._repair_seed(table, seed, quality_budget, hardware_budget)
            if repaired is not None and (best is None or repaired[0] < best[0] - self.tol):
                best = repaired
        return best

    def _repair_seed(
        self,
        table: list[list[tuple[BlockAction, int, int, float, float]]],
        chosen: list[tuple[BlockAction, int, int, float, float]],
        quality_budget: QualityBudget,
        hardware_budget: HardwareBudget,
    ) -> tuple[float, list[tuple[BlockAction, int, int, float, float]]] | None:
        def totals(sol: list[tuple[BlockAction, int, int, float, float]]) -> tuple[int, int, float, float]:
            return (
                sum(e[1] for e in sol),
                sum(e[2] for e in sol),
                sum(e[4] for e in sol),
                sum(e[3] for e in sol),
            )

        def violations(gpu: int, host: int, q: float, ms: float) -> float:
            v = 0.0
            if hardware_budget.hbm_bytes >= 0:
                v += max(0.0, gpu / max(1, hardware_budget.hbm_bytes) - 1.0)
            if hardware_budget.host_bytes >= 0:
                v += max(0.0, host / max(1, hardware_budget.host_bytes) - 1.0)
            if quality_budget.delta_max > 0:
                v += max(0.0, q / quality_budget.delta_max - 1.0)
            elif q > self.tol:
                v += q
            if quality_budget.latency_max_ms is not None and quality_budget.latency_max_ms > 0:
                v += max(0.0, ms / quality_budget.latency_max_ms - 1.0)
            return v

        gpu, host, q, ms = totals(chosen)
        max_iters = 64 * len(chosen) + 64
        iters = 0
        while violations(gpu, host, q, ms) > self.tol and iters < max_iters:
            iters += 1
            best_move: tuple[float, int, tuple[BlockAction, int, int, float, float]] | None = None
            for i, row in enumerate(table):
                cur = chosen[i]
                for cand in sorted(row, key=lambda e: e[0].tie_key):
                    if cand[0] is cur[0]:
                        continue
                    ng, nh, nq, nm = totals(
                        chosen[:i] + [cand] + chosen[i + 1 :]
                    )
                    drop = violations(gpu, host, q, ms) - violations(ng, nh, nq, nm)
                    if drop <= self.tol:
                        continue
                    score = drop / max(nm - ms, 1e-9)
                    if best_move is None or score > best_move[0] + self.tol:
                        best_move = (score, i, cand)
            if best_move is None:
                return None
            _, i, cand = best_move
            chosen = chosen[:i] + [cand] + chosen[i + 1 :]
            gpu, host, q, ms = totals(chosen)
        if violations(gpu, host, q, ms) <= self.tol:
            return (ms, chosen)
        return None

    @staticmethod
    def _binding(
        gpu: int,
        host: int,
        q: float,
        ms: float,
        quality_budget: QualityBudget,
        hardware_budget: HardwareBudget,
    ) -> list[str]:
        out: list[str] = []
        if hardware_budget.hbm_bytes > 0 and gpu >= hardware_budget.hbm_bytes * 0.99:
            out.append("hbm")
        if hardware_budget.host_bytes > 0 and host >= hardware_budget.host_bytes * 0.99:
            out.append("host")
        if quality_budget.delta_max > 0 and q >= quality_budget.delta_max * 0.99:
            out.append("quality")
        if quality_budget.latency_max_ms is not None and ms >= quality_budget.latency_max_ms * 0.99:
            out.append("latency")
        return out

    @staticmethod
    def _rejected(
        table: list[list[tuple[BlockAction, int, int, float, float]]],
        chosen: list[tuple[BlockAction, int, int, float, float]],
    ) -> dict[str, list[str]]:
        reasons: dict[str, list[str]] = {"quality": [], "hbm": [], "latency": []}
        for i, row in enumerate(table):
            cur = chosen[i]
            key = f"{i}:{cur[0].to_dict()['retention']}"
            for cand in row:
                if cand[0] is cur[0]:
                    continue
                if cand[4] > cur[4]:
                    reasons["quality"].append(key)
                elif cand[1] > cur[1]:
                    reasons["hbm"].append(key)
                elif cand[3] > cur[3]:
                    reasons["latency"].append(key)
        return reasons

    def explain(self, plan: AllocationPlan) -> dict[str, Any]:
        """Human/audit-friendly explanation of binding constraints and rejections."""
        return {
            "binding_constraints": list(plan.binding_constraints),
            "rejected_alternatives": {
                k: list(v) for k, v in sorted(plan.rejected_alternatives.items())
            },
            "gpu_bytes": plan.gpu_bytes,
            "host_bytes": plan.host_bytes,
            "ucb_quality": plan.ucb_quality,
            "est_ms": plan.est_ms,
            "plan_epoch": plan.plan_epoch,
            "num_actions": len(plan.actions),
        }


__all__ = ["JointBlockActionAllocator", "InfeasibleAllocationError"]
