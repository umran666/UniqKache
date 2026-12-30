"""Foveated importance policy: norm x norm salience plus recency.

This is the pure-policy companion to
:class:`~uniqkache.cache.foveated.FoveatedKVCache`. It deliberately consumes
only :class:`~uniqkache.cache.types.PolicyState` signals (no attention weights,
``uses_attention = False``), so the policy remains a pure ranking function:

    score_i = log1p(||K_i|| * ||V_i|| / (mean + eps)) + beta * recency_i

The cache itself computes the norm product once per compaction (the cache owns
the tensors; the policy must not reach into storage). The product is published
through the optional ``PolicyState.query_relevance`` channel so this policy
stays within the documented one-way dependency.
"""

from __future__ import annotations

import torch

from uniqkache.cache.types import PolicyState
from uniqkache.policies.base import BaseCachePolicy
from uniqkache.policies.registry import register_policy

_EPS = 1e-12


@register_policy
class FoveatedImportancePolicy(BaseCachePolicy):
    """Norm-product salience with a recency tie-breaker.

    Parameters
    ----------
    recency_beta:
        Weight of the normalised absolute-position recency term. ``0.0``
        disables recency.
    """

    name = "foveated_importance"
    uses_attention = False

    def __init__(self, recency_beta: float = 0.25) -> None:
        if recency_beta < 0:
            raise ValueError(f"recency_beta must be >= 0, got {recency_beta}")
        self.recency_beta = float(recency_beta)

    def score(self, state: PolicyState) -> torch.Tensor:
        n = state.num_cached
        if n == 0:
            return torch.zeros(0, dtype=torch.float32, device=state.positions.device)

        positions = state.positions.to(torch.float32)
        lo = positions.min()
        span = positions.max() - lo
        recency = (positions - lo) / span if float(span) >= _EPS else torch.zeros_like(positions)

        if state.query_relevance is not None:
            # Published by FoveatedKVCache: log1p(||K_i|| * ||V_i|| / (mean + eps)).
            salience = state.query_relevance.to(device=positions.device, dtype=torch.float32)
        else:
            # Without cache-published norms, attention mass is the only
            # salience proxy available through the pure PolicyState channel.
            attn = state.cum_attention.to(device=positions.device, dtype=torch.float32)
            salience = torch.log1p(attn / (attn.mean() + _EPS))

        return salience + self.recency_beta * recency

    def state_dict(self) -> dict[str, object]:
        data = super().state_dict()
        data["recency_beta"] = self.recency_beta
        return data


__all__ = ["FoveatedImportancePolicy"]
