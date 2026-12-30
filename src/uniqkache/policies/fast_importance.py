"""O(T) importance scoring and top-k selection for high-performance caches.

This module is an *implementation optimisation* of the same signal family as
:class:`~uniqkache.policies.token_importance.TokenImportancePolicy`, not a new
heuristic claim. Two costs are removed:

* ``rank_normalize`` calls ``torch.unique(sorted=True, ...)`` on every layer at
  every decode step (a full sort). Here attention is normalised by its mean and
  compressed with ``log1p``, which preserves the monotone ordering of heavy
  tails in O(T) without sorting.
* ``BaseCachePolicy.select`` performs a full stable ``argsort`` followed by a
  second ``sort``. Here ``torch.topk`` selects the survivors in O(T) with an
  exact, deterministic tie-break at the cutoff.

Users who need bit-for-bit agreement with ``token_importance`` should keep that
policy; ``FastImportancePolicy`` is intended for the high-performance cache
path where equal or better quality at lower latency is the objective.
"""

from __future__ import annotations

import torch

from uniqkache.cache.types import PolicyState
from uniqkache.policies.base import BaseCachePolicy
from uniqkache.policies.registry import register_policy
from uniqkache.utils.errors import PolicyError

_EPS = 1e-12
_DEFAULT_WEIGHTS: dict[str, float] = {
    "attention": 1.0,
    "recency": 0.5,
    "frequency": 0.25,
}


@register_policy
class FastImportancePolicy(BaseCachePolicy):
    """Sort-free importance scoring with O(T) top-k selection.

    Parameters
    ----------
    weights:
        Linear weights for ``attention``, ``recency`` and ``frequency``.
    """

    name = "fast_importance"
    uses_attention = True

    def __init__(self, weights: dict[str, float] | None = None) -> None:
        weights = dict(_DEFAULT_WEIGHTS if weights is None else weights)
        unknown = set(weights) - set(_DEFAULT_WEIGHTS)
        if unknown:
            raise ValueError(f"unknown signal(s) {sorted(unknown)}")
        if not any(v != 0 for v in weights.values()):
            raise ValueError("at least one signal weight must be non-zero")
        self.weights = weights

    def score(self, state: PolicyState) -> torch.Tensor:
        """Combine attention, recency and frequency in O(T) without sorting."""
        n = state.num_cached
        if n == 0:
            return torch.zeros(0, dtype=torch.float32, device=state.positions.device)

        attn = state.cum_attention.to(torch.float32)
        recency = state.last_access.to(torch.float32)
        frequency = state.hit_count.to(torch.float32)

        total_weight = sum(self.weights.values())
        out = torch.zeros(n, dtype=torch.float32, device=attn.device)
        if self.weights.get("attention", 0.0):
            # Mean-normalisation makes the term scale-invariant across steps;
            # log1p compresses heavy tails without ranking via torch.unique.
            norm = attn / (attn.mean() + _EPS)
            out = out + self.weights["attention"] * torch.log1p(norm)
        if self.weights.get("recency", 0.0):
            lo = recency.min()
            span = recency.max() - lo
            rec = (recency - lo) / span if float(span) >= _EPS else torch.zeros_like(recency)
            out = out + self.weights["recency"] * rec
        if self.weights.get("frequency", 0.0):
            out = out + self.weights["frequency"] * (
                torch.log1p(frequency) / float(torch.log1p(torch.tensor(n, dtype=torch.float32)))
            )
        return out / total_weight

    def select(
        self,
        scores: torch.Tensor,
        budget: int,
        protect: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Select the ``budget`` highest scores using top-k with exact tie-break.

        Ties at the cutoff are resolved toward lower slot indices, matching the
        deterministic spirit of :meth:`BaseCachePolicy.select` without sorting
        the entire vector.
        """
        if scores.dim() != 1:
            raise PolicyError(f"score() must return a 1-D tensor, got {tuple(scores.shape)}")
        num_cached = int(scores.shape[0])
        if budget < 0:
            raise PolicyError(f"budget must be >= 0, got {budget}")
        if budget >= num_cached:
            return torch.arange(num_cached, device=scores.device, dtype=torch.long)

        if protect is not None:
            if protect.shape[0] != num_cached:
                raise PolicyError("protect mask length does not match score length")
            protected = protect.to(device=scores.device, dtype=torch.bool)
        else:
            protected = torch.zeros(num_cached, dtype=torch.bool, device=scores.device)

        protected_idx = torch.nonzero(protected, as_tuple=False).flatten()
        if protected_idx.numel() > budget:
            raise PolicyError(
                f"policy {self.name!r} was asked to keep {budget} tokens, but "
                f"{protected_idx.numel()} tokens are protected (attention sinks)."
            )
        remaining = budget - int(protected_idx.numel())
        if remaining == 0:
            return torch.sort(protected_idx).values

        masked = scores.clone()
        if protected_idx.numel():
            masked[protected_idx] = float("-inf")

        values, _ = torch.topk(masked, remaining, largest=True, sorted=True)
        cutoff = values[-1]
        above = torch.nonzero(masked > cutoff, as_tuple=False).flatten()
        n_above = int(above.numel())
        if n_above < remaining:
            tied = torch.nonzero(masked == cutoff, as_tuple=False).flatten()
            chosen = torch.cat([above, tied[: remaining - n_above]])
        else:
            chosen = above[:remaining]

        keep = torch.cat([protected_idx, chosen])
        return torch.sort(keep).values

    def state_dict(self) -> dict[str, object]:
        data = super().state_dict()
        data["weights"] = dict(self.weights)
        return data


__all__ = ["FastImportancePolicy"]
