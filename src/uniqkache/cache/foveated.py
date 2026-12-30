"""FoveatedKV: quality-preserving, latency-aware KV-cache compaction.

Why this module exists
----------------------
Pure hard eviction at a small token budget destroys real-model quality: at
capacity 256 on a 1024-token context, ``sliding_window`` / ``token_importance``
/ ``fast_importance`` raise WikiText-2 perplexity by 10-33% and lose the
needle-in-a-haystack retrieval completely, because every evicted token's
information is gone forever. FoveatedKV instead treats the cache as a fovea:
a small, sharp centre (attention sinks and the newest hot tail) and a
lower-resolution periphery in which contiguous runs of tokens are compacted
into one weighted *digest* slot rather than deleted.

Three mechanisms compose here:

M1 — information-preserving compaction (default; not hard eviction)
    Per-layer budgets follow a pyramid across depth (early layers keep more
    tokens), sink tokens and a hot tail are protected, and the middle is
    partitioned into contiguous runs of ``merge_size`` tokens. The lowest-mass
    runs are replaced by one weighted digest each: keys are un-rotated with
    inverse RoPE (fp32), averaged with weights ``alpha_i = 1 + lambda*score_i``,
    re-rotated at the weighted mean position, and stored as a single slot with
    ``is_digest=True``. All merge arithmetic is fp32. Slots are re-ordered
    chronologically so absolute positions remain monotone. Setting
    ``merge_size=0`` selects the hard-eviction ablation.

M2 — Quest-style decode-time query-aware page sieve
    Per-page ``Kmax`` / ``Kmin`` bounds (page size 16) are maintained in fp32.
    At single-query decode the cache scores each page by
    ``max(q·Kmax_b, q·Kmin_b)/sqrt(D)`` and attends only to the top pages plus
    sink / hot / digest pages, skipping the sieve on the first two layers and
    whenever ``Tq > 1`` (prefill / quality). Query-derived page scores are
    accumulated into ``cum_block_attention``.

M3 — cache-owned fused attention and cached RoPE tables
    :meth:`FoveatedKVCache.attention` runs ``F.scaled_dot_product_attention``
    (with GQA support) on the compact selected K/V. RoPE cos/sin tables are
    cached in fp32 keyed by ``(device, theta, max_pos, dtype)`` so
    ``apply_rope`` is a single fused expression.

The public surface is compatible with :class:`~uniqkache.cache.fast_cache.FastKVCache`
(and therefore with :class:`~uniqkache.cache.kv_cache.KVCache`), so existing
model backends, generation loops and quality evaluators drive it unchanged.
With ``evict_block=0`` and a non-evicting budget no compaction or sieve runs,
and the cache reproduces the reference path bit-for-bit.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

from uniqkache.cache.fast_cache import (
    _GROWTH_MIN,
    FastKVCache,
    FastKVStore,
    FastLayerMetadata,
    FastLayerStorage,
)
from uniqkache.cache.metadata import reduce_attention
from uniqkache.cache.stream_quant import StreamingQuantLayer
from uniqkache.cache.types import CacheConfig, CacheStats, PolicyState
from uniqkache.policies.foveated import FoveatedImportancePolicy
from uniqkache.utils.errors import CacheStateError, PolicyError

_EPS = 1e-12


# ---------------------------------------------------------------------------
# RoPE helpers and table cache (M3)
# ---------------------------------------------------------------------------


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Half-split rotary pairing matching ``synthetic.apply_rope`` and HF Llama."""
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


_INV_FREQ_CACHE: dict[tuple[str, float, int], torch.Tensor] = {}


def _inv_freq(head_dim: int, theta: float, device: torch.device) -> torch.Tensor:
    key = (str(device), float(theta), int(head_dim))
    inv = _INV_FREQ_CACHE.get(key)
    if inv is None:
        inv = 1.0 / (
            float(theta)
            ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
        )
        _INV_FREQ_CACHE[key] = inv
    return inv


def _rope_cos_sin(
    positions: torch.Tensor, head_dim: int, theta: float, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return fp32 ``(cos, sin)`` of shape ``[T, D]`` for ``positions``."""
    inv_freq = _inv_freq(head_dim, theta, device)
    pos = positions.to(device=device, dtype=torch.float32).reshape(-1)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()


def _table_capacity(max_pos: int) -> int:
    """Round a required table length up to a stable bucket (avoids per-step realloc)."""
    cap = 1024
    while cap < max_pos:
        cap *= 2
    return cap


# keyed by (device, theta, table_capacity, dtype, head_dim) -> (cos, sin) fp32
_ROPE_TABLE_CACHE: dict[tuple[str, float, int, str, int], tuple[torch.Tensor, torch.Tensor]] = {}


def rope_tables(
    positions: torch.Tensor,
    dtype: torch.dtype = torch.float32,
    theta: float = 10000.0,
    *,
    head_dim: int | None = None,
    max_pos: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(cos, sin)`` for ``positions`` from an fp32 table cache.

    The table is keyed by ``(device, theta, max_pos, dtype)`` where ``max_pos``
    is the table capacity (a power-of-two bucket that covers the requested
    maximum position). Tables are stored in fp32 and cast to ``dtype`` at use,
    which reproduces ``apply_rope``'s previous ``emb.cos().to(x.dtype)``
    rounding exactly.
    """
    pos = positions.reshape(-1)
    device = pos.device
    if head_dim is None:
        raise CacheStateError("rope_tables requires head_dim")
    n = int(pos.numel())
    if max_pos is None:
        max_pos = int(pos.max().item()) + 1 if n else 1
    cap = _table_capacity(max(int(max_pos), n, 1))
    key = (str(device), float(theta), cap, str(dtype), int(head_dim))
    table = _ROPE_TABLE_CACHE.get(key)
    if table is None:
        full_positions = torch.arange(cap, device=device, dtype=torch.float32)
        cos_full, sin_full = _rope_cos_sin(full_positions, head_dim, theta, device)
        table = (cos_full, sin_full)
        _ROPE_TABLE_CACHE[key] = table
    cos_full, sin_full = table
    if n:
        idx = pos.to(device=device, dtype=torch.long)
        cos = cos_full.index_select(0, idx).to(dtype)
        sin = sin_full.index_select(0, idx).to(dtype)
    else:
        cos = torch.empty((0, head_dim), dtype=dtype, device=device)
        sin = torch.empty((0, head_dim), dtype=dtype, device=device)
    return cos, sin


def apply_rope_fp32(x: torch.Tensor, positions: torch.Tensor, theta: float = 10000.0) -> torch.Tensor:
    """Apply RoPE to ``[B, H, T, D]`` in fp32."""
    cos, sin = _rope_cos_sin(positions, x.shape[-1], theta, x.device)
    cos = cos[None, None, :, :]
    sin = sin[None, None, :, :]
    return x * cos + _rotate_half(x) * sin


def inverse_rope_fp32(
    x: torch.Tensor, positions: torch.Tensor, theta: float = 10000.0
) -> torch.Tensor:
    """Un-rotate RoPE'd keys: ``R(p)^{-1} x = R(-p) x = x*cos - rot(x)*sin``."""
    cos, sin = _rope_cos_sin(positions, x.shape[-1], theta, x.device)
    cos = cos[None, None, :, :]
    sin = sin[None, None, :, :]
    return x * cos - _rotate_half(x) * sin


def _repeat_kv(x: torch.Tensor, groups: int) -> torch.Tensor:
    if groups == 1:
        return x
    batch, heads, seq, dim = x.shape
    return x[:, :, None, :, :].expand(batch, heads, groups, seq, dim).reshape(
        batch, heads * groups, seq, dim
    )


def _topk_indices(scores: torch.Tensor, k: int) -> torch.Tensor:
    """Top-``k`` indices with deterministic tie-break toward lower slot index."""
    n = int(scores.shape[0])
    if k >= n:
        return torch.arange(n, device=scores.device, dtype=torch.long)
    values, _ = torch.topk(scores, k, largest=True, sorted=True)
    cutoff = values[-1]
    above = torch.nonzero(scores > cutoff, as_tuple=False).flatten()
    if int(above.numel()) < k:
        tied = torch.nonzero(scores == cutoff, as_tuple=False).flatten()
        chosen = torch.cat([above, tied[: k - int(above.numel())]])
    else:
        chosen = above[:k]
    return chosen


def _lowest_indices(scores: torch.Tensor, k: int) -> torch.Tensor:
    """Lowest-``k`` indices with deterministic tie-break toward lower slot index."""
    return _topk_indices(-scores, k)


def pyramid_budgets(
    num_layers: int,
    total_capacity: int,
    *,
    gamma: float = 0.4,
    min_budget: int = 1,
) -> list[int]:
    """Allocate ``total_capacity`` across layers as a depth pyramid.

    ``w_l = 1 - gamma * l / (L - 1)``; ``C_l = round(C_total * w_l / sum(w))``.
    The largest-remainder rounding keeps ``sum(C_l) == C_total`` exactly
    whenever the minimum-budget floor allows it. Budgets are non-increasing
    with depth (early layers get more tokens).
    """
    if num_layers < 1:
        raise CacheStateError(f"num_layers must be >= 1, got {num_layers}")
    if total_capacity < 1:
        raise CacheStateError(f"total_capacity must be >= 1, got {total_capacity}")
    if not 0.0 <= gamma < 1.0:
        raise CacheStateError(f"pyramid gamma must be in [0, 1), got {gamma}")
    min_budget = max(int(min_budget), 1)
    if num_layers == 1:
        return [max(total_capacity, min_budget)]
    weights = [1.0 - gamma * l / (num_layers - 1) for l in range(num_layers)]
    weight_sum = sum(weights)
    exact = [total_capacity * w / weight_sum for w in weights]
    floors = [int(math.floor(x)) for x in exact]
    remainder = total_capacity - sum(floors)
    order = sorted(range(num_layers), key=lambda i: (exact[i] - floors[i], -i), reverse=True)
    budgets = list(floors)
    for i in order[: max(remainder, 0)]:
        budgets[i] += 1
    if min(budgets) < min_budget:
        if min_budget * num_layers >= total_capacity:
            # Degenerate: the protected floor alone exceeds the total budget.
            return [min_budget] * num_layers
        # Raise under-budget layers to the floor and take the difference from
        # the largest layers (which have the most headroom).
        for i in range(num_layers):
            if budgets[i] < min_budget:
                need = min_budget - budgets[i]
                budgets[i] = min_budget
                j = 0
                while need > 0:
                    take = min(need, budgets[j] - min_budget)
                    if take > 0:
                        budgets[j] -= take
                        need -= take
                    j += 1
    return budgets


# ---------------------------------------------------------------------------
# Foveated metadata / storage / store
# ---------------------------------------------------------------------------


class FoveatedLayerMetadata(FastLayerMetadata):
    """Preallocated per-token signals plus foveation bookkeeping.

    Adds the per-slot importance score, digest flag, output-aware EMA signal,
    current sieve selection and per-page cumulative attention on top of
    :class:`FastLayerMetadata`'s positions/recency/attention/hit buffers.
    """

    def __init__(
        self,
        num_sinks: int = 0,
        *,
        device: torch.device,
        alloc_cap: int,
        block_size: int = 16,
    ) -> None:
        self.block_size = max(int(block_size), 1)
        super().__init__(num_sinks=num_sinks, device=device, alloc_cap=alloc_cap)

    def _alloc_buffers(self) -> None:
        super()._alloc_buffers()
        alloc = self._alloc
        device = self._device
        self._score_buf = torch.zeros(alloc, dtype=torch.float32, device=device)
        self._is_digest_buf = torch.zeros(alloc, dtype=torch.bool, device=device)
        self._output_score_buf = torch.zeros(alloc, dtype=torch.float32, device=device)
        self._count_buf = torch.ones(alloc, dtype=torch.float32, device=device)
        self._selected_buf = torch.zeros(alloc, dtype=torch.long, device=device)
        self._selected_count = 0
        self._attention_seen = False
        self._output_seen = False
        n_pages = max((alloc + self.block_size - 1) // self.block_size, 1)
        self._page_attention_buf = torch.zeros(n_pages, dtype=torch.float32, device=device)

    def _grow(self, needed: int, cap: int | None) -> None:
        old_alloc = self._alloc
        old_score = self._score_buf
        old_digest = self._is_digest_buf
        old_output = self._output_score_buf
        old_count = self._count_buf
        old_selected = self._selected_buf
        old_page_attention = self._page_attention_buf
        super()._grow(needed, cap)
        if self._alloc > old_alloc:
            new_alloc = self._alloc
            device = self._device
            n = self._num_tokens
            self._score_buf = torch.zeros(new_alloc, dtype=torch.float32, device=device)
            self._is_digest_buf = torch.zeros(new_alloc, dtype=torch.bool, device=device)
            self._output_score_buf = torch.zeros(new_alloc, dtype=torch.float32, device=device)
            self._count_buf = torch.ones(new_alloc, dtype=torch.float32, device=device)
            self._selected_buf = torch.zeros(new_alloc, dtype=torch.long, device=device)
            if n:
                self._score_buf[:n] = old_score[:n]
                self._is_digest_buf[:n] = old_digest[:n]
                self._output_score_buf[:n] = old_output[:n]
                self._count_buf[:n] = old_count[:n]
            new_pages = max((new_alloc + self.block_size - 1) // self.block_size, 1)
            if new_pages > old_page_attention.shape[0]:
                self._page_attention_buf = torch.zeros(
                    new_pages, dtype=torch.float32, device=device
                )
                old_pages = old_page_attention.shape[0]
                self._page_attention_buf[:old_pages] = old_page_attention
            else:
                self._page_attention_buf = old_page_attention

    # -- extra properties --------------------------------------------------

    @property
    def scores(self) -> torch.Tensor:
        return self._score_buf[: self._num_tokens]

    @property
    def is_digest(self) -> torch.Tensor:
        return self._is_digest_buf[: self._num_tokens]

    @property
    def output_score(self) -> torch.Tensor:
        return self._output_score_buf[: self._num_tokens]

    @property
    def counts(self) -> torch.Tensor:
        return self._count_buf[: self._num_tokens]

    @property
    def page_attention(self) -> torch.Tensor:
        return self._page_attention_buf

    @property
    def selected_indices(self) -> torch.Tensor:
        return self._selected_buf[: self._selected_count]

    @property
    def selected_count(self) -> int:
        return self._selected_count

    # -- mutations ---------------------------------------------------------

    def append(
        self,
        num_new: int,
        *,
        positions: torch.Tensor | None = None,
        step: int = 0,
        cap: int | None = None,
    ) -> None:
        if num_new <= 0:
            return
        start = self._num_tokens
        super().append(num_new, positions=positions, step=step, cap=cap)
        end = self._num_tokens
        self._score_buf[start:end] = 0.0
        self._is_digest_buf[start:end] = False
        self._output_score_buf[start:end] = 0.0
        self._count_buf[start:end] = 1.0
        self._selected_count = 0

    def keep(self, indices: torch.Tensor) -> None:
        idx = indices.to(device=self._device, dtype=torch.long).reshape(-1)
        n = self._num_tokens
        if idx.numel() and (int(idx.min()) < 0 or int(idx.max()) >= n):
            raise CacheStateError(f"keep indices out of range [0, {n})")
        kept = int(idx.numel())
        score = self._score_buf[:n].index_select(0, idx) if kept else None
        digest = self._is_digest_buf[:n].index_select(0, idx) if kept else None
        output = self._output_score_buf[:n].index_select(0, idx) if kept else None
        counts = self._count_buf[:n].index_select(0, idx) if kept else None
        super().keep(idx)
        if kept:
            assert score is not None and digest is not None and output is not None
            self._score_buf[:kept] = score
            self._is_digest_buf[:kept] = digest
            self._output_score_buf[:kept] = output
            assert counts is not None
            self._count_buf[:kept] = counts
        self._selected_count = 0

    def replace(
        self,
        *,
        positions: torch.Tensor,
        scores: torch.Tensor,
        is_digest: torch.Tensor,
        cum_attention: torch.Tensor,
        last_access: torch.Tensor,
        hit_count: torch.Tensor,
        output_score: torch.Tensor,
        counts: torch.Tensor,
    ) -> None:
        """Overwrite all per-slot state after a compaction pass."""
        n_new = int(positions.shape[0])
        if n_new > self._alloc:
            self._grow(n_new, None)
        device = self._device
        self._positions_buf[:n_new] = positions.to(device=device, dtype=torch.long)
        self._last_access_buf[:n_new] = last_access.to(device=device, dtype=torch.long)
        self._cum_attention_buf[:n_new] = cum_attention.to(device=device, dtype=torch.float32)
        self._hit_count_buf[:n_new] = hit_count.to(device=device, dtype=torch.long)
        self._score_buf[:n_new] = scores.to(device=device, dtype=torch.float32)
        self._is_digest_buf[:n_new] = is_digest.to(device=device, dtype=torch.bool)
        self._output_score_buf[:n_new] = output_score.to(device=device, dtype=torch.float32)
        self._count_buf[:n_new] = counts.to(device=device, dtype=torch.float32)
        self._num_tokens = n_new
        self._next_position_valid = False
        self._selected_count = 0

    def clear_selected(self) -> None:
        self._selected_count = 0

    def set_selected(self, indices: torch.Tensor) -> None:
        idx = indices.to(device=self._device, dtype=torch.long).reshape(-1)
        count = int(idx.numel())
        if count > self._alloc:
            self._grow(count, None)
        self._selected_buf[:count] = idx
        self._selected_count = count

    def resize_pages(self, n_pages: int) -> None:
        if n_pages > self._page_attention_buf.shape[0]:
            grown = torch.zeros(n_pages, dtype=torch.float32, device=self._device)
            grown[: self._page_attention_buf.shape[0]] = self._page_attention_buf
            self._page_attention_buf = grown

    def note_page_attention(self, page_sums: torch.Tensor) -> None:
        n_pages = int(page_sums.shape[0])
        if n_pages == 0:
            return
        self.resize_pages(n_pages)
        self._page_attention_buf[:n_pages] += page_sums.to(
            device=self._device, dtype=torch.float32
        )

    def rebuild_page_attention(self, token_weights: torch.Tensor, block_size: int) -> None:
        """Rebuild per-page attention sums from per-token cumulative attention."""
        n = int(token_weights.shape[0])
        n_pages = (n + block_size - 1) // block_size if n else 0
        self.resize_pages(max(n_pages, 1))
        self._page_attention_buf.zero_()
        if n_pages:
            page_idx = torch.arange(n, device=self._device) // block_size
            sums = torch.zeros(n_pages, dtype=torch.float32, device=self._device)
            sums.scatter_add_(0, page_idx, token_weights.to(torch.float32))
            self._page_attention_buf[:n_pages] = sums

    def note_attention(
        self, weights: torch.Tensor, step: int, threshold: float = 1e-6
    ) -> None:
        """In-place attention update without boolean-index host sync."""
        w = weights.to(device=self._device, dtype=torch.float32).reshape(-1)
        n = self._num_tokens
        if w.shape[0] != n:
            raise CacheStateError(
                f"attention weights have length {w.shape[0]} but the layer holds {n} tokens"
            )
        if n == 0:
            return
        self._cum_attention_buf[:n] += w
        accessed = w > threshold
        self._hit_count_buf[:n] += accessed.to(torch.long)
        self._last_access_buf[:n].masked_fill_(accessed, int(step))
        self._attention_seen = True

    def clear(self) -> None:
        super().clear()
        self._page_attention_buf.zero_()
        self._selected_count = 0
        self._attention_seen = False
        self._output_seen = False


class FoveatedLayerStorage(FastLayerStorage):
    """Fast layer storage plus page bounds and digest bookkeeping."""

    def __init__(
        self,
        *,
        layer_idx: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
        batch_size: int,
        num_sinks: int,
        capacity: int | None,
        block_size: int = 16,
    ) -> None:
        self.block_size = max(int(block_size), 1)
        self.track_pages = True
        super().__init__(
            layer_idx=layer_idx,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            dtype=dtype,
            device=device,
            batch_size=batch_size,
            num_sinks=num_sinks,
            capacity=capacity,
        )
        self.metadata = FoveatedLayerMetadata(
            num_sinks=num_sinks,
            device=device,
            alloc_cap=self._alloc,
            block_size=self.block_size,
        )
        page_alloc = max((self._alloc + self.block_size - 1) // self.block_size, 1)
        self._page_max = torch.empty(
            (batch_size, num_kv_heads, page_alloc, head_dim),
            dtype=torch.float32,
            device=device,
        )
        self._page_min = torch.empty_like(self._page_max)
        self._n_pages = 0
        self.compaction_count = 0
        self._num_digests_tensor = torch.zeros((), dtype=torch.long, device=device)

    @property
    def num_digests(self) -> int:
        return int(self._num_digests_tensor.item())

    @num_digests.setter
    def num_digests(self, value: int | torch.Tensor) -> None:
        if isinstance(value, torch.Tensor):
            self._num_digests_tensor = value
        else:
            self._num_digests_tensor = torch.tensor(
                int(value), dtype=torch.long, device=self.device
            )

    @property
    def n_pages(self) -> int:
        return self._n_pages

    @property
    def page_max(self) -> torch.Tensor:
        return self._page_max

    @property
    def page_min(self) -> torch.Tensor:
        return self._page_min

    def _ensure_page_alloc(self, n_pages: int) -> None:
        current = self._page_max.shape[2]
        if n_pages <= current:
            return
        new_alloc = max(n_pages, current * 2)
        shape = (self.batch_size, self.num_kv_heads, new_alloc, self.head_dim)
        new_max = torch.empty(shape, dtype=torch.float32, device=self.device)
        new_min = torch.empty(shape, dtype=torch.float32, device=self.device)
        if self._n_pages:
            new_max[:, :, : self._n_pages, :] = self._page_max[:, :, : self._n_pages, :]
            new_min[:, :, : self._n_pages, :] = self._page_min[:, :, : self._n_pages, :]
        self._page_max = new_max
        self._page_min = new_min

    def _update_pages(self, start: int, end: int) -> None:
        if end <= start or not self.track_pages:
            return
        bs = self.block_size
        n_pages = (end + bs - 1) // bs
        self._ensure_page_alloc(n_pages)
        first = start // bs
        lo_full = first * bs
        full_pages = (end - lo_full) // bs
        if full_pages > 0:
            seg = self._keys_buf[
                :, :, lo_full : lo_full + full_pages * bs, :
            ].to(torch.float32).view(
                self.batch_size, self.num_kv_heads, full_pages, bs, self.head_dim
            )
            self._page_max[:, :, first : first + full_pages, :] = seg.amax(dim=3)
            self._page_min[:, :, first : first + full_pages, :] = seg.amin(dim=3)
        tail_start = lo_full + full_pages * bs
        if tail_start < end:
            tail = self._keys_buf[:, :, tail_start:end, :].to(torch.float32)
            tpage = tail_start // bs
            self._page_max[:, :, tpage, :] = tail.amax(dim=2)
            self._page_min[:, :, tpage, :] = tail.amin(dim=2)
        self._n_pages = n_pages

    def _rebuild_pages(self) -> None:
        n = self.num_tokens
        bs = self.block_size
        if n == 0:
            self._n_pages = 0
            return
        n_pages = (n + bs - 1) // bs
        self._ensure_page_alloc(n_pages)
        kf = self._keys_buf[:, :, :n, :].to(torch.float32)
        pad = n_pages * bs - n
        if pad:
            neg_inf = kf.new_full((self.batch_size, self.num_kv_heads, pad, self.head_dim), float("-inf"))
            pos_inf = kf.new_full((self.batch_size, self.num_kv_heads, pad, self.head_dim), float("inf"))
            kf_max = torch.cat([kf, neg_inf], dim=2)
            kf_min = torch.cat([kf, pos_inf], dim=2)
        else:
            kf_max = kf_min = kf
        shape = (self.batch_size, self.num_kv_heads, n_pages, bs, self.head_dim)
        self._page_max[:, :, :n_pages, :] = kf_max.view(shape).amax(dim=3)
        self._page_min[:, :, :n_pages, :] = kf_min.view(shape).amin(dim=3)
        self._n_pages = n_pages

    def append(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
        *,
        positions: torch.Tensor | None = None,
        step: int = 0,
    ) -> None:
        start = self.num_tokens
        super().append(keys, values, positions=positions, step=step)
        self._update_pages(start, self.num_tokens)

    def keep(self, indices: torch.Tensor) -> int:
        removed = super().keep(indices)
        self._rebuild_pages()
        self.metadata.rebuild_page_attention(self.metadata.cum_attention, self.block_size)
        return removed

    def exact_topk(
        self,
        query: torch.Tensor,
        scale: float,
        *,
        budget: int,
        sinks: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact top-token selection over full-precision resident K/V."""
        keys, values = self.keys, self.values
        assert keys is not None and values is not None
        b, hq, tq, d = query.shape
        hkv = keys.shape[1]
        groups = max(hq // hkv, 1)
        n = keys.shape[2]
        q2 = query.to(keys.dtype).reshape(b, hkv, groups, d)  # tq == 1
        # Operand order matters on CUDA: (keys @ q^T) has M=n (parallel over
        # tokens) instead of M=1 GEMV rows, ~5x faster at decode shapes.
        scores = torch.matmul(keys, q2.transpose(-1, -2))  # [B,Hkv,n,G]
        token_score = scores.amax(dim=-1).amax(dim=1).to(torch.float32) * scale
        s_eff = min(sinks, n)
        take = min(max(budget - s_eff, 0), n)
        if take > 0:
            chosen = torch.topk(token_score, take, dim=-1).indices  # [B, take]
            idx = (
                torch.cat(
                    [torch.arange(s_eff, dtype=torch.long, device=self.device).unsqueeze(0).expand(b, -1), chosen],
                    dim=-1,
                )
                if s_eff
                else chosen
            )
        else:
            idx = torch.arange(s_eff, dtype=torch.long, device=self.device).unsqueeze(0).expand(b, -1)
        gather = idx.unsqueeze(1).unsqueeze(-1).expand(b, hkv, -1, d)
        return keys.gather(2, gather), values.gather(2, gather)

    def write_compacted(
        self,
        *,
        keys: torch.Tensor,
        values: torch.Tensor,
        positions: torch.Tensor,
        scores: torch.Tensor,
        is_digest: torch.Tensor,
        cum_attention: torch.Tensor,
        last_access: torch.Tensor,
        hit_count: torch.Tensor,
        output_score: torch.Tensor,
        counts: torch.Tensor,
    ) -> None:
        """Replace this layer's contents with a compacted set (M1 output)."""
        n_new = int(keys.shape[2])
        if n_new > self._alloc:
            self._grow(n_new)
        if keys.device != self.device or keys.dtype != self.dtype:
            keys = keys.to(device=self.device, dtype=self.dtype)
            values = values.to(device=self.device, dtype=self.dtype)
        self._keys_buf[:, :, :n_new, :] = keys
        self._values_buf[:, :, :n_new, :] = values
        self.metadata.replace(
            positions=positions,
            scores=scores,
            is_digest=is_digest,
            cum_attention=cum_attention,
            last_access=last_access,
            hit_count=hit_count,
            output_score=output_score,
            counts=counts,
        )
        self._rebuild_pages()
        self.compaction_count += 1

    def clear(self) -> None:
        super().clear()
        self._n_pages = 0
        self.compaction_count = 0
        self.num_digests = 0


class FoveatedQuantLayer(StreamingQuantLayer):
    """Streaming residual int8 layer with Quest page bounds over cold blocks.

    All tokens are retained (lossless occupancy): cold blocks live as packed
    int8 with per-channel key scales and per-token value scales, while the
    newest ``residual`` tokens stay in the layer dtype. ``page_max`` /
    ``page_min`` hold per-cold-block Kmax/Kmin in fp32 for the decode-time
    Quest sieve; they are computed from the dequantised block values on flush.
    """

    def __init__(
        self,
        *,
        layer_idx: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
        batch_size: int,
        num_sinks: int,
        capacity: int | None,
        block_size: int = 32,
        residual: int = 32,
    ) -> None:
        super().__init__(
            layer_idx=layer_idx,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            dtype=dtype,
            device=device,
            batch_size=batch_size,
            num_sinks=num_sinks,
            capacity=capacity,
            block_size=block_size,
            residual=residual,
        )
        page_alloc = max(4, (self._cold_alloc + 1))
        self._page_max = torch.empty(
            (batch_size, num_kv_heads, page_alloc, head_dim),
            dtype=torch.float32,
            device=device,
        )
        self._page_min = torch.empty_like(self._page_max)
        self._n_pages = 0
        self._cached_dtype_pair: tuple[torch.Tensor, torch.Tensor] | None = None

    @property
    def n_pages(self) -> int:
        return self._n_pages

    def append(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
        *,
        positions: torch.Tensor | None = None,
        step: int = 0,
    ) -> None:
        self._cached_dtype_pair = None
        super().append(keys, values, positions=positions, step=step)

    def materialize_dtype(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Dequantise the full cache directly into the layer dtype (cached per state)."""
        n = self.num_tokens
        if n == 0:
            empty = torch.empty(
                (self.batch_size, self.num_kv_heads, 0, self.head_dim),
                dtype=self.dtype,
                device=self.device,
            )
            return empty, empty
        cached = self._cached_dtype_pair
        if cached is not None and cached[0].shape[2] == n:
            return cached
        dtype = self.dtype
        b, h, d = self.batch_size, self.num_kv_heads, self.head_dim
        out_k = torch.empty((b, h, n, d), dtype=dtype, device=self.device)
        out_v = torch.empty_like(out_k)
        nc = self._quantized_tokens
        nb = self._num_blocks
        bs = self.block_size
        if nb:
            k_scale = (
                self._cold_k_scale[:, :, :nb, :]
                .to(dtype)
                .repeat_interleave(bs, dim=2)
            )
            v_scale = (
                self._cold_v_scale[:, :, :nb, :, :]
                .reshape(b, h, nc, 1)
                .to(dtype)
            )
            out_k[:, :, :nc, :] = self._cold_k_q[:, :, :nc, :].to(dtype) * k_scale
            out_v[:, :, :nc, :] = self._cold_v_q[:, :, :nc, :].to(dtype) * v_scale
        cursor = nc
        if self._pending_len:
            w = self._pending_len
            out_k[:, :, cursor : cursor + w, :] = self._pending_keys[:, :, :w, :].to(dtype)
            out_v[:, :, cursor : cursor + w, :] = self._pending_values[:, :, :w, :].to(dtype)
            cursor += w
        if self._hot_len:
            hk, hv = self._hot_linear()
            w = self._hot_len
            out_k[:, :, cursor : cursor + w, :] = hk.to(dtype)
            out_v[:, :, cursor : cursor + w, :] = hv.to(dtype)
        self._cached_dtype_pair = (out_k, out_v)
        return out_k, out_v

    @property
    def page_max(self) -> torch.Tensor:
        return self._page_max

    @property
    def page_min(self) -> torch.Tensor:
        return self._page_min

    def _ensure_page_alloc(self, n_pages: int) -> None:
        current = self._page_max.shape[2]
        if n_pages <= current:
            return
        alloc = max(n_pages, current * 2)
        shape = (self.batch_size, self.num_kv_heads, alloc, self.head_dim)
        new_max = torch.empty(shape, dtype=torch.float32, device=self.device)
        new_min = torch.empty(shape, dtype=torch.float32, device=self.device)
        if self._n_pages:
            new_max[:, :, : self._n_pages, :] = self._page_max[:, :, : self._n_pages, :]
            new_min[:, :, : self._n_pages, :] = self._page_min[:, :, : self._n_pages, :]
        self._page_max = new_max
        self._page_min = new_min

    def _append_blocks_batch(
        self, keys: torch.Tensor, values: torch.Tensor, num_blocks: int
    ) -> None:
        if num_blocks <= 0:
            return
        first_block = self._num_blocks
        super()._append_blocks_batch(keys, values, num_blocks)
        end_block = first_block + num_blocks
        self._ensure_page_alloc(end_block)
        bs = self.block_size
        b, hkv, d = self.batch_size, self.num_kv_heads, self.head_dim
        kq = (
            self._cold_k_q[:, :, first_block * bs : end_block * bs, :]
            .view(b, hkv, num_blocks, bs, d)
            .to(torch.float32)
        )
        k32 = kq * self._cold_k_scale[:, :, first_block:end_block, :].unsqueeze(3)
        self._page_max[:, :, first_block:end_block, :] = k32.amax(dim=3)
        self._page_min[:, :, first_block:end_block, :] = k32.amin(dim=3)
        self._n_pages = end_block

    def _append_block(self, keys: torch.Tensor, values: torch.Tensor) -> None:
        super()._append_block(keys, values)
        page = self._num_blocks - 1
        self._ensure_page_alloc(page + 1)
        bs = self.block_size
        start = page * bs
        k32 = self._cold_k_q[:, :, start : start + bs, :].to(torch.float32) * (
            self._cold_k_scale[:, :, page, :].unsqueeze(2)
        )
        self._page_max[:, :, page, :] = k32.amax(dim=2)
        self._page_min[:, :, page, :] = k32.amin(dim=2)
        self._n_pages = page + 1

    def _rebuild_page_bounds(self) -> None:
        nb = self._num_blocks
        if nb == 0:
            self._n_pages = 0
            return
        self._ensure_page_alloc(nb)
        bs = self.block_size
        kq = self._cold_k_q[:, :, : nb * bs, :].view(
            self.batch_size, self.num_kv_heads, nb, bs, self.head_dim
        )
        k32 = kq.to(torch.float32) * self._cold_k_scale[:, :, :nb, :].unsqueeze(3)
        self._page_max[:, :, :nb, :] = k32.amax(dim=3)
        self._page_min[:, :, :nb, :] = k32.amin(dim=3)
        self._n_pages = nb

    def keep(self, indices: torch.Tensor) -> int:
        self._cached_dtype_pair = None
        removed = super().keep(indices)
        self._rebuild_page_bounds()
        return removed

    def clear(self) -> None:
        super().clear()
        self._cached_dtype_pair = None
        self._n_pages = 0

    def page_scores(self, query: torch.Tensor, scale: float) -> torch.Tensor:
        """Quest page scores ``max(q·Kmax_b, q·Kmin_b)/sqrt(D)`` -> ``[B, n_pages]``."""
        n_pages = self._n_pages
        q = query.to(torch.float32)
        bq, hq, _, head_dim = q.shape
        hkv = self.num_kv_heads
        groups = max(hq // hkv, 1)
        q_kv = q.reshape(bq, hkv, groups, 1, head_dim).amax(dim=2).squeeze(2)
        q_col = q_kv.unsqueeze(-1)
        kmax = self._page_max[:, :, :n_pages, :]
        kmin = self._page_min[:, :, :n_pages, :]
        s_max = torch.matmul(kmax, q_col).squeeze(-1)
        s_min = torch.matmul(kmin, q_col).squeeze(-1)
        scores = torch.maximum(s_max, s_min).amax(dim=1) * scale
        return scores

    def exact_topk(
        self,
        query: torch.Tensor,
        scale: float,
        *,
        budget: int,
        sinks: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact top-token sparse decode over packed int8 cold keys.

        Computes the exact query-key dot product for every cold token by
        absorbing its per-channel key scale into the query, then gathers and
        dequantises only the ``budget`` highest-scoring rows. Sinks and the
        exact-dtype residual window are always retained. Unlike Quest's
        per-channel bounding boxes, this never discards a high-attention token
        due to a loose bound, so needle retrieval is preserved.
        """
        b, hq, tq, d = query.shape
        hkv = self.num_kv_heads
        groups = max(hq // hkv, 1)
        dtype = self.dtype
        nc = self._quantized_tokens
        nb = self._num_blocks
        nph = self._pending_len + self._hot_len

        k_parts: list[torch.Tensor] = []
        v_parts: list[torch.Tensor] = []
        if nc:
            bk_scale = self._cold_k_scale[:, :, :nb, :]
            # Exact block-batched Tensor Core scoring: per-block key scales are
            # absorbed into the (tiny) query tiles, so no full-size scale-expanded
            # key buffer is materialised. Selected rows are dequantised below
            # with their exact original per-block scales.
            q2 = query.to(torch.float32).reshape(b, hkv, groups, d)  # tq == 1
            q_s = (q2.unsqueeze(2) * bk_scale.unsqueeze(3)).to(torch.float16)  # [B,Hkv,nb,G,D]
            kq_blocks = (
                self._cold_k_q[:, :, : nb * self.block_size, :]
                .view(b, hkv, nb, self.block_size, d)
                .to(torch.float16)
            )
            cold_scores = torch.matmul(
                kq_blocks.unsqueeze(3), q_s.transpose(-1, -2).unsqueeze(3)
            )  # [B,Hkv,nb,1,bs,G]
            cold_scores = (
                cold_scores.amax(dim=-1).amax(dim=3).amax(dim=1)
                .reshape(b, nc).to(torch.float32) * scale
            )
            s_eff = min(sinks, nc)
            take = min(max(budget - nph - s_eff, 0), nc)
            if take > 0:
                chosen = torch.topk(cold_scores, take, dim=-1).indices  # [B, take]
                if s_eff:
                    sinks_idx = torch.arange(s_eff, dtype=torch.long, device=self.device)
                    cold_idx = torch.cat(
                        [sinks_idx.unsqueeze(0).expand(b, -1), chosen], dim=-1
                    )
                else:
                    cold_idx = chosen
            else:
                cold_idx = torch.arange(s_eff, dtype=torch.long, device=self.device).unsqueeze(0).expand(b, -1)
            gather_k = cold_idx.unsqueeze(1).unsqueeze(-1).expand(b, hkv, -1, d)
            gather_v = cold_idx.unsqueeze(-1)  # [B, m, 1]
            kq = self._cold_k_q[:, :, :nc, :]
            kq_sel = kq.gather(2, gather_k)
            vq_sel = self._cold_v_q[:, :, :nc, :].gather(2, gather_k)
            vs_sel = self._cold_v_scale[:, :, :nb, :, :].reshape(b, hkv, nc, 1).gather(
                2, gather_v.unsqueeze(1).expand(b, hkv, -1, 1)
            )
            block_idx = cold_idx.div(self.block_size, rounding_mode="floor")
            ks_sel = bk_scale.gather(
                2, block_idx.unsqueeze(1).unsqueeze(-1).expand(b, hkv, -1, d)
            )
            k_parts.append(kq_sel.to(dtype) * ks_sel.to(dtype))
            v_parts.append(vq_sel.to(dtype) * vs_sel.to(dtype))
        if self._pending_len:
            w = self._pending_len
            k_parts.append(self._pending_keys[:, :, :w, :].to(dtype))
            v_parts.append(self._pending_values[:, :, :w, :].to(dtype))
        if self._hot_len:
            hk, hv = self._hot_linear()
            k_parts.append(hk.to(dtype))
            v_parts.append(hv.to(dtype))
        if not k_parts:
            empty = torch.empty((b, hkv, 0, d), dtype=dtype, device=self.device)
            return empty, empty
        k_all = k_parts[0] if len(k_parts) == 1 else torch.cat(k_parts, dim=2)
        v_all = v_parts[0] if len(v_parts) == 1 else torch.cat(v_parts, dim=2)
        return k_all, v_all

    def dequantize_blocks(self, block_indices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Dequantise only ``block_indices`` into the layer dtype (no full materialise)."""
        bs = self.block_size
        idx = block_indices.to(device=self.device, dtype=torch.long).reshape(-1)
        nb = self._num_blocks
        b, h, d = self.batch_size, self.num_kv_heads, self.head_dim
        if int(idx.numel()) == 0:
            empty = torch.empty((b, h, 0, d), dtype=self.dtype, device=self.device)
            return empty, empty
        kq = self._cold_k_q[:, :, : nb * bs, :].view(b, h, nb, bs, d).index_select(2, idx)
        vq = self._cold_v_q[:, :, : nb * bs, :].view(b, h, nb, bs, d).index_select(2, idx)
        k_scale = self._cold_k_scale[:, :, :nb, :].index_select(2, idx).unsqueeze(3)
        v_scale = self._cold_v_scale[:, :, :nb, :, :].index_select(2, idx)
        k = (kq.to(torch.float32) * k_scale).reshape(b, h, int(idx.numel()) * bs, d)
        v = (vq.to(torch.float32) * v_scale).reshape(b, h, int(idx.numel()) * bs, d)
        return k.to(self.dtype), v.to(self.dtype)


class FoveatedQuantStore(FastKVStore):
    """Store facade for int8-compressed FoveatedKV layers (lossless occupancy)."""

    def __init__(
        self, config: CacheConfig, *, block_size: int = 32, residual: int = 32
    ) -> None:
        self.config = config
        self.device = torch.device(config.device)
        self.block_size = block_size
        self.residual = residual
        self._layers = [
            FoveatedQuantLayer(
                layer_idx=idx,
                num_kv_heads=config.num_kv_heads,
                head_dim=config.head_dim,
                dtype=config.dtype,
                device=self.device,
                batch_size=config.batch_size,
                num_sinks=config.attention_sinks,
                capacity=config.capacity_for_layer(idx),
                block_size=block_size,
                residual=residual,
            )
            for idx in range(config.num_layers)
        ]

    def bytes_total(self) -> int:
        return sum(layer.payload_bytes() for layer in self._layers)

    def bytes_on_device(self) -> int:
        return self.bytes_total()


class FoveatedKVStore(FastKVStore):
    """Store facade with :class:`FoveatedLayerStorage` layers."""

    def __init__(self, config: CacheConfig, *, block_size: int = 16) -> None:
        self.config = config
        self.device = torch.device(config.device)
        self._layers = [
            FoveatedLayerStorage(
                layer_idx=idx,
                num_kv_heads=config.num_kv_heads,
                head_dim=config.head_dim,
                dtype=config.dtype,
                device=self.device,
                batch_size=config.batch_size,
                num_sinks=config.attention_sinks,
                capacity=config.capacity_for_layer(idx),
                block_size=block_size,
            )
            for idx in range(config.num_layers)
        ]


class _FoveatedAttentionPolicy(FoveatedImportancePolicy):
    """Default policy for :class:`FoveatedKVCache` that requests attention hooks.

    The registered :class:`FoveatedImportancePolicy` keeps ``uses_attention=False``
    for purity. Harnesses decide whether to materialise attention weights by
    reading ``cache.policy.uses_attention``; the foveated cache can use real
    attention mass for its output-aware score, so its default policy advertises
    that it wants them while ranking through the same norm x norm + recency rule.
    """

    uses_attention = True


# ---------------------------------------------------------------------------
# FoveatedKVCache
# ---------------------------------------------------------------------------


class FoveatedKVCache(FastKVCache):
    """KV cache with pyramid budgets, digest compaction, Quest sieve and fused attention.

    Parameters
    ----------
    config:
        Cache shape and budget. An integer ``capacity`` is converted into a
        per-layer pyramid budget whose total equals ``capacity * num_layers``.
    policy:
        Optional explicit policy (used for ``state()`` compatibility). When
        omitted, an attention-aware :class:`FoveatedImportancePolicy` is used.
    auto_enforce:
        Enforce the budget after each append.
    evict_block:
        Amortisation block ``B``. Compaction runs once occupancy exceeds the
        layer budget and trims to at most ``capacity - B`` (``B=0`` trims to
        ``capacity``).
    pyramid_gamma:
        Depth-pyramid decay in ``[0, 1)``.
    merge_size:
        Run length merged into one digest slot. ``0`` selects the hard-eviction
        ablation.
    block_size:
        Page size for the Quest sieve and ``Kmax``/``Kmin`` page bounds.
    sieve_blocks:
        Number of top-scoring pages attended at single-query decode.
    importance_lambda:
        Digest weight slope: ``alpha_i = 1 + lambda * score_i``.
    recency_beta:
        Recency term weight in the importance score.
    hot_tail:
        Number of newest tokens protected from merging.
    sieve_enabled:
        Enable the decode-time Quest page sieve (only active after compaction).
    fused_attention:
        Use cache-owned fused SDPA in :meth:`attention`.
    ema_alpha:
        EMA coefficient for the output-aware signal.
    rope_theta:
        RoPE base used by the inverse/re-rotation math.
    """

    shared_mask_across_layers = True

    def __init__(
        self,
        config: CacheConfig,
        policy: Any = None,
        *,
        auto_enforce: bool = True,
        evict_block: int = 16,
        pyramid_gamma: float = 0.4,
        merge_size: int = 8,
        block_size: int = 16,
        sieve_blocks: int = 4,
        importance_lambda: float = 1.0,
        recency_beta: float = 0.25,
        hot_tail: int = 16,
        sieve_enabled: bool = True,
        fused_attention: bool = True,
        ema_alpha: float = 0.3,
        rope_theta: float = 10000.0,
        sieve_min_tokens: int = 384,
        digest_key_mode: str = "avg",
        digest_value_mode: str = "avg",
        compression: str = "none",
        residual: int = 32,
        quant_block_size: int = 32,
        sieve_mode: str | None = None,
        sieve_top_tokens: int = 128,
        fused_dense: bool = False,
    ) -> None:
        if not 0.0 <= pyramid_gamma < 1.0:
            raise CacheStateError(f"pyramid_gamma must be in [0, 1), got {pyramid_gamma}")
        if merge_size < 0:
            raise CacheStateError(f"merge_size must be >= 0, got {merge_size}")
        if merge_size == 1:
            raise CacheStateError("merge_size=1 merges a run into itself and saves nothing")
        if block_size < 1:
            raise CacheStateError(f"block_size must be >= 1, got {block_size}")
        if sieve_blocks < 1:
            raise CacheStateError(f"sieve_blocks must be >= 1, got {sieve_blocks}")
        if importance_lambda < 0:
            raise CacheStateError(f"importance_lambda must be >= 0, got {importance_lambda}")
        if recency_beta < 0:
            raise CacheStateError(f"recency_beta must be >= 0, got {recency_beta}")
        if hot_tail < 0:
            raise CacheStateError(f"hot_tail must be >= 0, got {hot_tail}")
        if not 0.0 < ema_alpha <= 1.0:
            raise CacheStateError(f"ema_alpha must be in (0, 1], got {ema_alpha}")
        if sieve_min_tokens < 0:
            raise CacheStateError(f"sieve_min_tokens must be >= 0, got {sieve_min_tokens}")
        if digest_key_mode not in {"avg", "rep"}:
            raise CacheStateError(f"digest_key_mode must be 'avg' or 'rep', got {digest_key_mode!r}")
        if digest_value_mode not in {"avg", "rep", "scaled"}:
            raise CacheStateError(
                f"digest_value_mode must be 'avg', 'rep' or 'scaled', got {digest_value_mode!r}"
            )
        if compression not in {"none", "int8"}:
            raise CacheStateError(
                f"compression must be 'none' or 'int8', got {compression!r}"
            )
        if residual < 1:
            raise CacheStateError(f"residual must be >= 1, got {residual}")
        if quant_block_size < 2:
            raise CacheStateError(f"quant_block_size must be >= 2, got {quant_block_size}")
        resolved_sieve_mode = (
            ("exact_topk" if compression == "int8" else "quest")
            if sieve_mode is None
            else sieve_mode
        )
        if resolved_sieve_mode not in {"exact_topk", "quest"}:
            raise CacheStateError(
                f"sieve_mode must be 'exact_topk' or 'quest', got {resolved_sieve_mode!r}"
            )
        if sieve_top_tokens < 1:
            raise CacheStateError(f"sieve_top_tokens must be >= 1, got {sieve_top_tokens}")

        self.compression = compression
        self.residual = int(residual)
        self.quant_block_size = int(quant_block_size)
        self.sieve_mode = resolved_sieve_mode
        self.sieve_top_tokens = int(sieve_top_tokens)
        self.fused_dense = bool(fused_dense)
        self.digest_key_mode = digest_key_mode
        self.digest_value_mode = digest_value_mode
        self.pyramid_gamma = float(pyramid_gamma)
        self.merge_size = int(merge_size)
        self.block_size = int(block_size)
        self.sieve_blocks = int(sieve_blocks)
        self.importance_lambda = float(importance_lambda)
        self.recency_beta = float(recency_beta)
        self.hot_tail = int(hot_tail)
        self.sieve_enabled = bool(sieve_enabled)
        self.fused_attention = bool(fused_attention)
        self.ema_alpha = float(ema_alpha)
        self.rope_theta = float(rope_theta)
        self.sieve_min_tokens = int(sieve_min_tokens)
        self._compressions = 0
        self._merged_tokens = 0
        self._sieve_calls = 0
        self._sieve_slots_selected = 0

        if compression == "int8" and config.capacity is not None:
            raise CacheStateError(
                "compression='int8' keeps every token (lossless occupancy) and requires "
                f"capacity=None, got capacity={config.capacity}"
            )
        if isinstance(config.capacity, int):
            total = config.capacity * config.num_layers
            budgets = pyramid_budgets(
                config.num_layers,
                total,
                gamma=self.pyramid_gamma,
                min_budget=config.attention_sinks + 1,
            )
            config = config.with_capacity(budgets)

        if policy is None:
            policy = _FoveatedAttentionPolicy(recency_beta=self.recency_beta)

        super().__init__(
            config, policy=policy, auto_enforce=auto_enforce, evict_block=evict_block
        )
        # Replace the plain FastKVStore with the mode-appropriate layer store.
        if compression == "int8":
            self._store = FoveatedQuantStore(
                config, block_size=self.quant_block_size, residual=self.residual
            )
        else:
            self._store = FoveatedKVStore(config, block_size=self.block_size)
            for layer in self._store.layers:
                layer.track_pages = self.sieve_enabled
        self._store.config = self.config

    # ------------------------------------------------------------------
    # Stats / introspection
    # ------------------------------------------------------------------

    def stats(self) -> CacheStats:
        result = super().stats()
        result.compressions = self._compressions
        return result

    def foveated_stats(self) -> dict[str, Any]:
        layers = self._store.layers
        budgets = self.config.capacity
        if self.compression == "int8":
            return {
                "compression": "int8",
                "residual": self.residual,
                "quant_block_size": self.quant_block_size,
                "budgets": None,
                "sieve_enabled": self.sieve_enabled,
                "sieve_mode": self.sieve_mode,
                "sieve_top_tokens": self.sieve_top_tokens,
                "sieve_min_tokens": self.sieve_min_tokens,
                "sieve_blocks": self.sieve_blocks,
                "fused_attention": self.fused_attention,
                "sieve_calls": self._sieve_calls,
                "sieve_slots_selected": self._sieve_slots_selected,
                "pages": [layer.n_pages for layer in layers],
                "quantization": [layer.quantization_stats() for layer in layers],
            }
        return {
            "compression": "none",
            "budgets": list(budgets) if isinstance(budgets, list) else budgets,
            "pyramid_gamma": self.pyramid_gamma,
            "merge_size": self.merge_size,
            "block_size": self.block_size,
            "sieve_blocks": self.sieve_blocks,
            "sieve_enabled": self.sieve_enabled,
            "sieve_min_tokens": self.sieve_min_tokens,
            "fused_attention": self.fused_attention,
            "fused_dense": self.fused_dense,
            "sieve_mode": self.sieve_mode,
            "sieve_top_tokens": self.sieve_top_tokens,
            "importance_lambda": self.importance_lambda,
            "recency_beta": self.recency_beta,
            "hot_tail": self.hot_tail,
            "compactions": self._compressions,
            "merged_tokens": self._merged_tokens,
            "sieve_calls": self._sieve_calls,
            "sieve_slots_selected": self._sieve_slots_selected,
            "compaction_counts": [layer.compaction_count for layer in layers],
            "digest_slots": [layer.num_digests for layer in layers],
        }

    def sieve_slot_budget(self) -> int:
        """Maximum number of slots the M2 sieve may attend to."""
        return (
            (self.sieve_blocks + 2) * self.block_size
            + self.config.attention_sinks
            + self.hot_tail
        )

    def state(self, layer_idx: int) -> PolicyState:
        state = super().state(layer_idx)
        if self.compression == "int8":
            return state
        layer = self._store.layer(layer_idx)
        if layer.num_tokens:
            state.query_relevance = self._norm_salience(layer)
        return state

    # ------------------------------------------------------------------
    # Importance signals
    # ------------------------------------------------------------------

    def _norm_salience(self, layer: FoveatedLayerStorage) -> torch.Tensor:
        """``log1p(||K_i|| * ||V_i|| / (mean + eps))`` in fp32, shape ``[n]``."""
        keys, values = layer.keys, layer.values
        if keys is None or values is None:
            return torch.zeros(0, dtype=torch.float32, device=layer.device)
        kn = keys.to(torch.float32).pow(2).sum(dim=-1).sqrt()  # [B, H, n]
        vn = values.to(torch.float32).pow(2).sum(dim=-1).sqrt()
        prod = (kn * vn).mean(dim=0).mean(dim=0)  # [n]
        mu = prod.mean() + _EPS
        return torch.log1p(prod / mu)

    def _layer_scores(self, layer: FoveatedLayerStorage) -> torch.Tensor:
        """Combine norm x norm, recency, attention mass and output signal.

        Uses tensor-only gating (``_attention_seen`` / ``_output_seen`` flags)
        so scoring never forces a device-to-host synchronisation.
        """
        n = layer.num_tokens
        meta = layer.metadata
        score = self._norm_salience(layer)
        pos = meta.positions.to(torch.float32)
        if n > 1:
            lo = pos.min()
            span = (pos.max() - lo).clamp_min(_EPS)
            score = score + self.recency_beta * ((pos - lo) / span)
        if meta._attention_seen:
            attn = meta.cum_attention.to(torch.float32)
            score = score + 0.5 * torch.log1p(attn / (attn.mean() + _EPS))
        if meta._output_seen:
            out = meta.output_score.to(torch.float32)
            score = score + torch.log1p(out / (out.mean() + _EPS))
        return score

    def note_attention(
        self,
        layer_idx: int,
        attention: torch.Tensor,
        *,
        mode: str = "last_query",
        query_index: int | None = None,
    ) -> None:
        """Record attention mass, scatting sieve-selected weights to full slots."""
        layer = self._store.layer(layer_idx)
        meta = layer.metadata
        weights = reduce_attention(attention, mode=mode, query_index=query_index)
        n = layer.num_tokens
        if weights.shape[0] > n:
            # Shared HF mask may be padded to the widest layer; padded keys
            # have zero attention weight so trimming is exact.
            weights = weights[:n]
        if weights.shape[0] != n:
            sel_count = getattr(meta, "selected_count", 0)
            if sel_count and weights.shape[0] == sel_count:
                full = torch.zeros(n, dtype=torch.float32, device=weights.device)
                idx = meta.selected_indices.to(weights.device)
                full[idx] = weights.to(full.device)
                weights = full
        meta.note_attention(weights, step=self._step, threshold=self.config.attention_access_threshold)

    def note_output_signal(
        self,
        layer_idx: int,
        attention: torch.Tensor,
        v_out: torch.Tensor,
    ) -> None:
        """Absorb LaProx / ReST-KV output-aware scores (EMA, alpha=0.3).

        Parameters
        ----------
        attention:
            Post-softmax attention probabilities. Either ``[B, H, Tq, Tk]``
            (the last query row is used for the leave-one-out discrepancy) or a
            reduced tensor whose last dimension is ``Tk``.
        v_out:
            Per-token value projections ``V W_O``. Shape ``[B, H, Tk, D]``
            (full discrepancy path) or ``[B, Tk, H*D]`` (LaProx term only).
        """
        layer = self._store.layer(layer_idx)
        meta = layer.metadata
        n = layer.num_tokens
        if n == 0:
            return
        a = attention.to(device=layer.device, dtype=torch.float32)
        if a.shape[-1] > n:
            a = a[..., :n]
        is_4d = a.dim() == 4
        if is_4d:
            b, h, tq, tk = a.shape
            a_col = a.reshape(b * h * tq, tk)
            a_l2 = a_col.norm(dim=0)
            a_last = a[:, :, -1, :].mean(dim=(0, 1))  # [Tk]
        else:
            tk = int(a.shape[-1])
            a_col = a.reshape(-1, tk)
            a_l2 = a_col.norm(dim=0)
            a_last = a_col.mean(dim=0)

        v = v_out.to(device=layer.device, dtype=torch.float32)
        if v.dim() == 4:
            v_norm = v.norm(dim=-1).mean(dim=0).mean(dim=0)  # [Tk]
        else:
            v_norm = v.norm(dim=-1).mean(dim=0)  # [Tk]

        # Map selected-slot weights back to full slots (zeros elsewhere).
        if tk != n:
            if not (meta.selected_count and tk == meta.selected_count):
                return
            idx = meta.selected_indices.to(layer.device)

            def _scatter(x: torch.Tensor) -> torch.Tensor:
                full = torch.zeros(n, dtype=torch.float32, device=layer.device)
                full[idx] = x.to(layer.device)
                return full

            a_l2 = _scatter(a_l2)
            a_last = _scatter(a_last)
            v_norm = _scatter(v_norm)

        p = a_l2 * v_norm
        out_sig = torch.log1p(p / (p.mean() + _EPS))
        if is_4d and v.dim() == 4:
            vh = v.shape[1]
            if h != vh and h % vh == 0:
                v_exp = _repeat_kv(v, h // vh)  # [B, H, Tk, D]
            else:
                v_exp = v
            o = torch.einsum("bht,bhtd->bhd", a[:, :, -1, :], v_exp)  # [B, H, D]
            diff = (v_exp - o.unsqueeze(-2)).norm(dim=-1).mean(dim=(0, 1))  # [Tk]
            if tk != n:
                diff = _scatter(diff)
            clamped = a_last.clamp(max=0.999)
            ratio = clamped / (1.0 - clamped + _EPS)
            discrepancy = ratio * diff
            out_sig = out_sig + torch.log1p(discrepancy / (discrepancy.mean() + _EPS))

        alpha = self.ema_alpha
        current = meta.output_score[:n]
        meta._output_score_buf[:n] = (1.0 - alpha) * current + alpha * out_sig
        meta._output_seen = True

    # ------------------------------------------------------------------
    # M1: compaction
    # ------------------------------------------------------------------

    def _hard_evict_layer(self, layer: FoveatedLayerStorage, cap: int) -> int:
        """Hard-eviction ablation (``merge_size=0``)."""
        n = layer.num_tokens
        target = cap - self.evict_block if self.evict_block else cap
        target = max(target, min(self.config.attention_sinks + 1, cap), 1)
        if n <= target:
            return 0
        scores = self._layer_scores(layer)
        # Protect sinks and hot tail; choose the lowest scores to drop. The hot
        # tail is clamped so the protected set always fits the budget.
        protect = torch.zeros(n, dtype=torch.bool, device=layer.device)
        s_eff = min(self.config.attention_sinks, n)
        if s_eff:
            protect[:s_eff] = True
        hot_len = min(self.hot_tail, max(cap - s_eff, 0), max(n - s_eff, 0))
        hot_start = n - hot_len
        if hot_start < n:
            protect[hot_start:] = True
        keep_n = max(target, s_eff + hot_len)
        keep_n = min(keep_n, n)
        protected_idx = torch.cat(
            [
                torch.arange(s_eff, dtype=torch.long, device=layer.device),
                torch.arange(hot_start, n, dtype=torch.long, device=layer.device),
            ]
        )
        remaining = max(keep_n - int(protected_idx.numel()), 0)
        if remaining > 0:
            masked = scores.masked_fill(protect, float("inf"))
            chosen = _lowest_indices(masked, remaining)
            keep_idx = torch.sort(torch.cat([protected_idx, chosen])).values
        else:
            keep_idx = torch.sort(protected_idx).values
        removed = layer.keep(keep_idx)
        layer.num_digests = 0
        self._compressions += 1
        return removed

    def _digest_compact_layer(self, layer: FoveatedLayerStorage, cap: int) -> int:
        """Merge the lowest-mass middle runs into weighted RoPE digests."""
        n = layer.num_tokens
        meta = layer.metadata
        device = layer.device
        m = self.merge_size
        B = self.evict_block
        if n <= cap:
            return 0
        needed = n - cap + B
        k_needed = max(int(math.ceil(needed / (m - 1))), 1)

        s_eff = min(self.config.attention_sinks, n)
        hot_len = min(self.hot_tail, max(cap - s_eff, 0), max(n - s_eff, 0))
        mid_start = s_eff
        mid_end = n - hot_len
        mid_len = max(mid_end - mid_start, 0)
        num_runs = mid_len // m

        if num_runs <= 0:
            # No room to merge (tiny budget): fall back to hard trimming.
            return self._hard_evict_layer(layer, cap)

        k = min(k_needed, num_runs)
        scores = self._layer_scores(layer)  # [n] fp32
        scores_full = scores

        run_scores = scores_full[mid_start : mid_start + num_runs * m].view(num_runs, m)
        run_mass = run_scores.sum(dim=1)
        chosen_runs = torch.sort(_lowest_indices(run_mass, k)).values  # ascending run index
        k = int(chosen_runs.numel())

        keys, values = layer.keys, layer.values
        assert keys is not None and values is not None
        kf = keys.to(torch.float32)
        vf = values.to(torch.float32)
        pos_l = meta.positions
        pos_f = pos_l.to(torch.float32)
        cum_attn = meta.cum_attention.to(torch.float32)
        last_access = meta.last_access
        hit_count = meta.hit_count
        output_score = meta.output_score.to(torch.float32)
        counts_all = meta.counts.to(torch.float32)
        is_digest_old = meta.is_digest

        # Gather the chosen runs: [B, H, k, m, D] and [k, m] positions/scores.
        run_offsets = torch.arange(m, device=device, dtype=torch.long)
        run_slots = (
            mid_start + chosen_runs[:, None] * m + run_offsets[None, :]
        ).reshape(-1)  # [k*m] ascending? chosen_runs sorted, offsets ascending -> ascending
        batch, heads = kf.shape[0], kf.shape[1]
        k_runs = kf.index_select(2, run_slots).view(batch, heads, k, m, -1)
        v_runs = vf.index_select(2, run_slots).view(batch, heads, k, m, -1)
        p_runs = pos_f.index_select(0, run_slots).view(k, m)
        s_runs = scores_full.index_select(0, run_slots).view(k, m)
        a_runs = cum_attn.index_select(0, run_slots).view(k, m)
        la_runs = last_access.index_select(0, run_slots).view(k, m)
        hc_runs = hit_count.index_select(0, run_slots).view(k, m)
        os_runs = output_score.index_select(0, run_slots).view(k, m)
        c_runs = counts_all.index_select(0, run_slots).view(k, m)

        alpha = (1.0 + self.importance_lambda * s_runs.clamp_min(0.0)).to(torch.float32)
        weights = alpha / alpha.sum(dim=1, keepdim=True)  # [k, m]
        # Un-rotate keys in fp32 using per-token positions, then average.
        cos_r, sin_r = _rope_cos_sin(
            p_runs.reshape(-1), layer.head_dim, self.rope_theta, device
        )
        cos_r = cos_r.view(1, 1, k, m, layer.head_dim)
        sin_r = sin_r.view(1, 1, k, m, layer.head_dim)
        k_un = k_runs * cos_r - _rotate_half(k_runs) * sin_r
        w5 = weights[None, None, :, :, None]
        k_bar = (k_un * w5).sum(dim=3)  # [B,H,k,D] fp32
        v_bar = (v_runs * w5).sum(dim=3)
        p_bar = (weights * p_runs).sum(dim=1)  # [k] fp32
        # Re-rotate at the weighted mean position.
        cos_b, sin_b = _rope_cos_sin(p_bar, layer.head_dim, self.rope_theta, device)
        cos_b = cos_b[None, None, :, :]
        sin_b = sin_b[None, None, :, :]
        k_digest = k_bar * cos_b + _rotate_half(k_bar) * sin_b
        v_digest = v_bar
        p_store = p_bar
        c_digest = c_runs.sum(dim=1)
        if self.digest_key_mode == "rep" or self.digest_value_mode == "rep":
            rep = weights.argmax(dim=1)  # [k]
            idx_rep = rep.view(1, 1, k, 1, 1).expand(batch, heads, k, 1, layer.head_dim)
            if self.digest_key_mode == "rep":
                k_digest = torch.gather(k_runs, 3, idx_rep).squeeze(3)
                p_store = torch.gather(p_runs, 1, rep.unsqueeze(1)).squeeze(1)
            if self.digest_value_mode == "rep":
                v_digest = torch.gather(v_runs, 3, idx_rep).squeeze(3)
        if self.digest_value_mode == "scaled":
            v_digest = v_digest * c_digest.view(1, 1, k, 1).clamp(max=64.0)
        s_digest = (weights * s_runs).sum(dim=1)
        a_digest = a_runs.sum(dim=1)
        la_digest = la_runs.amax(dim=1)
        hc_digest = hc_runs.sum(dim=1)
        os_digest = (weights * os_runs).sum(dim=1)
        digest_flags = torch.ones(k, dtype=torch.bool, device=device)

        # Slots that survive unmerged: everything outside the chosen runs.
        chosen_mask = torch.zeros(num_runs, dtype=torch.bool, device=device)
        chosen_mask[chosen_runs] = True
        kept_mid_slots = torch.zeros(0, dtype=torch.long, device=device)
        kept_mask_runs = torch.nonzero(~chosen_mask, as_tuple=False).flatten()
        if kept_mask_runs.numel():
            kept_mid_slots = (
                mid_start + kept_mask_runs[:, None] * m + run_offsets[None, :]
            ).reshape(-1)
        kept_mid_len = int(kept_mid_slots.numel())

        # Assemble the middle (kept raw slots + digests) ordered by position.
        if kept_mid_len:
            km_keys = kf.index_select(2, kept_mid_slots)
            km_vals = vf.index_select(2, kept_mid_slots)
            km_pos = pos_f.index_select(0, kept_mid_slots)
            km_scores = scores_full.index_select(0, kept_mid_slots)
            km_digest = is_digest_old.index_select(0, kept_mid_slots)
            km_attn = cum_attn.index_select(0, kept_mid_slots)
            km_la = last_access.index_select(0, kept_mid_slots)
            km_hc = hit_count.index_select(0, kept_mid_slots)
            km_os = output_score.index_select(0, kept_mid_slots)
            km_c = counts_all.index_select(0, kept_mid_slots)
            mid_keys = torch.cat([km_keys, k_digest], dim=2)
            mid_vals = torch.cat([km_vals, v_digest], dim=2)
            mid_pos = torch.cat([km_pos, p_store])
            mid_scores = torch.cat([km_scores, s_digest])
            mid_digest = torch.cat([km_digest, digest_flags])
            mid_attn = torch.cat([km_attn, a_digest])
            mid_la = torch.cat([km_la, la_digest])
            mid_hc = torch.cat([km_hc, hc_digest])
            mid_os = torch.cat([km_os, os_digest])
            mid_c = torch.cat([km_c, c_digest])
        else:
            mid_keys, mid_vals = k_digest, v_digest
            mid_pos, mid_scores, mid_digest = p_store, s_digest, digest_flags
            mid_attn, mid_la, mid_hc, mid_os = a_digest, la_digest, hc_digest, os_digest
            mid_c = c_digest

        order = torch.argsort(mid_pos, stable=True)
        mid_keys = mid_keys.index_select(2, order)
        mid_vals = mid_vals.index_select(2, order)
        mid_pos = mid_pos.index_select(0, order)
        mid_scores = mid_scores.index_select(0, order)
        mid_digest = mid_digest.index_select(0, order)
        mid_attn = mid_attn.index_select(0, order)
        mid_la = mid_la.index_select(0, order)
        mid_hc = mid_hc.index_select(0, order)
        mid_os = mid_os.index_select(0, order)
        mid_c = mid_c.index_select(0, order)

        # Unmerged trailing middle remainder (when mid_len % m != 0).
        tail_start = mid_start + num_runs * m
        remainder_len = max(mid_end - tail_start, 0)
        pieces_keys = [kf[:, :, :mid_start]]
        pieces_vals = [vf[:, :, :mid_start]]
        pos_parts = [pos_f[:mid_start]]
        scores_parts = [scores_full[:mid_start]]
        digest_parts = [is_digest_old[:mid_start]]
        attn_parts = [cum_attn[:mid_start]]
        la_parts = [last_access[:mid_start]]
        hc_parts = [hit_count[:mid_start]]
        os_parts = [output_score[:mid_start]]
        c_parts = [counts_all[:mid_start]]

        pieces_keys.append(mid_keys)
        pieces_vals.append(mid_vals)
        pos_parts.append(mid_pos)
        scores_parts.append(mid_scores)
        digest_parts.append(mid_digest)
        attn_parts.append(mid_attn)
        la_parts.append(mid_la)
        hc_parts.append(mid_hc)
        os_parts.append(mid_os)
        c_parts.append(mid_c)

        if remainder_len > 0:
            pieces_keys.append(kf[:, :, tail_start:mid_end])
            pieces_vals.append(vf[:, :, tail_start:mid_end])
            pos_parts.append(pos_f[tail_start:mid_end])
            scores_parts.append(scores_full[tail_start:mid_end])
            digest_parts.append(is_digest_old[tail_start:mid_end])
            attn_parts.append(cum_attn[tail_start:mid_end])
            la_parts.append(last_access[tail_start:mid_end])
            hc_parts.append(hit_count[tail_start:mid_end])
            os_parts.append(output_score[tail_start:mid_end])
            c_parts.append(counts_all[tail_start:mid_end])
        if mid_end < n:
            pieces_keys.append(kf[:, :, mid_end:])
            pieces_vals.append(vf[:, :, mid_end:])
            pos_parts.append(pos_f[mid_end:])
            scores_parts.append(scores_full[mid_end:])
            digest_parts.append(is_digest_old[mid_end:])
            attn_parts.append(cum_attn[mid_end:])
            la_parts.append(last_access[mid_end:])
            hc_parts.append(hit_count[mid_end:])
            os_parts.append(output_score[mid_end:])
            c_parts.append(counts_all[mid_end:])

        new_keys = torch.cat(pieces_keys, dim=2)
        new_vals = torch.cat(pieces_vals, dim=2)
        new_pos = torch.cat(pos_parts)
        new_scores = torch.cat(scores_parts)
        new_digest = torch.cat(digest_parts)
        new_attn = torch.cat(attn_parts)
        new_la = torch.cat(la_parts)
        new_hc = torch.cat(hc_parts)
        new_os = torch.cat(os_parts)
        new_c = torch.cat(c_parts)

        n_new = int(new_keys.shape[2])
        if n_new > cap:
            # Degenerate case (hot tail + sinks + remainder exceed cap after
            # merging every run): hard-trim the lowest-score non-protected slots.
            over = n_new - cap
            protect = torch.zeros(n_new, dtype=torch.bool, device=device)
            prot_s = min(self.config.attention_sinks, n_new)
            if prot_s:
                protect[:prot_s] = True
            hot_len = min(self.hot_tail, max(cap - prot_s, 0), max(n_new - prot_s, 0))
            hot_s = n_new - hot_len
            if hot_s < n_new:
                protect[hot_s:] = True
            protected_idx = torch.cat(
                [
                    torch.arange(prot_s, dtype=torch.long, device=device),
                    torch.arange(hot_s, n_new, dtype=torch.long, device=device),
                ]
            )
            remaining = max(cap - int(protected_idx.numel()), 0)
            if remaining > 0:
                masked = new_scores.masked_fill(protect, float("inf"))
                chosen = _lowest_indices(masked, remaining)
                keep_idx = torch.sort(torch.cat([protected_idx, chosen])).values
            else:
                keep_idx = torch.sort(protected_idx).values
            new_keys = new_keys.index_select(2, keep_idx)
            new_vals = new_vals.index_select(2, keep_idx)
            new_pos = new_pos.index_select(0, keep_idx)
            new_scores = new_scores.index_select(0, keep_idx)
            new_digest = new_digest.index_select(0, keep_idx)
            new_attn = new_attn.index_select(0, keep_idx)
            new_la = new_la.index_select(0, keep_idx)
            new_hc = new_hc.index_select(0, keep_idx)
            new_os = new_os.index_select(0, keep_idx)
            new_c = new_c.index_select(0, keep_idx)
            n_new = cap

        assert n_new <= cap, f"compaction left {n_new} tokens > capacity {cap}"
        removed = n - n_new
        layer.write_compacted(
            keys=new_keys.to(layer.dtype),
            values=new_vals.to(layer.dtype),
            positions=new_pos.round().to(torch.long),
            scores=new_scores,
            is_digest=new_digest,
            cum_attention=new_attn,
            last_access=new_la,
            hit_count=new_hc,
            output_score=new_os,
            counts=new_c,
        )
        layer.num_digests = new_digest.sum()
        layer.metadata.rebuild_page_attention(new_attn, self.block_size)
        self._compressions += 1
        self._merged_tokens += removed
        return removed

    def _effective_cap(self, layer_idx: int, cap: int | None) -> int | None:
        """Layer budget, or the common minimum budget when HF shares one mask."""
        if cap is None or not getattr(self, "_hf_shared_mask", False):
            return cap
        caps = [
            self.config.capacity_for_layer(i)
            for i in range(self.num_layers)
            if self.config.capacity_for_layer(i) is not None
        ]
        return min(caps) if caps else cap

    def enforce_capacity(self, layer_idx: int | None = None) -> int:
        """Bring each layer within budget via digest compaction (or hard ablation)."""
        if self.config.capacity is None:
            return 0
        removed = 0
        for idx in self._target_layers(layer_idx):
            cap = self._effective_cap(idx, self.config.capacity_for_layer(idx))
            layer = self._store.layer(idx)
            if cap is None or layer.num_tokens <= cap:
                continue
            if self.merge_size <= 0:
                removed += self._hard_evict_layer(layer, cap)
            else:
                removed += self._digest_compact_layer(layer, cap)
        if removed:
            self._evictions += 1
            self._evicted_tokens += removed
        return removed

    # ------------------------------------------------------------------
    # M2: Quest page sieve
    # ------------------------------------------------------------------

    def _select_sieve(
        self, layer: FoveatedLayerStorage, query: torch.Tensor
    ) -> torch.Tensor:
        """Return ascending slot indices selected by the query-aware page sieve."""
        n = layer.num_tokens
        device = layer.device
        if n == 0:
            return torch.zeros(0, dtype=torch.long, device=device)
        bs = self.block_size
        n_pages = layer.n_pages
        if n_pages <= 0:
            return torch.arange(n, dtype=torch.long, device=device)
        meta = layer.metadata

        q = query.to(torch.float32)
        bq, hq, _, head_dim = q.shape
        hkv = layer.num_kv_heads
        groups = max(hq // hkv, 1)
        q_kv = q.reshape(bq, hkv, groups, 1, head_dim).amax(dim=2).squeeze(2)  # [B,Hkv,D]
        kmax = layer.page_max[:, :, :n_pages, :]
        kmin = layer.page_min[:, :, :n_pages, :]
        q_col = q_kv.unsqueeze(-1)  # [B,Hkv,D,1]
        s_max = torch.matmul(kmax, q_col).squeeze(-1)  # [B,Hkv,n_pages]
        s_min = torch.matmul(kmin, q_col).squeeze(-1)
        page_scores = torch.maximum(s_max, s_min).amax(dim=1)
        page_scores = page_scores * (1.0 / math.sqrt(head_dim))
        page_scores_mean = page_scores[0] if bq == 1 else page_scores.mean(dim=0)

        # Accumulate softmax(s_b) as a query-derived importance signal.
        with torch.no_grad():
            meta.note_page_attention(torch.softmax(page_scores_mean, dim=-1))

        slot_budget = min(n, self.sieve_slot_budget())
        if n <= slot_budget:
            selected = torch.arange(n, dtype=torch.long, device=device)
            meta.set_selected(selected)
            return selected

        slot_page = torch.arange(n, device=device) // bs
        page_prio = page_scores_mean
        top_k = min(self.sieve_blocks, n_pages)
        top_pages = torch.topk(page_scores_mean, top_k).indices
        page_prio = page_prio.index_put(
            (top_pages,), torch.full((top_k,), 1e3, dtype=torch.float32, device=device)
        )
        prio = page_prio[slot_page] + 1e2 * meta.is_digest[:n].to(torch.float32)
        s_eff = min(self.config.attention_sinks, n)
        if s_eff:
            prio[:s_eff] += 1e4
        hot_start = max(n - self.hot_tail, s_eff)
        if hot_start < n:
            prio[hot_start:] += 1e4
        # topk is sync-free; ties are practically absent because page scores
        # are continuous floats.
        selected = torch.sort(torch.topk(prio, slot_budget).indices).values
        meta.set_selected(selected)
        self._sieve_calls += 1
        self._sieve_slots_selected += int(selected.numel())
        return selected

    def selected_positions(self, layer_idx: int) -> torch.Tensor:
        """Positions of the slots attention will see for ``layer_idx``."""
        layer = self._store.layer(layer_idx)
        meta = layer.metadata
        sel_count = getattr(meta, "selected_count", 0)
        if sel_count and sel_count <= layer.num_tokens:
            return meta.positions.index_select(0, meta.selected_indices)
        return meta.positions

    # ------------------------------------------------------------------
    # M3: cache-owned attention and RoPE tables
    # ------------------------------------------------------------------

    def rope_tables(
        self, positions: torch.Tensor, dtype: torch.dtype = torch.float32
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Cached fp32 RoPE cos/sin tables for this cache's head dim and theta."""
        return rope_tables(
            positions,
            dtype,
            self.rope_theta,
            head_dim=self.config.head_dim,
        )

    def apply_rope(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Apply RoPE using cached fp32 tables (matches ``synthetic.apply_rope``)."""
        cos, sin = self.rope_tables(positions, x.dtype)
        cos = cos[None, None, :, :]
        sin = sin[None, None, :, :]
        return x * cos + _rotate_half(x) * sin

    def _dense_attention(
        self,
        query: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        attn_mask: torch.Tensor | None,
        scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reference-order dense attention (bit-identical when uncompacted)."""
        groups = max(query.shape[1] // keys.shape[1], 1)
        all_k = _repeat_kv(keys, groups)
        all_v = _repeat_kv(values, groups)
        scores = torch.matmul(query, all_k.transpose(-1, -2)) * scale
        if attn_mask is not None:
            mask = attn_mask.to(device=scores.device, dtype=torch.bool)
            scores = scores.masked_fill(~mask[None, None, :, :], float("-inf"))
        weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
        output = torch.matmul(weights, all_v)
        return output, weights

    def _dense_attention_gqa(
        self,
        query: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        attn_mask: torch.Tensor | None,
        scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """GQA-native dense attention: no K/V head expansion copies."""
        b, hq, tq, d = query.shape
        hkv = keys.shape[1]
        groups = max(hq // hkv, 1)
        if groups == 1:
            scores = torch.matmul(query, keys.transpose(-1, -2)) * scale
            if attn_mask is not None:
                mask = attn_mask.to(device=scores.device)
                if mask.dtype == torch.bool:
                    scores = scores.masked_fill(~mask[None, None, :, :], float("-inf"))
                else:
                    scores = scores + mask
            weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
            return torch.matmul(weights, values), weights
        q_g = query.view(b, hkv, groups, tq, d)
        k_t = keys.unsqueeze(2).transpose(-1, -2)  # [B,Hkv,1,D,Tk]
        scores_g = torch.matmul(q_g, k_t) * scale  # [B,Hkv,g,Tq,Tk]
        if attn_mask is not None:
            mask = attn_mask.to(device=scores_g.device)
            if mask.dtype == torch.bool:
                scores_g = scores_g.masked_fill(~mask[None, None, None, :, :], float("-inf"))
            else:
                scores_g = scores_g + mask[None, None, None, :, :]
        weights_g = F.softmax(scores_g, dim=-1, dtype=torch.float32).to(query.dtype)
        out_g = torch.matmul(weights_g, values.unsqueeze(2))  # [B,Hkv,g,Tq,D]
        output = out_g.reshape(b, hq, tq, d)
        weights = weights_g.reshape(b, hq, tq, keys.shape[2])
        return output, weights

    def _sdpa(
        self,
        query: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        attn_mask: torch.Tensor | None,
        scale: float,
    ) -> torch.Tensor:
        """Fused scaled-dot-product attention with GQA support and mask slicing."""
        groups = max(query.shape[1] // keys.shape[1], 1)
        mask = attn_mask
        if mask is not None:
            mask = mask.to(device=query.device)
            if mask.dtype != torch.bool:
                mask = mask.to(dtype=query.dtype)
            if mask.shape[-1] != keys.shape[2] and mask.shape[-1] > keys.shape[2]:
                mask = mask[..., : keys.shape[2]]
        try:
            return F.scaled_dot_product_attention(
                query,
                keys,
                values,
                attn_mask=mask,
                scale=scale,
                enable_gqa=groups > 1,
            )
        except TypeError:  # older torch without enable_gqa
            if groups > 1:
                keys = _repeat_kv(keys, groups)
                values = _repeat_kv(values, groups)
            return F.scaled_dot_product_attention(
                query, keys, values, attn_mask=mask, scale=scale
            )

    def _quant_attention(
        self,
        layer_idx: int,
        query: torch.Tensor,
        *,
        attn_mask: torch.Tensor | None,
        scale: float,
        return_weights: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Lossless-occupancy int8 cache: dense exact for Tq>1, sparse for decode."""
        layer = self._store.layer(layer_idx)
        if layer.num_tokens == 0:
            raise CacheStateError(
                f"layer {layer_idx} has no cached tokens; append K/V before calling attention()."
            )
        tq = int(query.shape[-2])
        if tq > 1:
            # Quality / prefill path: materialise every token in fp16 and run
            # dense attention so PPL and needle retrieval stay exact.
            keys, values = layer.materialize_dtype()
            if return_weights:
                out, weights = self._dense_attention_gqa(
                    query, keys, values, attn_mask, scale
                )
                return out, weights
            return self._sdpa(query, keys, values, attn_mask, scale), None

        use_sieve = bool(
            self.sieve_enabled
            and layer_idx >= 2
            and layer.num_tokens >= self.sieve_min_tokens
            and layer.n_pages > 0
        )
        if use_sieve and self.sieve_mode == "exact_topk":
            k_all, v_all = layer.exact_topk(
                query,
                scale,
                budget=self.sieve_top_tokens,
                sinks=self.config.attention_sinks,
            )
            out = self._sdpa(query, k_all.contiguous(), v_all.contiguous(), None, scale)
            self._sieve_calls += 1
            self._sieve_slots_selected += int(k_all.shape[2])
            return out, None

        if use_sieve:
            page_scores = layer.page_scores(query, scale)  # [B, n_pages]
            page_mean = page_scores[0] if page_scores.shape[0] == 1 else page_scores.mean(dim=0)
            n_pages = layer.n_pages
            top_k = min(self.sieve_blocks, n_pages)
            top_idx = torch.topk(page_mean, top_k).indices
            bonus = torch.zeros_like(page_mean)
            bonus.index_fill_(0, top_idx, 1e6)
            bonus[0] += 1e7  # sink block
            if n_pages > 1:
                bonus[n_pages - 1] += 1e7  # most recent cold block
            k_blocks = min(n_pages, self.sieve_blocks + 2)
            block_idx = torch.sort(torch.topk(page_mean + bonus, k_blocks).indices).values
            k_sel, v_sel = layer.dequantize_blocks(block_idx)
            k_parts = [k_sel]
            v_parts = [v_sel]
            if layer._pending_len:
                k_parts.append(layer._pending_keys[:, :, : layer._pending_len, :].to(layer.dtype))
                v_parts.append(layer._pending_values[:, :, : layer._pending_len, :].to(layer.dtype))
            if layer._hot_len:
                hk, hv = layer._hot_linear()
                k_parts.append(hk.to(layer.dtype))
                v_parts.append(hv.to(layer.dtype))
            k_all = k_parts[0] if len(k_parts) == 1 else torch.cat(k_parts, dim=2)
            v_all = v_parts[0] if len(v_parts) == 1 else torch.cat(v_parts, dim=2)
            out = self._sdpa(query, k_all.contiguous(), v_all.contiguous(), None, scale)
            self._sieve_calls += 1
            self._sieve_slots_selected += int(k_all.shape[2])
            return out, None

        keys, values = layer.materialize_dtype()
        if return_weights:
            out, weights = self._dense_attention_gqa(query, keys, values, attn_mask, scale)
            return out, weights
        return self._sdpa(query, keys, values, attn_mask, scale), None

    def attention(
        self,
        layer_idx: int,
        query: torch.Tensor,
        *,
        attn_mask: torch.Tensor | None = None,
        scale: float | None = None,
        return_weights: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Attend ``query`` over this layer's compacted (and sieved) K/V.

        Returns ``(output, weights)``; ``weights`` is ``None`` unless
        ``return_weights`` is True. When no compaction or sieve has run, the
        exact dense path is used so the cache reproduces the reference
        attention bit-for-bit.
        """
        layer = self._store.layer(layer_idx)
        if not layer.is_initialized:
            raise CacheStateError(
                f"layer {layer_idx} has no cached tokens; append K/V before calling attention()."
            )
        if scale is None:
            scale = 1.0 / math.sqrt(int(query.shape[-1]))
        if self.compression == "int8":
            return self._quant_attention(
                layer_idx,
                query,
                attn_mask=attn_mask,
                scale=scale,
                return_weights=return_weights,
            )
        n = layer.num_tokens
        tq = int(query.shape[-2])
        use_sieve = bool(
            self.sieve_enabled
            and tq == 1
            and layer_idx >= 2
            and (layer.compaction_count > 0 or self.fused_dense)
            and n >= self.sieve_min_tokens
        )
        if use_sieve and self.sieve_mode == "exact_topk":
            k_sel, v_sel = layer.exact_topk(
                query,
                scale,
                budget=self.sieve_top_tokens,
                sinks=self.config.attention_sinks,
            )
            self._sieve_calls += 1
            self._sieve_slots_selected += int(k_sel.shape[2])
            return self._sdpa(query, k_sel.contiguous(), v_sel.contiguous(), None, scale), None

        keys, values = self.get(layer_idx)

        if use_sieve:
            selected = self._select_sieve(layer, query)
            k_sel = keys.index_select(2, selected)
            v_sel = values.index_select(2, selected)
            if attn_mask is not None and attn_mask.shape[-1] == n and selected.numel() != n:
                attn_mask = attn_mask.index_select(-1, selected)
        else:
            layer.metadata.clear_selected()
            k_sel, v_sel = keys, values

        compacted = layer.compaction_count > 0 or use_sieve
        if self.fused_attention and (compacted or self.fused_dense) and not return_weights:
            return (
                self._sdpa(query, k_sel.contiguous(), v_sel.contiguous(), attn_mask, scale),
                None,
            )

        if compacted and return_weights:
            output, weights = self._dense_attention_gqa(
                query, k_sel, v_sel, attn_mask, scale
            )
            return output, weights

        output, weights = self._dense_attention(query, k_sel, v_sel, attn_mask, scale)
        return output, (weights if return_weights else None)

    # ------------------------------------------------------------------
    # Misc compatibility
    # ------------------------------------------------------------------

    def expected_tokens_after_append(self, layer_idx: int, num_new: int) -> int:
        """Predicted resident length after ``append(num_new)`` with auto-enforce."""
        layer = self._store.layer(layer_idx)
        cap = self._effective_cap(layer_idx, self.config.capacity_for_layer(layer_idx))
        n_after = layer.num_tokens + int(num_new)
        if cap is None or n_after <= cap:
            return n_after
        if self.merge_size <= 0:
            target = cap - self.evict_block if self.evict_block else cap
            return max(target, min(self.config.attention_sinks + 1, cap), 1)
        s_eff = min(self.config.attention_sinks, n_after)
        hot = min(self.hot_tail, max(n_after - s_eff, 0))
        num_runs = max(n_after - s_eff - hot, 0) // self.merge_size
        k_needed = max(
            int(math.ceil((n_after - cap + self.evict_block) / (self.merge_size - 1))), 1
        )
        k = min(k_needed, num_runs)
        if k == 0:
            return min(n_after, cap)
        return min(n_after - k * (self.merge_size - 1), cap)

    def clear(self) -> None:
        super().clear()
        self._compressions = 0
        self._merged_tokens = 0
        self._sieve_calls = 0
        self._sieve_slots_selected = 0

    def state_dict(self) -> dict[str, object]:
        data = super().state_dict()
        data["foveated"] = self.foveated_stats()
        return data

    def __repr__(self) -> str:
        return (
            f"FoveatedKVCache(layers={self.num_layers}, tokens={self.num_tokens()}, "
            f"capacity={self.config.capacity}, merge_size={self.merge_size}, "
            f"sieve_blocks={self.sieve_blocks}, device={self._store.device})"
        )


__all__ = [
    "FoveatedKVCache",
    "FoveatedKVStore",
    "FoveatedLayerMetadata",
    "FoveatedLayerStorage",
    "apply_rope_fp32",
    "inverse_rope_fp32",
    "pyramid_budgets",
    "rope_tables",
]
