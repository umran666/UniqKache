"""High-performance KV cache with preallocated signals and amortised eviction.

Why this module exists
----------------------
:class:`~uniqkache.cache.kv_cache.KVCache` is a correct, auditable reference
implementation, but its per-step cost grows with the number of cached tokens
even when the token budget is fixed. Profiling ``synthetic:small`` at context
512 on CUDA shows bounded policy decode at 48-64 ms/token versus 35 ms/token
for ``full_cache``: the difference is cache bookkeeping, not model compute.

Four concrete sources of overhead are removed here:

1. **Preallocated, in-place metadata.** ``LayerMetadata.append`` concatenates
   four tensors per layer per token; ``keep`` reallocates four more. Here the
   signals live in capacity-sized buffers and are updated by slice assignment,
   so steady-state decode performs no metadata allocations.
2. **Amortised batched eviction.** The reference path calls ``score``,
   ``select`` and ``keep`` on *every* decode step to evict a single token,
   paying O(T) work per token. With ``evict_block=B``, occupancy is allowed to
   reach ``capacity`` and is then trimmed to ``capacity - B`` in one operation,
   cutting eviction frequency by Bx while never exceeding the stated budget.
   ``evict_block=0`` reproduces per-step eviction exactly.
3. **O(T) top-k selection.** ``BaseCachePolicy.select`` performs a full stable
   ``argsort`` plus a second ``sort``. ``FastTopKPolicy.select`` uses
   ``torch.topk`` with an exact deterministic tie-break at the cutoff.
4. **In-place attention accumulation.** ``note_attention`` updates cumulative
   attention, hit counts and recency in place instead of allocating a
   ``torch.where`` tensor of the full cache length every step.

The public surface is deliberately compatible with :class:`KVCache` so the
existing model backends, generation engine, quality evaluators and benchmark
runner can drive it without modification. The occupancy/representation
distinction, absolute positions, sink protection and missing-is-not-zero
invariants from ``docs/architecture.md`` are preserved.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Iterator

import torch

from uniqkache.cache.metadata import reduce_attention
from uniqkache.cache.types import CacheConfig, CacheStats, PolicyState
from uniqkache.utils.errors import CacheStateError, PolicyError

if TYPE_CHECKING:  # pragma: no cover - import cycle avoidance
    from uniqkache.policies.base import BaseCachePolicy

_GROWTH_MIN = 64


def _next_capacity(needed: int, current: int, cap: int | None) -> int:
    """Geometric growth for unbounded caches; fixed preallocation when bounded."""
    if cap is not None:
        return max(cap, needed)
    return max(needed, current * 2, _GROWTH_MIN)


class FastLayerMetadata:
    """Preallocated per-token signals for one layer, updated in place.

    The public properties return views of length ``num_tokens``, so a
    :class:`PolicyState` and the model's causal mask never see uninitialised
    tail slots.
    """

    def __init__(self, num_sinks: int = 0, *, device: torch.device, alloc_cap: int) -> None:
        if num_sinks < 0:
            raise CacheStateError(f"num_sinks must be >= 0, got {num_sinks}")
        self._num_sinks = num_sinks
        self._device = device
        self._alloc = max(alloc_cap, 1)
        self._num_tokens = 0
        self._next_position = 0
        # Explicit positions remove the need for a GPU->CPU sync on every
        # append; the cumulative max is computed lazily only if a caller later
        # omits positions.
        self._next_position_valid = True
        self._alloc_buffers()

    def _alloc_buffers(self) -> None:
        self._positions_buf = torch.empty(self._alloc, dtype=torch.long, device=self._device)
        self._last_access_buf = torch.empty(self._alloc, dtype=torch.long, device=self._device)
        self._cum_attention_buf = torch.empty(
            self._alloc, dtype=torch.float32, device=self._device
        )
        self._hit_count_buf = torch.empty(self._alloc, dtype=torch.long, device=self._device)

    @property
    def num_tokens(self) -> int:
        return self._num_tokens

    @property
    def positions(self) -> torch.Tensor:
        return self._positions_buf[: self._num_tokens]

    @property
    def last_access(self) -> torch.Tensor:
        return self._last_access_buf[: self._num_tokens]

    @property
    def cum_attention(self) -> torch.Tensor:
        return self._cum_attention_buf[: self._num_tokens]

    @property
    def hit_count(self) -> torch.Tensor:
        return self._hit_count_buf[: self._num_tokens]

    @property
    def num_sinks(self) -> int:
        return self._num_sinks

    @property
    def alloc(self) -> int:
        return self._alloc

    def is_sink(self) -> torch.Tensor:
        return self.positions < self._num_sinks

    def _grow(self, needed: int, cap: int | None) -> None:
        new_alloc = _next_capacity(needed, self._alloc, cap)
        if new_alloc <= self._alloc:
            return
        device = self._device
        positions = torch.empty(new_alloc, dtype=torch.long, device=device)
        last_access = torch.empty(new_alloc, dtype=torch.long, device=device)
        cum_attention = torch.empty(new_alloc, dtype=torch.float32, device=device)
        hit_count = torch.empty(new_alloc, dtype=torch.long, device=device)
        n = self._num_tokens
        if n:
            positions[:n] = self._positions_buf[:n]
            last_access[:n] = self._last_access_buf[:n]
            cum_attention[:n] = self._cum_attention_buf[:n]
            hit_count[:n] = self._hit_count_buf[:n]
        self._alloc = new_alloc
        self._positions_buf = positions
        self._last_access_buf = last_access
        self._cum_attention_buf = cum_attention
        self._hit_count_buf = hit_count

    def append(
        self,
        num_new: int,
        *,
        positions: torch.Tensor | None = None,
        step: int = 0,
        cap: int | None = None,
    ) -> None:
        if num_new < 0:
            raise CacheStateError(f"num_new must be >= 0, got {num_new}")
        if num_new == 0:
            return
        start = self._num_tokens
        needed = start + num_new
        if needed > self._alloc:
            self._grow(needed, cap)
        if positions is None:
            if not self._next_position_valid:
                self._next_position = (
                    int(self._positions_buf[: self._num_tokens].max().item()) + 1
                    if self._num_tokens
                    else 0
                )
                self._next_position_valid = True
            new_positions = torch.arange(
                self._next_position,
                self._next_position + num_new,
                dtype=torch.long,
                device=self._device,
            )
            self._next_position += num_new
        else:
            new_positions = positions.to(device=self._device, dtype=torch.long).reshape(-1)
            if new_positions.shape[0] != num_new:
                raise CacheStateError(
                    f"positions has {new_positions.shape[0]} entries but num_new={num_new}"
                )
            self._next_position_valid = False
        self._positions_buf[start:needed] = new_positions
        self._last_access_buf[start:needed] = int(step)
        self._cum_attention_buf[start:needed] = 0.0
        self._hit_count_buf[start:needed] = 0
        self._num_tokens = needed

    def note_attention(self, weights: torch.Tensor, step: int, threshold: float = 1e-6) -> None:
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
        self._last_access_buf[:n][accessed] = int(step)

    def note_access(self, indices: torch.Tensor, step: int) -> None:
        n = self._num_tokens
        if n == 0:
            return
        idx = indices.to(device=self._device, dtype=torch.long).reshape(-1)
        if idx.numel() and (int(idx.min()) < 0 or int(idx.max()) >= n):
            raise CacheStateError(f"note_access indices out of range [0, {n})")
        self._last_access_buf[:n][idx] = int(step)
        self._hit_count_buf[:n][idx] += 1

    def keep(self, indices: torch.Tensor) -> None:
        idx = indices.to(device=self._device, dtype=torch.long).reshape(-1)
        n = self._num_tokens
        if idx.numel() and (int(idx.min()) < 0 or int(idx.max()) >= n):
            raise CacheStateError(f"keep indices out of range [0, {n})")
        kept = int(idx.numel())
        if kept:
            self._positions_buf[:kept] = self._positions_buf[:n].index_select(0, idx)
            self._last_access_buf[:kept] = self._last_access_buf[:n].index_select(0, idx)
            self._cum_attention_buf[:kept] = self._cum_attention_buf[:n].index_select(0, idx)
            self._hit_count_buf[:kept] = self._hit_count_buf[:n].index_select(0, idx)
        self._num_tokens = kept

    def clear(self) -> None:
        self._num_tokens = 0
        self._next_position = 0
        self._next_position_valid = True

    def to(self, device: str | torch.device) -> FastLayerMetadata:
        device = torch.device(device)
        if device != self._device:
            self._device = device
            self._alloc_buffers()
        return self


class FastLayerStorage:
    """Contiguous preallocated K/V buffers with in-place metadata."""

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
    ) -> None:
        self.layer_idx = layer_idx
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.dtype = dtype
        self.device = device
        self.batch_size = batch_size
        self.num_sinks = num_sinks
        self.capacity = capacity
        alloc = max(capacity or 0, _GROWTH_MIN)
        self._alloc = alloc
        self._keys_buf = torch.empty(
            (batch_size, num_kv_heads, alloc, head_dim), dtype=dtype, device=device
        )
        self._values_buf = torch.empty_like(self._keys_buf)
        self.metadata = FastLayerMetadata(num_sinks=num_sinks, device=device, alloc_cap=alloc)

    @property
    def num_tokens(self) -> int:
        return self.metadata.num_tokens

    @property
    def is_initialized(self) -> bool:
        return self.num_tokens > 0

    @property
    def keys(self) -> torch.Tensor | None:
        if self.num_tokens == 0:
            return None
        return self._keys_buf[:, :, : self.num_tokens, :]

    @property
    def values(self) -> torch.Tensor | None:
        if self.num_tokens == 0:
            return None
        return self._values_buf[:, :, : self.num_tokens, :]

    def append(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
        *,
        positions: torch.Tensor | None = None,
        step: int = 0,
    ) -> None:
        if keys.shape != values.shape:
            raise CacheStateError(
                f"keys and values must share a shape, got {tuple(keys.shape)} vs "
                f"{tuple(values.shape)}"
            )
        if keys.dim() != 4:
            raise CacheStateError(
                "K/V tensors must be [batch, num_kv_heads, seq, head_dim], got "
                f"{tuple(keys.shape)} for layer {self.layer_idx}"
            )
        if keys.shape[1] != self.num_kv_heads or keys.shape[3] != self.head_dim:
            raise CacheStateError(
                f"layer {self.layer_idx} expects heads={self.num_kv_heads}, "
                f"head_dim={self.head_dim}, got {tuple(keys.shape)}"
            )
        num_new = int(keys.shape[2])
        start = self.num_tokens
        needed = start + num_new
        if needed > self._alloc:
            self._grow(needed)
        if keys.device != self.device or keys.dtype != self.dtype:
            keys = keys.to(device=self.device, dtype=self.dtype)
        if values.device != self.device or values.dtype != self.dtype:
            values = values.to(device=self.device, dtype=self.dtype)
        self._keys_buf[:, :, start:needed, :] = keys
        self._values_buf[:, :, start:needed, :] = values
        self.metadata.append(num_new, positions=positions, step=step, cap=self.capacity)

    def _grow(self, needed: int) -> None:
        new_alloc = _next_capacity(needed, self._alloc, self.capacity)
        new_keys = torch.empty(
            (self.batch_size, self.num_kv_heads, new_alloc, self.head_dim),
            dtype=self.dtype,
            device=self.device,
        )
        new_values = torch.empty_like(new_keys)
        n = self.num_tokens
        if n:
            new_keys[:, :, :n, :] = self._keys_buf[:, :, :n, :]
            new_values[:, :, :n, :] = self._values_buf[:, :, :n, :]
        self._alloc = new_alloc
        self._keys_buf = new_keys
        self._values_buf = new_values
        self.metadata._grow(new_alloc, self.capacity)

    def keep(self, indices: torch.Tensor) -> int:
        before = self.num_tokens
        if before == 0:
            return 0
        idx = indices.to(device=self.device, dtype=torch.long).reshape(-1)
        if idx.numel() and (int(idx.min()) < 0 or int(idx.max()) >= before):
            raise CacheStateError(
                f"keep indices out of range for layer {self.layer_idx} with {before} tokens"
            )
        kept = int(idx.numel())
        if kept:
            # index_select into a temporary, then copy back into the existing
            # buffer: no reallocation in steady state.
            new_keys = self._keys_buf[:, :, :before, :].index_select(2, idx)
            new_values = self._values_buf[:, :, :before, :].index_select(2, idx)
            self._keys_buf[:, :, :kept, :] = new_keys
            self._values_buf[:, :, :kept, :] = new_values
        self.metadata.keep(idx)
        return before - kept

    def clear(self) -> None:
        self.metadata.clear()

    def bytes(self) -> int:
        return int(self._keys_buf.untyped_storage().nbytes()) + int(
            self._values_buf.untyped_storage().nbytes()
        )

    def payload_bytes(self) -> int:
        return self.uncompressed_bytes_after(self.num_tokens)

    def uncompressed_bytes(self) -> int:
        return self.payload_bytes()

    def uncompressed_bytes_after(self, num_tokens: int) -> int:
        return int(
            num_tokens
            * 2
            * self.batch_size
            * self.num_kv_heads
            * self.head_dim
            * torch.empty(0, dtype=self.dtype).element_size()
        )

    def set_capacity(self, capacity: int | None) -> None:
        self.capacity = capacity
        if capacity is not None and self._alloc < capacity:
            self._grow(capacity)


class FastKVStore:
    """Store facade matching the read-only surface used by metrics and backends."""

    def __init__(self, config: CacheConfig) -> None:
        self.config = config
        self.device = torch.device(config.device)
        self._layers = [
            FastLayerStorage(
                layer_idx=idx,
                num_kv_heads=config.num_kv_heads,
                head_dim=config.head_dim,
                dtype=config.dtype,
                device=self.device,
                batch_size=config.batch_size,
                num_sinks=config.attention_sinks,
                capacity=config.capacity_for_layer(idx),
            )
            for idx in range(config.num_layers)
        ]

    def __len__(self) -> int:
        return len(self._layers)

    @property
    def layers(self) -> list[FastLayerStorage]:
        return self._layers

    def layer(self, layer_idx: int) -> FastLayerStorage:
        if not isinstance(layer_idx, int) or not 0 <= layer_idx < len(self._layers):
            raise CacheStateError(f"layer index {layer_idx} out of range")
        return self._layers[layer_idx]

    def tokens_per_layer(self) -> list[int]:
        return [layer.num_tokens for layer in self._layers]

    def max_tokens(self) -> int:
        return max((layer.num_tokens for layer in self._layers), default=0)

    def bytes_on_device(self) -> int:
        return sum(layer.bytes() for layer in self._layers)

    def bytes_offloaded(self) -> int:
        return 0

    def bytes_total(self) -> int:
        return self.bytes_on_device()

    def uncompressed_bytes(self) -> int:
        return sum(layer.uncompressed_bytes() for layer in self._layers)

    def clear(self) -> None:
        for layer in self._layers:
            layer.clear()


class FastKVCache:
    """A drop-in, high-performance replacement for :class:`KVCache`.

    Parameters
    ----------
    config:
        Shape, dtype, device and per-layer token budget.
    policy:
        Retention policy. Required when ``config.capacity`` is set.
    auto_enforce:
        Enforce the budget after each append (subject to ``evict_block``).
    evict_block:
        Number of tokens trimmed per amortised eviction. ``0`` means evict
        down to ``capacity`` on every step (reference behaviour). With
        ``B > 0``, once occupancy reaches ``capacity`` the cache evicts down
        to ``max(capacity - B, attention_sinks + 1)``, staying within the
        stated budget while paying the O(T) selection/gather cost only once
        every ``B`` decode steps.
    """

    def __init__(
        self,
        config: CacheConfig,
        policy: BaseCachePolicy | None = None,
        *,
        auto_enforce: bool = True,
        evict_block: int = 0,
    ) -> None:
        if config.capacity is not None and policy is None:
            raise PolicyError(
                f"a bounded cache (capacity={config.capacity}) requires a policy."
            )
        if evict_block < 0:
            raise CacheStateError(f"evict_block must be >= 0, got {evict_block}")
        self.config = config
        self.policy = policy
        self.auto_enforce = auto_enforce
        self.evict_block = evict_block
        self._defer_depth = 0
        self._store = FastKVStore(config)
        self._step = 0
        self._evictions = 0
        self._evicted_tokens = 0

    @property
    def store(self) -> FastKVStore:
        return self._store

    @property
    def step(self) -> int:
        return self._step

    @property
    def num_layers(self) -> int:
        return len(self._store)

    @property
    def capacity(self) -> int | list[int] | None:
        return self.config.capacity

    def num_tokens(self, layer_idx: int | None = None) -> int:
        if layer_idx is None:
            return self._store.max_tokens()
        return self._store.layer(layer_idx).num_tokens

    def is_empty(self) -> bool:
        return self._store.max_tokens() == 0

    def append(
        self,
        layer_idx: int,
        keys: torch.Tensor,
        values: torch.Tensor,
        *,
        positions: torch.Tensor | None = None,
    ) -> None:
        self._store.layer(layer_idx).append(keys, values, positions=positions, step=self._step)
        if self.auto_enforce and self.config.capacity is not None:
            self.enforce_capacity(layer_idx)

    def get(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        layer = self._store.layer(layer_idx)
        if not layer.is_initialized:
            raise CacheStateError(
                f"layer {layer_idx} has no cached tokens; append K/V before calling get()."
            )
        keys, values = layer.keys, layer.values
        assert keys is not None and values is not None
        return keys, values

    @contextmanager
    def defer_enforcement(self) -> Iterator[bool]:
        owner = self._defer_depth == 0
        previous = self.auto_enforce
        self._defer_depth += 1
        self.auto_enforce = False
        succeeded = False
        try:
            yield owner
            succeeded = True
        finally:
            self._defer_depth -= 1
            self.auto_enforce = previous
            if owner and previous and succeeded:
                self.enforce_capacity()

    def evict(
        self,
        layer_idx: int | None = None,
        *,
        indices: torch.Tensor | None = None,
        keep: torch.Tensor | None = None,
    ) -> int:
        if indices is not None and keep is not None:
            raise PolicyError("evict() accepts either `indices` or `keep`, not both")
        if indices is None and keep is None:
            return self.enforce_capacity(layer_idx)
        targets = self._target_layers(layer_idx)
        dropped = 0
        for idx in targets:
            num = self._store.num_tokens(idx)
            if num == 0:
                continue
            if keep is not None:
                selection = keep
            else:
                assert indices is not None
                selection = self._complement(indices, num)
            dropped += self._store.layer(idx).keep(selection)
        if dropped:
            self._evictions += 1
            self._evicted_tokens += dropped
        return dropped

    def clear(self) -> None:
        self._store.clear()
        if self.policy is not None:
            self.policy.reset()
        self._step = 0

    def note_attention(
        self,
        layer_idx: int,
        attention: torch.Tensor,
        *,
        mode: str = "last_query",
        query_index: int | None = None,
    ) -> None:
        weights = reduce_attention(attention, mode=mode, query_index=query_index)
        self._store.layer(layer_idx).metadata.note_attention(
            weights, step=self._step, threshold=self.config.attention_access_threshold
        )

    def note_access(self, layer_idx: int, indices: torch.Tensor) -> None:
        self._store.layer(layer_idx).metadata.note_access(indices, step=self._step)

    def state(self, layer_idx: int) -> PolicyState:
        layer = self._store.layer(layer_idx)
        meta = layer.metadata
        capacity = self.config.capacity_for_layer(layer_idx)
        pressure = min(1.0, meta.num_tokens / capacity) if capacity else 0.0
        return PolicyState(
            layer_idx=layer_idx,
            step=self._step,
            num_cached=meta.num_tokens,
            capacity=capacity,
            positions=meta.positions,
            last_access=meta.last_access,
            cum_attention=meta.cum_attention,
            hit_count=meta.hit_count,
            is_sink=meta.is_sink(),
            memory_pressure=pressure,
            eviction_headroom=self.evict_block,
        )

    def enforce_capacity(self, layer_idx: int | None = None) -> int:
        """Bring each layer within its budget, amortised by ``evict_block``."""
        if self.config.capacity is None:
            return 0
        if self.policy is None:
            raise PolicyError("enforce_capacity() needs a policy, but this cache has none.")
        evicted = 0
        for idx in self._target_layers(layer_idx):
            cap = self.config.capacity_for_layer(idx)
            layer = self._store.layer(idx)
            if cap is None or layer.num_tokens <= cap:
                continue
            sinks = self.config.attention_sinks
            target = cap - self.evict_block if self.evict_block else cap
            target = max(target, min(sinks + 1, cap), 1)
            state = self.state(idx)
            scores = self.policy.score(state)
            keep = self.policy.select(scores, target, protect=state.is_sink)
            evicted += layer.keep(keep)
        if evicted:
            self._evictions += 1
            self._evicted_tokens += evicted
        return evicted

    def set_capacity(self, capacity: int | list[int] | None) -> None:
        if capacity is not None and self.policy is None:
            raise PolicyError("a bounded cache requires a policy")
        self.config = self.config.with_capacity(capacity)
        self._store.config = self.config
        for idx, layer in enumerate(self._store.layers):
            layer.set_capacity(self.config.capacity_for_layer(idx))
        if self.auto_enforce and self.config.capacity is not None:
            self.enforce_capacity()

    def advance(self) -> None:
        self._step += 1

    def reset(self) -> None:
        self.clear()

    def stats(self) -> CacheStats:
        tokens = self._store.tokens_per_layer()
        total = sum(tokens)
        capacity = self.config.capacity
        uncompressed = self._store.uncompressed_bytes()
        resident = self._store.bytes_total()
        ratio = (uncompressed / resident) if resident > 0 else 1.0
        from uniqkache.metrics.cache_trace import physical_cache_stats as _physical_cache_stats

        physical_alloc, physical_peak, dequant_scratch = _physical_cache_stats(self)
        utilization: float | None = None
        utilization_per_layer: list[float] | None = None
        if capacity is not None:
            tot_cap = self.config.total_capacity()
            utilization = (total / tot_cap) if tot_cap else None
            utilization_per_layer = [
                (tokens[i] / cap_i) if cap_i else 0.0
                for i, cap_i in enumerate(
                    (self.config.capacity_for_layer(i) for i in range(len(tokens)))
                )
            ]
        return CacheStats(
            num_layers=len(self._store),
            tokens_per_layer=tokens,
            capacity=capacity,
            total_tokens=total,
            max_tokens_in_layer=max(tokens, default=0),
            utilization=utilization,
            bytes_on_device=self._store.bytes_on_device(),
            bytes_offloaded=0,
            bytes_total=resident,
            compression_ratio=ratio,
            evictions=self._evictions,
            compressions=0,
            offloads=0,
            prefetches=0,
            device=str(self._store.device),
            dtype=str(self.config.dtype),
            offloaded_layers=[],
            utilization_per_layer=utilization_per_layer,
            payload_bytes=sum(layer.payload_bytes() for layer in self._store.layers),
            physical_allocated_bytes=physical_alloc,
            peak_allocated_bytes=physical_peak,
            dequant_scratch_bytes=dequant_scratch,
        )

    def state_dict(self) -> dict[str, object]:
        stats = self.stats()
        return {
            "config": self.config.to_dict(),
            "policy": self.policy.state_dict() if self.policy is not None else None,
            "evict_block": self.evict_block,
            "step": self._step,
            "evictions": self._evictions,
            "evicted_tokens": self._evicted_tokens,
            "final_tokens": stats.total_tokens,
        }

    def _target_layers(self, layer_idx: int | None) -> list[int]:
        if layer_idx is None:
            return list(range(len(self._store)))
        self._store.layer(layer_idx)
        return [layer_idx]

    @staticmethod
    def _complement(indices: torch.Tensor, num_tokens: int) -> torch.Tensor:
        indices = indices.to(dtype=torch.long).reshape(-1)
        if indices.numel() and (int(indices.min()) < 0 or int(indices.max()) >= num_tokens):
            raise CacheStateError(
                f"evict indices out of range [0, {num_tokens}): "
                f"min={int(indices.min())}, max={int(indices.max())}"
            )
        mask = torch.ones(num_tokens, dtype=torch.bool)
        mask[indices.cpu()] = False
        return torch.nonzero(mask, as_tuple=False).flatten()

    def __len__(self) -> int:
        return self.num_tokens()

    def __repr__(self) -> str:
        policy_name = self.policy.name if self.policy is not None else "none"
        return (
            f"FastKVCache(layers={self.num_layers}, tokens={self.num_tokens()}, "
            f"capacity={self.config.capacity}, policy={policy_name!r}, "
            f"evict_block={self.evict_block}, device={self._store.device})"
        )


__all__ = [
    "FastKVCache",
    "FastKVStore",
    "FastLayerMetadata",
    "FastLayerStorage",
]
