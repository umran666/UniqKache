"""Streaming residual int8 KV compression (KIVI-style) for online generation.

Why this exists
---------------
The reference :class:`~uniqkache.cache.kv_cache.KVCache` applies
``compress()`` *after* generation (``bench/runner.py``), so the reported
compression is never priced against quality and never affects the forward pass.
Compressing a layer and then appending to it silently materialises the float
tensors and discards compression (``cache/store.py``).

This module keeps a small float32 **residual hot window** of the newest tokens
and stores older tokens in **int8 blocks** as they leave the window, following
KIVI's asymmetric granularity (per-channel key scales, per-token value scales):

* append writes to the hot window in O(1);
* every ``block_size`` tokens, the oldest full block is quantised once in
  O(block_size) and appended to the cold block list — no dequantise/recompress
  cycle over the whole context;
* ``get`` dequantises the cold blocks and concatenates the hot window, so the
  model always sees the exact same tensor interface;
* ``keep`` (eviction) materialises, filters and re-quantises cold blocks; it
  is invoked at most once per ``evict_block`` decode steps when combined with
  :class:`~uniqkache.cache.fast_cache.FastKVCache`.

Reference
---------
Liu et al., "KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache",
ICML 2024 (https://arxiv.org/abs/2402.02750). This implementation uses 8-bit
integer codes with a float32 residual window; it is a mechanism reproduction,
not a claim of matching published KIVI 2-bit results.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from uniqkache.cache.fast_cache import FastKVCache, FastKVStore, FastLayerStorage
from uniqkache.cache.types import CacheConfig, CacheStats
from uniqkache.utils.errors import CacheStateError

_EPS = 1e-12
_QMAX = 127.0
_QMIN = -128.0
_SCALE_BYTES = 4  # float32 affine scales


@dataclass
class QuantBlock:
    """One int8 cold block with KIVI-granularity affine parameters."""

    keys_q: torch.Tensor  # [B, H, W, D] int8
    values_q: torch.Tensor  # [B, H, W, D] int8
    key_scale: torch.Tensor  # [B, H, 1, D] float32 (per channel, shared over tokens)
    value_scale: torch.Tensor  # [B, H, W, 1] float32 (per token, shared over channels)

    def num_tokens(self) -> int:
        return int(self.keys_q.shape[2])

    def dequantize(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.keys_q.to(torch.float32) * self.key_scale, self.values_q.to(
            torch.float32
        ) * self.value_scale

    def bytes(self) -> int:
        return sum(
            int(t.untyped_storage().nbytes())
            for t in (self.keys_q, self.values_q, self.key_scale, self.value_scale)
        )


def _quantize_block(keys: torch.Tensor, values: torch.Tensor) -> QuantBlock:
    """Quantise one block with per-channel keys and per-token values."""
    k32 = keys.to(torch.float32)
    v32 = values.to(torch.float32)
    k_scale = (k32.abs().amax(dim=2, keepdim=True) / _QMAX).clamp_min(_EPS)
    v_scale = (v32.abs().amax(dim=3, keepdim=True) / _QMAX).clamp_min(_EPS)
    k_q = torch.round(k32 / k_scale).clamp(_QMIN, _QMAX).to(torch.int8)
    v_q = torch.round(v32 / v_scale).clamp(_QMIN, _QMAX).to(torch.int8)
    return QuantBlock(k_q, v_q, k_scale, v_scale)


class StreamingQuantLayer(FastLayerStorage):
    """A layer whose cold prefix is int8 and whose hot tail is float32."""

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
        )
        if block_size < 1 or residual < 1:
            raise CacheStateError("block_size and residual must be >= 1")
        self.block_size = block_size
        self.residual = residual
        # Cold blocks are stored in packed contiguous buffers rather than as a
        # list of per-block tensors. Dequantisation is then two vectorised
        # ops (one for K, one for V) instead of 4 launches per cold block.
        self._num_blocks = 0
        self._quantized_tokens = 0
        self._cold_alloc = max(4, (capacity // block_size + 2) if capacity else 64)
        self._cold_k_q = torch.empty(
            (batch_size, num_kv_heads, self._cold_alloc * block_size, head_dim),
            dtype=torch.int8,
            device=device,
        )
        self._cold_v_q = torch.empty_like(self._cold_k_q)
        self._cold_k_scale = torch.empty(
            (batch_size, num_kv_heads, self._cold_alloc, head_dim),
            dtype=torch.float32,
            device=device,
        )
        self._cold_v_scale = torch.empty(
            (batch_size, num_kv_heads, self._cold_alloc, block_size, 1),
            dtype=torch.float32,
            device=device,
        )
        # Partial cold block accumulator. A flush of 1 token (chunk_size=1
        # decode) must NOT create a 1-token quantised block: the affine
        # parameters would dominate the payload. Rows accumulate here until a
        # full `block_size` block is ready to quantise.
        self._pending_keys = torch.empty(
            (batch_size, num_kv_heads, block_size, head_dim), dtype=dtype, device=device
        )
        self._pending_values = torch.empty_like(self._pending_keys)
        self._pending_len = 0
        # Ring-buffer hot window: decode append writes one slot and advances
        # `_hot_start` instead of shifting the whole residual window.
        self._hot_keys = torch.empty(
            (batch_size, num_kv_heads, residual, head_dim), dtype=dtype, device=device
        )
        self._hot_values = torch.empty_like(self._hot_keys)
        self._hot_scratch_k = torch.empty_like(self._hot_keys)
        self._hot_scratch_v = torch.empty_like(self._hot_values)
        self._hot_start = 0
        self._hot_len = 0
        # FastKVCache.get() reads `.keys` then `.values` back-to-back with no
        # mutation in between. Cache the materialised pair for that one read so
        # one get() performs one dequantisation pass, not two.
        self._cached_pair: tuple[torch.Tensor, torch.Tensor] | None = None

    @property
    def cold_tokens(self) -> int:
        return self._quantized_tokens

    @property
    def hot_tokens(self) -> int:
        return self._hot_len

    @property
    def num_blocks(self) -> int:
        return self._num_blocks

    def _grow_cold(self, needed_blocks: int) -> None:
        if needed_blocks <= self._cold_alloc:
            return
        alloc = max(needed_blocks, self._cold_alloc * 2)
        k_q = torch.empty(
            (self.batch_size, self.num_kv_heads, alloc * self.block_size, self.head_dim),
            dtype=torch.int8,
            device=self.device,
        )
        v_q = torch.empty_like(k_q)
        k_scale = torch.empty(
            (self.batch_size, self.num_kv_heads, alloc, self.head_dim),
            dtype=torch.float32,
            device=self.device,
        )
        v_scale = torch.empty(
            (self.batch_size, self.num_kv_heads, alloc, self.block_size, 1),
            dtype=torch.float32,
            device=self.device,
        )
        nc = self._quantized_tokens
        nb = self._num_blocks
        if nb:
            k_q[:, :, :nc, :] = self._cold_k_q[:, :, :nc, :]
            v_q[:, :, :nc, :] = self._cold_v_q[:, :, :nc, :]
            k_scale[:, :, :nb, :] = self._cold_k_scale[:, :, :nb, :]
            v_scale[:, :, :nb, :, :] = self._cold_v_scale[:, :, :nb, :, :]
        self._cold_k_q, self._cold_v_q = k_q, v_q
        self._cold_k_scale, self._cold_v_scale = k_scale, v_scale
        self._cold_alloc = alloc

    def _materialize(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Return the full float K/V pair for the live tokens."""
        n = self.num_tokens
        if n == 0:
            self._cached_pair = None
            return None
        if self._cached_pair is not None and self._cached_pair[0].shape[2] == n:
            return self._cached_pair
        # One preallocated output buffer avoids a multi-tensor torch.cat on
        # every decode step; one vectorised dequantisation per K and V avoids
        # O(num_blocks) kernel launches.
        out_k = torch.empty(
            (self.batch_size, self.num_kv_heads, n, self.head_dim),
            dtype=torch.float32,
            device=self.device,
        )
        out_v = torch.empty_like(out_k)
        nc = self._quantized_tokens
        nb = self._num_blocks
        if nb:
            k_scale = self._cold_k_scale[:, :, :nb, :].repeat_interleave(
                self.block_size, dim=2
            )
            v_scale = self._cold_v_scale[:, :, :nb, :, :].reshape(
                self.batch_size, self.num_kv_heads, nc, 1
            )
            out_k[:, :, :nc, :] = (
                self._cold_k_q[:, :, :nc, :].to(torch.float32) * k_scale
            )
            out_v[:, :, :nc, :] = (
                self._cold_v_q[:, :, :nc, :].to(torch.float32) * v_scale
            )
        cursor = nc
        if self._pending_len:
            w = self._pending_len
            out_k[:, :, cursor : cursor + w, :] = self._pending_keys[:, :, :w, :].to(torch.float32)
            out_v[:, :, cursor : cursor + w, :] = self._pending_values[:, :, :w, :].to(torch.float32)
            cursor += w
        if self._hot_len:
            hk, hv = self._hot_linear()
            w = self._hot_len
            out_k[:, :, cursor : cursor + w, :] = hk.to(torch.float32)
            out_v[:, :, cursor : cursor + w, :] = hv.to(torch.float32)
        self._cached_pair = (out_k, out_v)
        return self._cached_pair

    def _hot_linear(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Chronological view of the hot window (uses scratch only when wrapped)."""
        if self._hot_start + self._hot_len <= self.residual:
            end = self._hot_start + self._hot_len
            return (
                self._hot_keys[:, :, self._hot_start : end, :],
                self._hot_values[:, :, self._hot_start : end, :],
            )
        first = self.residual - self._hot_start
        tail = self._hot_len - first
        self._hot_scratch_k[:, :, :first, :] = self._hot_keys[:, :, self._hot_start :, :]
        self._hot_scratch_k[:, :, first : self._hot_len, :] = self._hot_keys[:, :, :tail, :]
        self._hot_scratch_v[:, :, :first, :] = self._hot_values[:, :, self._hot_start :, :]
        self._hot_scratch_v[:, :, first : self._hot_len, :] = self._hot_values[:, :, :tail, :]
        return (
            self._hot_scratch_k[:, :, : self._hot_len, :],
            self._hot_scratch_v[:, :, : self._hot_len, :],
        )

    def _flush_hot_rows(self, n: int) -> None:
        """Move the oldest `n` hot rows into the cold accumulator without scratch."""
        if n <= 0:
            return
        first = min(n, self.residual - self._hot_start)
        self._flush_to_cold(
            self._hot_keys[:, :, self._hot_start : self._hot_start + first, :],
            self._hot_values[:, :, self._hot_start : self._hot_start + first, :],
        )
        if n > first:
            self._flush_to_cold(
                self._hot_keys[:, :, : n - first, :],
                self._hot_values[:, :, : n - first, :],
            )
        self._hot_start = (self._hot_start + n) % self.residual
        self._hot_len -= n

    def _write_hot(
        self, keys: torch.Tensor, values: torch.Tensor, offset: int, num: int
    ) -> None:
        """Write `num` rows into ring slots starting at `offset`."""
        first = min(num, self.residual - offset)
        self._hot_keys[:, :, offset : offset + first, :] = keys[:, :, :first, :]
        self._hot_values[:, :, offset : offset + first, :] = values[:, :, :first, :]
        if num > first:
            self._hot_keys[:, :, : num - first, :] = keys[:, :, first:num, :]
            self._hot_values[:, :, : num - first, :] = values[:, :, first:num, :]

    @property
    def keys(self) -> torch.Tensor | None:
        pair = self._materialize()
        return None if pair is None else pair[0].to(dtype=self.dtype)

    @property
    def values(self) -> torch.Tensor | None:
        pair = self._materialize()
        return None if pair is None else pair[1].to(dtype=self.dtype)

    def _append_block(self, keys: torch.Tensor, values: torch.Tensor) -> None:
        """Quantise one full block directly into the packed cold buffers."""
        self._grow_cold(self._num_blocks + 1)
        k32 = keys.to(torch.float32)
        v32 = values.to(torch.float32)
        k_scale = (k32.abs().amax(dim=2, keepdim=True) / _QMAX).clamp_min(_EPS)
        v_scale = (v32.abs().amax(dim=3, keepdim=True) / _QMAX).clamp_min(_EPS)
        k_q = torch.round(k32 / k_scale).clamp(_QMIN, _QMAX).to(torch.int8)
        v_q = torch.round(v32 / v_scale).clamp(_QMIN, _QMAX).to(torch.int8)
        start = self._num_blocks * self.block_size
        self._cold_k_q[:, :, start : start + self.block_size, :] = k_q
        self._cold_v_q[:, :, start : start + self.block_size, :] = v_q
        self._cold_k_scale[:, :, self._num_blocks, :] = k_scale[:, :, 0, :]
        self._cold_v_scale[:, :, self._num_blocks, :, :] = v_scale
        self._num_blocks += 1
        self._quantized_tokens += self.block_size

    def _append_blocks_batch(
        self, keys: torch.Tensor, values: torch.Tensor, num_blocks: int
    ) -> None:
        """Quantise ``num_blocks`` full blocks in one vectorised pass.

        Avoids O(num_blocks) per-block kernel launches during multi-token
        prefill chunks, which dominates prefill cost on launch-bound GPUs.
        """
        if num_blocks <= 0:
            return
        bs = self.block_size
        b, h, d = self.batch_size, self.num_kv_heads, self.head_dim
        self._grow_cold(self._num_blocks + num_blocks)
        count = num_blocks * bs
        k32 = keys[:, :, :count, :].to(torch.float32).view(b, h, num_blocks, bs, d)
        v32 = values[:, :, :count, :].to(torch.float32).view(b, h, num_blocks, bs, d)
        k_scale = (k32.abs().amax(dim=3, keepdim=True) / _QMAX).clamp_min(_EPS)
        v_scale = (v32.abs().amax(dim=4, keepdim=True) / _QMAX).clamp_min(_EPS)
        k_q = torch.round(k32 / k_scale).clamp(_QMIN, _QMAX).to(torch.int8)
        v_q = torch.round(v32 / v_scale).clamp(_QMIN, _QMAX).to(torch.int8)
        start = self._num_blocks * bs
        self._cold_k_q[:, :, start : start + count, :] = k_q.reshape(b, h, count, d)
        self._cold_v_q[:, :, start : start + count, :] = v_q.reshape(b, h, count, d)
        self._cold_k_scale[
            :, :, self._num_blocks : self._num_blocks + num_blocks, :
        ] = k_scale[:, :, :, 0, :]
        self._cold_v_scale[
            :, :, self._num_blocks : self._num_blocks + num_blocks, :, :
        ] = v_scale
        self._num_blocks += num_blocks
        self._quantized_tokens += count

    def _flush_to_cold(self, keys: torch.Tensor, values: torch.Tensor) -> None:
        """Accumulate rows, vectorising quantisation of all complete blocks."""
        num = int(keys.shape[2])
        bs = self.block_size
        src = 0
        # 1. Top up a partial pending block (if any) in a single copy.
        if self._pending_len:
            space = bs - self._pending_len
            take = min(space, num)
            self._pending_keys[:, :, self._pending_len : self._pending_len + take, :] = keys[
                :, :, 0:take, :
            ]
            self._pending_values[:, :, self._pending_len : self._pending_len + take, :] = values[
                :, :, 0:take, :
            ]
            self._pending_len += take
            src += take
            if self._pending_len == bs:
                self._append_block(self._pending_keys, self._pending_values)
                self._pending_len = 0
        # 2. Quantise every complete block in the remainder with one batched op.
        full_blocks = (num - src) // bs
        if full_blocks > 0:
            self._append_blocks_batch(keys[:, :, src:], values[:, :, src:], full_blocks)
            src += full_blocks * bs
        # 3. Stash the trailing partial block.
        if src < num:
            rem = num - src
            self._pending_keys[:, :, :rem, :] = keys[:, :, src:num, :]
            self._pending_values[:, :, :rem, :] = values[:, :, src:num, :]
            self._pending_len = rem

    def append(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
        *,
        positions: torch.Tensor | None = None,
        step: int = 0,
    ) -> None:
        if keys.shape != values.shape or keys.dim() != 4:
            raise CacheStateError("keys and values must share 4-D shape")
        if keys.shape[1] != self.num_kv_heads or keys.shape[3] != self.head_dim:
            raise CacheStateError("K/V shape does not match layer configuration")
        if keys.device != self.device or keys.dtype != self.dtype:
            keys = keys.to(device=self.device, dtype=self.dtype)
            values = values.to(device=self.device, dtype=self.dtype)
        num_new = int(keys.shape[2])
        self._cached_pair = None
        # Hot window capacity is `residual`; anything older is queued for cold
        # int8 block quantisation. Slice writes into preallocated buffers avoid
        # a per-token torch.cat of the hot window.
        total = self._hot_len + num_new
        if total <= self.residual:
            self._write_hot(
                keys,
                values,
                (self._hot_start + self._hot_len) % self.residual,
                num_new,
            )
            self._hot_len = total
        else:
            flush = total - self.residual
            from_hot = min(self._hot_len, flush)
            if from_hot:
                self._flush_hot_rows(from_hot)
            from_new = flush - from_hot
            if from_new:
                self._flush_to_cold(
                    keys[:, :, :from_new, :], values[:, :, :from_new, :]
                )
            write_keys = keys[:, :, from_new:, :]
            write_values = values[:, :, from_new:, :]
            self._write_hot(
                write_keys,
                write_values,
                (self._hot_start + self._hot_len) % self.residual,
                int(write_keys.shape[2]),
            )
            self._hot_len += int(write_keys.shape[2])
        self.metadata.append(num_new, positions=positions, step=step, cap=self.capacity)

    def keep(self, indices: torch.Tensor) -> int:
        before = self.num_tokens
        if before == 0:
            return 0
        idx = indices.to(device=self.device, dtype=torch.long).reshape(-1)
        if idx.numel() and (int(idx.min()) < 0 or int(idx.max()) >= before):
            raise CacheStateError(f"keep indices out of range for layer {self.layer_idx}")
        kept = int(idx.numel())
        pair = self._materialize()
        assert pair is not None
        k, v = pair[0].to(dtype=self.dtype), pair[1].to(dtype=self.dtype)
        self._cached_pair = None
        self._num_blocks = 0
        self._quantized_tokens = 0
        self._pending_len = 0
        self._hot_len = 0
        if kept:
            new_k = k[:, :, idx, :].contiguous()
            new_v = v[:, :, idx, :].contiguous()
            # Hot tail stays float; older survivors return to cold int8 blocks.
            cold = max(0, kept - self.residual)
            if cold:
                self._flush_to_cold(new_k[:, :, :cold, :], new_v[:, :, :cold, :])
            self._hot_len = kept - cold
            self._hot_start = 0
            self._hot_keys[:, :, : self._hot_len, :] = new_k[:, :, cold:, :]
            self._hot_values[:, :, : self._hot_len, :] = new_v[:, :, cold:, :]
        self.metadata.keep(idx)
        return before - kept

    def clear(self) -> None:
        super().clear()
        self._cached_pair = None
        self._num_blocks = 0
        self._quantized_tokens = 0
        self._pending_len = 0
        self._hot_start = 0
        self._hot_len = 0

    def _live_bytes(self, tensor: torch.Tensor, rows: int) -> int:
        """Live element bytes for the first `rows` tokens of a 4-D buffer."""
        return (
            rows
            * tensor.shape[0]
            * tensor.shape[1]
            * tensor.shape[3]
            * tensor.element_size()
        )

    def bytes(self) -> int:
        # Scale buffers are always float32 (4 B/element).
        return (
            self._live_bytes(self._cold_k_q, self._quantized_tokens)
            + self._live_bytes(self._cold_v_q, self._quantized_tokens)
            + self.batch_size
            * self._num_blocks
            * self.num_kv_heads
            * self.head_dim
            * _SCALE_BYTES
            + self.batch_size
            * self._num_blocks
            * self.num_kv_heads
            * self.block_size
            * _SCALE_BYTES
            + self._live_bytes(self._pending_keys, self._pending_len)
            + self._live_bytes(self._pending_values, self._pending_len)
            + self._live_bytes(self._hot_keys, self._hot_len)
            + self._live_bytes(self._hot_values, self._hot_len)
        )

    def payload_bytes(self) -> int:
        return self.bytes()

    def uncompressed_bytes(self) -> int:
        return self.uncompressed_bytes_after(self.num_tokens)

    def set_capacity(self, capacity: int | None) -> None:
        self.capacity = capacity

    def quantization_stats(self) -> dict[str, Any]:
        return {
            "cold_tokens": self._quantized_tokens,
            "pending_tokens": self._pending_len,
            "hot_tokens": self._hot_len,
            "num_blocks": self._num_blocks,
            "block_size": self.block_size,
            "residual": self.residual,
        }


class StreamingQuantStore(FastKVStore):
    """A store whose layers use streaming residual int8 compression."""

    def __init__(self, config: CacheConfig, *, block_size: int, residual: int) -> None:
        self.config = config
        self.device = torch.device(config.device)
        self.block_size = block_size
        self.residual = residual
        self._layers = [
            StreamingQuantLayer(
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

    @property
    def layers(self) -> list[StreamingQuantLayer]:  # type: ignore[override]
        return self._layers  # type: ignore[return-value]

    def bytes_total(self) -> int:
        return sum(layer.payload_bytes() for layer in self._layers)

    def bytes_on_device(self) -> int:
        return self.bytes_total()


class StreamingQuantKVCache(FastKVCache):
    """FastKVCache with online streaming residual int8 compression.

    Parameters
    ----------
    block_size:
        Number of tokens per int8 cold block.
    residual:
        Number of newest tokens kept in float32.
    """

    def __init__(
        self,
        config: CacheConfig,
        policy: Any = None,
        *,
        auto_enforce: bool = True,
        evict_block: int = 0,
        block_size: int = 32,
        residual: int = 32,
    ) -> None:
        super().__init__(
            config, policy, auto_enforce=auto_enforce, evict_block=evict_block
        )
        self.block_size = block_size
        self.residual = residual
        self._store = StreamingQuantStore(
            config, block_size=block_size, residual=residual
        )

    @property
    def store(self) -> StreamingQuantStore:  # type: ignore[override]
        return self._store  # type: ignore[return-value]

    def stats(self) -> CacheStats:
        stats = super().stats()
        # FastKVCache.stats derives compression_ratio from bytes_total, which
        # for the quantised store is already payload bytes; keep it consistent.
        return stats

    def quantization_stats(self) -> dict[str, Any]:
        return {
            "block_size": self.block_size,
            "residual": self.residual,
            "layers": [
                layer.quantization_stats()
                for layer in self._store.layers  # type: ignore[attr-defined]
            ],
        }

    def state_dict(self) -> dict[str, object]:
        data = super().state_dict()
        data["quantization"] = {
            "block_size": self.block_size,
            "residual": self.residual,
            "compression": "streaming_int8_kivi",
        }
        return data


__all__ = ["QuantBlock", "StreamingQuantKVCache", "StreamingQuantLayer", "StreamingQuantStore"]
