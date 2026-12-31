"""Block-level joint-action KV cache (M3 execution surface).

``BlockActionKVCache`` extends :class:`FoveatedKVCache` with per-block
``(retention, precision, residency, recovery)`` actions. Cold blocks live either
as FP16 K/V or as packed INT8 with per-channel key scales and per-token value
scales (vectorised batch quantisation). A plan may switch a block's precision
explicitly; compressed blocks are never silently expanded into persistent FP16
on the hot path. On-demand dequantisation happens only when attention reads the
blocks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch

from uniqkache.allocator.types import (
    BlockAction,
    BlockRecord,
    EVICT_ACTION,
    KEEP_FP16_GPU,
    KEEP_INT8_GPU,
    Precision,
)
from uniqkache.cache.fast_cache import FastKVStore, FastLayerStorage
from uniqkache.cache.foveated import FoveatedKVCache
from uniqkache.cache.metadata import reduce_attention
from uniqkache.utils.errors import CacheStateError

_EPS = 1e-12
_QMAX = 127.0
_QMIN = -128.0


@dataclass
class _Block:
    """Physical state of one fixed-size KV block."""

    block_idx: int
    start_pos: int
    end_pos: int
    positions: torch.Tensor
    is_digest: torch.Tensor
    keys: torch.Tensor | None = None
    values: torch.Tensor | None = None
    key_q: torch.Tensor | None = None
    value_q: torch.Tensor | None = None
    k_scale: torch.Tensor | None = None
    v_scale: torch.Tensor | None = None
    action: BlockAction = field(default_factory=lambda: KEEP_FP16_GPU)
    action_epoch: int = 0
    attn_mass_ema: float = 0.0
    q_ema: float = 0.0
    k_norm_ema: float = 0.0
    v_norm_ema: float = 0.0
    output_sensitivity: float = 0.0
    mu_quality: float = 0.0
    sigma_quality: float = 0.0
    last_access_step: int = 0

    @property
    def token_count(self) -> int:
        return int(self.positions.numel())

    @property
    def is_int8(self) -> bool:
        return self.key_q is not None and self.keys is None

    def live_bytes(self) -> int:
        if self.keys is not None and self.values is not None:
            return int(
                self.keys.numel() * self.keys.element_size()
                + self.values.numel() * self.values.element_size()
            )
        if self.key_q is not None and self.value_q is not None:
            data = int(self.key_q.numel() + self.value_q.numel())
            scales = (
                int((self.k_scale.numel() if self.k_scale is not None else 0)
                    + (self.v_scale.numel() if self.v_scale is not None else 0)) * 4
            )
            return data + scales
        return 0


class BlockActionLayer(FastLayerStorage):
    """One layer's block store with explicit FP16 / INT8 representations."""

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
        block_size: int,
        hot_tail: int,
        default_action: BlockAction,
    ) -> None:
        super().__init__(
            layer_idx=layer_idx,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            dtype=dtype,
            device=device,
            batch_size=batch_size,
            num_sinks=num_sinks,
            capacity=None,
        )
        if block_size < 1:
            raise CacheStateError(f"block_size must be >= 1, got {block_size}")
        self.block_size = int(block_size)
        self.hot_tail = max(int(hot_tail), 0)
        self.default_action = default_action
        self.blocks_: dict[int, _Block] = {}
        self._next_block_idx = 0
        self.evictions = 0
        self._pending_keys = torch.empty(
            (batch_size, num_kv_heads, block_size, head_dim), dtype=dtype, device=device
        )
        self._pending_values = torch.empty_like(self._pending_keys)
        self._pending_positions = torch.zeros(block_size, dtype=torch.long, device=device)
        self._pending_digest = torch.zeros(block_size, dtype=torch.bool, device=device)
        self._pending_len = 0

    # -- quantisation helpers (vectorised batch form) ----------------------

    @staticmethod
    def _quantize_batch(
        keys: torch.Tensor, values: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Quantise ``[B,H,T,D]`` K/V to packed int8 with KIVI-style scales."""
        k32 = keys.to(torch.float32)
        v32 = values.to(torch.float32)
        k_scale = (k32.abs().amax(dim=2, keepdim=True) / _QMAX).clamp_min(_EPS)
        v_scale = (v32.abs().amax(dim=3, keepdim=True) / _QMAX).clamp_min(_EPS)
        k_q = torch.round(k32 / k_scale).clamp(_QMIN, _QMAX).to(torch.int8)
        v_q = torch.round(v32 / v_scale).clamp(_QMIN, _QMAX).to(torch.int8)
        return k_q, v_q, k_scale[:, :, 0, :].unsqueeze(2), v_scale

    def _dequantize(self, block: _Block) -> tuple[torch.Tensor, torch.Tensor]:
        assert block.key_q is not None and block.value_q is not None
        assert block.k_scale is not None and block.v_scale is not None
        k = (block.key_q.to(torch.float32) * block.k_scale).to(self.dtype)
        v = (block.value_q.to(torch.float32) * block.v_scale).to(self.dtype)
        return k, v

    def _make_block(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
        positions: torch.Tensor,
        is_digest: torch.Tensor,
        action: BlockAction,
        step: int,
    ) -> _Block:
        idx = self._next_block_idx
        self._next_block_idx += 1
        kn = keys.to(torch.float32).norm(dim=-1)
        vn = values.to(torch.float32).norm(dim=-1)
        block = _Block(
            block_idx=idx,
            start_pos=int(positions[0].item()),
            end_pos=int(positions[-1].item()),
            positions=positions.clone(),
            is_digest=is_digest.clone(),
            action=action,
            action_epoch=0,
            k_norm_ema=float(kn.mean().item()),
            v_norm_ema=float(vn.mean().item()),
            last_access_step=step,
        )
        if action.precision is Precision.INT8:
            kq, vq, ks, vs = self._quantize_batch(keys, values)
            block.key_q, block.value_q, block.k_scale, block.v_scale = kq, vq, ks, vs
        else:
            block.keys, block.values = keys.clone(), values.clone()
        return block

    def _emit_pending(self, step: int) -> None:
        keys = self._pending_keys[:, :, : self.block_size, :].clone()
        values = self._pending_values[:, :, : self.block_size, :].clone()
        positions = self._pending_positions.clone()
        is_digest = self._pending_digest.clone()
        is_sink = bool((positions < self.num_sinks).any().item())
        action = KEEP_FP16_GPU if is_sink else self.default_action
        block = self._make_block(keys, values, positions, is_digest, action, step)
        self.blocks_[block.block_idx] = block
        self._pending_len = 0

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
        keys = keys.to(device=self.device, dtype=self.dtype)
        values = values.to(device=self.device, dtype=self.dtype)
        num_new = int(keys.shape[2])
        pos = (
            positions.to(device=self.device, dtype=torch.long).reshape(-1)
            if positions is not None
            else torch.arange(
                self._last_position() + 1,
                self._last_position() + 1 + num_new,
                device=self.device,
            )
        )
        if pos.shape[0] != num_new:
            raise CacheStateError("positions length does not match keys")
        src = 0
        while src < num_new:
            take = min(self.block_size - self._pending_len, num_new - src)
            start = self._pending_len
            self._pending_keys[:, :, start : start + take, :] = keys[:, :, src : src + take, :]
            self._pending_values[:, :, start : start + take, :] = values[:, :, src : src + take, :]
            self._pending_positions[start : start + take] = pos[src : src + take]
            self._pending_digest[start : start + take] = False
            self._pending_len += take
            src += take
            if self._pending_len == self.block_size:
                self._emit_pending(step)
        self.metadata.append(num_new, positions=pos, step=step, cap=None)

    def _last_position(self) -> int:
        tail = int(self._pending_positions[: self._pending_len].max().item()) if self._pending_len else -1
        block_tail = max((b.end_pos for b in self.blocks_.values()), default=-1)
        return max(tail, block_tail)

    def positions(self) -> torch.Tensor:
        parts = [self.blocks_[idx].positions for idx in sorted(self.blocks_)]
        if self._pending_len:
            parts.append(self._pending_positions[: self._pending_len])
        return torch.cat(parts) if parts else torch.zeros(0, dtype=torch.long, device=self.device)

    def materialize(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return chronological K/V in layer dtype; dequantise INT8 blocks on demand."""
        n = self.num_tokens
        if n == 0:
            empty = torch.empty(
                (self.batch_size, self.num_kv_heads, 0, self.head_dim),
                dtype=self.dtype,
                device=self.device,
            )
            return empty, empty
        k_parts: list[torch.Tensor] = []
        v_parts: list[torch.Tensor] = []
        for idx in sorted(self.blocks_):
            block = self.blocks_[idx]
            if block.is_int8:
                k, v = self._dequantize(block)
            else:
                assert block.keys is not None and block.values is not None
                k, v = block.keys, block.values
            k_parts.append(k)
            v_parts.append(v)
        if self._pending_len:
            k_parts.append(self._pending_keys[:, :, : self._pending_len, :])
            v_parts.append(self._pending_values[:, :, : self._pending_len, :])
        return torch.cat(k_parts, dim=2), torch.cat(v_parts, dim=2)

    @property
    def keys(self) -> torch.Tensor | None:
        return self.materialize()[0] if self.num_tokens else None

    @property
    def values(self) -> torch.Tensor | None:
        return self.materialize()[1] if self.num_tokens else None

    def apply_action(self, block_idx: int, action: BlockAction, *, epoch: int = 0) -> int:
        """Apply an explicit block action; returns 1 when state changed."""
        block = self.blocks_.get(block_idx)
        if block is None:
            return 0  # pending hot block is always KEEP_FP16_GPU; no-op
        if action.retention is EVICT_ACTION.retention:
            del self.blocks_[block_idx]
            self.evictions += 1
            return 1
        if action is block.action:
            block.action_epoch = epoch
            return 0
        if action.precision is Precision.INT8 and not block.is_int8:
            assert block.keys is not None and block.values is not None
            kq, vq, ks, vs = self._quantize_batch(block.keys, block.values)
            block.key_q, block.value_q, block.k_scale, block.v_scale = kq, vq, ks, vs
            block.keys = None
            block.values = None
        elif action.precision is Precision.FP16 and block.is_int8:
            # Explicit plan action: dequantise this block only, never the whole cache.
            k, v = self._dequantize(block)
            block.keys, block.values = k, v
            block.key_q = block.value_q = block.k_scale = block.v_scale = None
        block.action = action
        block.action_epoch = epoch
        return 1

    def gpu_bytes(self) -> int:
        element_size = torch.empty((), dtype=self.dtype).element_size()
        tail = (
            self._pending_len * 2 * self.batch_size * self.num_kv_heads
            * self.head_dim * element_size
        )
        return sum(b.live_bytes() for b in self.blocks_.values()) + tail

    def clear(self) -> None:
        super().clear()
        self.blocks_.clear()
        self._next_block_idx = 0
        self._pending_len = 0
        self.evictions = 0


class BlockActionStore(FastKVStore):
    """Store facade with :class:`BlockActionLayer` layers."""

    def __init__(
        self,
        config: Any,
        *,
        block_size: int,
        hot_tail: int,
        default_action: BlockAction,
    ) -> None:
        self.config = config
        self.device = torch.device(config.device)
        self._layers = [
            BlockActionLayer(
                layer_idx=idx,
                num_kv_heads=config.num_kv_heads,
                head_dim=config.head_dim,
                dtype=config.dtype,
                device=self.device,
                batch_size=config.batch_size,
                num_sinks=config.attention_sinks,
                block_size=block_size,
                hot_tail=hot_tail,
                default_action=default_action,
            )
            for idx in range(config.num_layers)
        ]

    def bytes_total(self) -> int:
        return sum(layer.gpu_bytes() for layer in self._layers)

    def bytes_on_device(self) -> int:
        return self.bytes_total()


class BlockActionKVCache(FoveatedKVCache):
    """KV cache exposing block-level joint actions while preserving FoveatedKV defaults."""

    def __init__(
        self,
        config: Any,
        policy: Any = None,
        *,
        block_size: int = 16,
        hot_tail: int = 16,
        default_action: BlockAction = KEEP_FP16_GPU,
        auto_enforce: bool = False,
        attention_sinks: int | None = None,
    ) -> None:
        if attention_sinks is not None:
            if attention_sinks < 0:
                raise CacheStateError(
                    f"attention_sinks must be >= 0, got {attention_sinks}"
                )
            config = config.with_attention_sinks(attention_sinks)
        if config.capacity is not None:
            raise CacheStateError(
                "BlockActionKVCache uses allocator plans for capacity control; "
                "construct CacheConfig with capacity=None"
            )
        super().__init__(
            config,
            policy=policy,
            auto_enforce=auto_enforce,
            evict_block=0,
            compression="none",
            sieve_enabled=False,
            fused_attention=False,
        )
        self.block_size = int(block_size)
        self.hot_tail = int(hot_tail)
        self.default_action = default_action
        self._store = BlockActionStore(
            config,
            block_size=self.block_size,
            hot_tail=self.hot_tail,
            default_action=default_action,
        )
        self._store.config = self.config
        self.plan_epoch = 0
        self._feedback_count = 0

    @property
    def store(self) -> BlockActionStore:  # type: ignore[override]
        return self._store  # type: ignore[return-value]

    def blocks(self, layer_idx: int) -> list[BlockRecord]:
        """Return one :class:`BlockRecord` per resident block (plus hot pending)."""
        layer = self._store.layer(layer_idx)
        last_pos = layer._last_position()
        records: list[BlockRecord] = []
        per_token = (
            2 * self.config.batch_size * self.config.num_kv_heads
            * self.config.head_dim * self.config.element_size
        )
        for idx in sorted(layer.blocks_):
            b = layer.blocks_[idx]
            n = b.token_count
            is_sink = b.start_pos < self.config.attention_sinks
            is_hot = b.end_pos > last_pos - self.hot_tail
            records.append(
                BlockRecord(
                    layer_idx=layer_idx,
                    block_idx=b.block_idx,
                    start_pos=b.start_pos,
                    end_pos=b.end_pos,
                    token_count=n,
                    is_digest=bool(b.is_digest.any().item()),
                    is_sink=is_sink,
                    is_hot=is_hot,
                    attn_mass_ema=b.attn_mass_ema,
                    q_ema=b.q_ema,
                    k_norm_ema=b.k_norm_ema,
                    v_norm_ema=b.v_norm_ema,
                    output_sensitivity=b.output_sensitivity,
                    mu_quality=b.mu_quality,
                    sigma_quality=b.sigma_quality,
                    last_access_step=b.last_access_step,
                    weight_bytes_fp16=n * per_token,
                    action=b.action,
                    action_epoch=b.action_epoch,
                )
            )
        if layer._pending_len:
            pos = layer._pending_positions[: layer._pending_len]
            records.append(
                BlockRecord(
                    layer_idx=layer_idx,
                    block_idx=layer._next_block_idx,
                    start_pos=int(pos[0].item()),
                    end_pos=int(pos[-1].item()),
                    token_count=layer._pending_len,
                    is_digest=False,
                    is_sink=bool((pos < self.config.attention_sinks).any().item()),
                    is_hot=True,
                    weight_bytes_fp16=layer._pending_len * per_token,
                    action=KEEP_FP16_GPU,
                    action_epoch=self.plan_epoch,
                )
            )
        return records

    def apply_plan(self, plan: Any) -> int:
        """Apply validated per-block actions; never silently expands compressed KV."""
        changed = 0
        for (layer_idx, block_idx), action in sorted(plan.actions.items()):
            layer = self._store.layer(layer_idx)
            changed += layer.apply_action(block_idx, action, epoch=self.plan_epoch)
        self.plan_epoch = int(getattr(plan, "plan_epoch", self.plan_epoch))
        return changed

    def update_block_signals(
        self, *, observed_delta: float, residual: float, alpha: float = 0.3
    ) -> None:
        """EWMA update of calibrated mu/sigma from observed quality feedback."""
        for layer_idx in range(self.num_layers):
            for b in self._store.layer(layer_idx).blocks_.values():
                b.attn_mass_ema = (1.0 - alpha) * b.attn_mass_ema + alpha * min(1.0, max(0.0, observed_delta))
                b.output_sensitivity = (1.0 - alpha) * b.output_sensitivity + alpha * abs(residual)
                b.mu_quality = (1.0 - alpha) * b.mu_quality + alpha * observed_delta
                b.sigma_quality = (1.0 - alpha) * b.sigma_quality + alpha * abs(residual)
        self._feedback_count += 1

    def allocator_stats(self) -> dict[str, Any]:
        layers = self._store.layers
        actions: dict[str, int] = {}
        for layer in layers:
            for b in layer.blocks_.values():
                key = b.action.to_dict()["retention"] + ":" + b.action.to_dict()["precision"]
                actions[key] = actions.get(key, 0) + 1
        return {
            "gpu_bytes": int(sum(layer.gpu_bytes() for layer in layers)),
            "host_bytes": 0,
            "evictions": int(sum(layer.evictions for layer in layers)),
            "blocks": sum(len(layer.blocks_) for layer in layers),
            "actions": actions,
            "plan_epoch": self.plan_epoch,
            "feedback_count": self._feedback_count,
        }

    def append(
        self,
        layer_idx: int,
        keys: torch.Tensor,
        values: torch.Tensor,
        *,
        positions: torch.Tensor | None = None,
    ) -> None:
        layer = self._store.layer(layer_idx)
        layer.append(keys, values, positions=positions, step=self._step)
        if self.auto_enforce and self.config.capacity is not None:
            self.enforce_capacity(layer_idx)

    def get(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        layer = self._store.layer(layer_idx)
        if not layer.is_initialized:
            raise CacheStateError(f"layer {layer_idx} has no cached tokens")
        return layer.materialize()

    def note_attention(
        self,
        layer_idx: int,
        attention: torch.Tensor,
        *,
        mode: str = "last_query",
        query_index: int | None = None,
    ) -> None:
        weights = reduce_attention(attention, mode=mode, query_index=query_index).to(torch.float32)
        layer = self._store.layer(layer_idx)
        pos = layer.positions()
        if weights.shape[0] != pos.shape[0]:
            return
        alpha = 0.3
        for idx, b in layer.blocks_.items():
            mask = (pos >= b.start_pos) & (pos <= b.end_pos)
            if mask.any():
                mass = float(weights[mask].mean().item())
                b.attn_mass_ema = (1.0 - alpha) * b.attn_mass_ema + alpha * mass
                b.last_access_step = self._step

    def attention(
        self,
        layer_idx: int,
        query: torch.Tensor,
        *,
        attn_mask: torch.Tensor | None = None,
        scale: float | None = None,
        return_weights: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        layer = self._store.layer(layer_idx)
        keys, values = layer.materialize()
        tq = int(query.shape[-2])
        if scale is None:
            scale = 1.0 / math.sqrt(int(query.shape[-1]))
        if attn_mask is None and tq > 1:
            pos = layer.positions()
            qpos = pos[-tq:]
            attn_mask = pos.reshape(1, -1) <= qpos.reshape(-1, 1)
        exact = self.plan_epoch == 0 and all(
            not b.is_int8 for layer_obj in self._store.layers for b in layer_obj.blocks_.values()
        )
        if exact:
            out, weights = self._dense_attention(query, keys, values, attn_mask, scale)
        else:
            out, weights = self._dense_attention_gqa(query, keys, values, attn_mask, scale)
        return out, (weights if return_weights else None)


__all__ = ["BlockActionKVCache", "BlockActionLayer", "BlockActionStore"]
