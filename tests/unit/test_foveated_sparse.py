"""Unit tests for FoveatedKV lossless exact top-k, fused dense, and int8 sparse decode."""

from __future__ import annotations

import torch
import pytest

from uniqkache.cache.foveated import FoveatedKVCache, FoveatedQuantLayer
from uniqkache.cache.types import CacheConfig
from uniqkache.utils.errors import CacheStateError


def _config(
    *, num_layers: int = 4, num_kv_heads: int = 2, head_dim: int = 16,
    batch_size: int = 1, capacity: int | None = None,
) -> CacheConfig:
    return CacheConfig(
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        dtype=torch.float32,
        device="cpu",
        capacity=capacity,
        attention_sinks=2,
        batch_size=batch_size,
    )


def _append(cache: FoveatedKVCache, seq: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    b = cache.config.batch_size
    x = torch.randn(b, 2, seq, 16, generator=g)
    v = torch.randn(b, 2, seq, 16, generator=g)
    for idx in range(cache.num_layers):
        cache.append(idx, x, v, positions=torch.arange(seq))
    return x


class TestExactTopkLayer:
    def test_exact_topk_selects_dominant_key(self) -> None:
        cfg = _config(num_layers=1)
        cache = FoveatedKVCache(cfg, compression="none", fused_dense=True)
        layer = cache._store.layer(0)
        k = torch.randn(1, 2, 128, 16)
        # Make token 77 identical to the query direction so its score dominates.
        q = torch.randn(1, 4, 1, 16)
        k[:, :, 77, :] = q[:, :2, 0, :].norm() * 10.0 * torch.nn.functional.normalize(q[:, :2, 0, :], dim=-1)
        layer.append(k, torch.randn_like(k))
        k_sel, v_sel = layer.exact_topk(q, 1.0 / 4.0, budget=16, sinks=2)
        assert k_sel.shape == (1, 2, 16, 16)
        # The dominant token 77 must be among selected keys (max similarity row).
        sims = (k_sel[0, 0] @ q[0, 0, 0] / (k_sel[0, 0].norm(dim=-1) * q[0, 0, 0].norm())).max()
        assert float(sims) > 0.99

    def test_exact_topk_batch_dimension_independent(self) -> None:
        cfg = _config(num_layers=1, batch_size=2)
        cache = FoveatedKVCache(cfg, compression="none", fused_dense=True)
        layer = cache._store.layer(0)
        k = torch.randn(2, 2, 100, 16)
        v = torch.randn(2, 2, 100, 16)
        layer.append(k, v)
        q = torch.randn(2, 4, 1, 16)
        k_sel, v_sel = layer.exact_topk(q, 0.25, budget=10, sinks=2)
        assert k_sel.shape[0] == 2 and v_sel.shape == k_sel.shape
        # Each batch row's selected keys must come from its own batch slice:
        # compare with a standalone single-batch layer holding only row b.
        for b in range(2):
            solo = FoveatedKVCache(_config(num_layers=1, batch_size=1), compression="none")
            solo_layer = solo._store.layer(0)
            solo_layer.append(k[b : b + 1], v[b : b + 1])
            ref_k, ref_v = solo_layer.exact_topk(q[b : b + 1], 0.25, budget=10, sinks=2)
            # Multiset equality per head (order-independent).
            for sel, ref in ((k_sel, ref_k), (v_sel, ref_v)):
                d = (sel[b][:, :, None, :] - ref[0][:, None, :, :]).abs().amax(dim=-1)
                assert (d.min(dim=-1).values == 0).all()


class TestQuantExactTopk:
    def test_int8_layer_preserves_lossless_occupancy_and_selects(self) -> None:
        cfg = _config(capacity=None)
        cache = FoveatedKVCache(
            cfg,
            compression="int8",
            quant_block_size=16,
            residual=16,
            sieve_enabled=True,
            sieve_mode="exact_topk",
            sieve_top_tokens=64,
            sieve_min_tokens=32,
            fused_dense=True,
        )
        x = _append(cache, 128, seed=3)
        # Occupancy must equal total appended tokens (no eviction).
        for idx in range(cache.num_layers):
            assert cache.num_tokens(idx) == 128
        q = torch.randn(1, 4, 1, 16)
        out, w = cache.attention(2, q, return_weights=False)
        assert out.shape == (1, 4, 1, 16) and w is None
        assert cache.foveated_stats()["sieve_calls"] >= 1
        assert cache.foveated_stats()["compression"] == "int8"
        # Payload must be well below uncompressed fp32.
        full = FoveatedKVCache(cfg, compression="none")
        _append(full, 128, seed=3)
        assert cache.stats().payload_bytes < 0.55 * full.stats().payload_bytes

    def test_int8_requires_unbounded_capacity(self) -> None:
        cfg = _config(capacity=64)
        with pytest.raises(CacheStateError):
            FoveatedKVCache(cfg, compression="int8")

    def test_prefill_tq_greater_than_one_is_dense(self) -> None:
        cfg = _config()
        cache = FoveatedKVCache(
            cfg, compression="int8", quant_block_size=16, residual=16,
            sieve_enabled=True, sieve_mode="exact_topk", sieve_top_tokens=8,
        )
        _append(cache, 96, seed=5)
        before = cache.foveated_stats()["sieve_calls"]
        q = torch.randn(1, 4, 4, 16)
        out, _ = cache.attention(3, q, return_weights=False)
        assert out.shape == (1, 4, 4, 16)
        assert cache.foveated_stats()["sieve_calls"] == before

    def test_invalid_sieve_mode_rejected(self) -> None:
        with pytest.raises(CacheStateError):
            FoveatedKVCache(_config(), compression="int8", sieve_mode="bogus")


class TestFusedDense:
    def test_fused_dense_matches_reference_closely(self) -> None:
        torch.manual_seed(0)
        cfg = _config(num_layers=2)
        c_ref = FoveatedKVCache(cfg, compression="none", fused_dense=False, sieve_enabled=False)
        c_fused = FoveatedKVCache(cfg, compression="none", fused_dense=True, sieve_enabled=False)
        for c in (c_ref, c_fused):
            _append(c, 64, seed=11)
        q = torch.randn(1, 4, 1, 16)
        out_ref, _ = c_ref.attention(1, q, return_weights=True)
        out_fused, w = c_fused.attention(1, q, return_weights=False)
        assert w is None
        assert torch.allclose(out_ref, out_fused, atol=1e-5, rtol=1e-4)


class TestVectorisedQuantisation:
    def test_batched_block_quantisation_matches_sequential(self) -> None:
        from uniqkache.cache.stream_quant import StreamingQuantLayer

        torch.manual_seed(7)
        keys = torch.randn(2, 3, 200, 16)
        vals = torch.randn(2, 3, 200, 16)

        def build(chunks: list[int]) -> StreamingQuantLayer:
            layer = StreamingQuantLayer(
                layer_idx=0, num_kv_heads=3, head_dim=16, dtype=torch.float32,
                device=torch.device("cpu"), batch_size=2, num_sinks=2,
                capacity=None, block_size=16, residual=32,
            )
            pos = 0
            for ch in chunks:
                layer.append(
                    keys[:, :, pos : pos + ch], vals[:, :, pos : pos + ch],
                    positions=torch.arange(pos, pos + ch),
                )
                pos += ch
            return layer

        whole = build([200])
        stepwise = build([1] * 200)
        mixed = build([7, 53, 1, 90, 49])
        assert whole.num_tokens == 200
        k_w, v_w = whole.keys, whole.values
        for other in (stepwise, mixed):
            k_o, v_o = other.keys, other.values
            assert torch.equal(k_w, k_o)
            assert torch.equal(v_w, v_o)

    def test_payload_bytes_include_batch_dimension(self) -> None:
        from uniqkache.cache.stream_quant import StreamingQuantKVCache

        cfg1 = _config(capacity=None, batch_size=1)
        cfg2 = _config(capacity=None, batch_size=2)
        c1 = StreamingQuantKVCache(cfg1, block_size=32, residual=32)
        c2 = StreamingQuantKVCache(cfg2, block_size=32, residual=32)
        for c in (c1, c2):
            b = c.config.batch_size
            x = torch.randn(b, 2, 256, 16)
            for idx in range(c.num_layers):
                c.append(idx, x, torch.randn_like(x), positions=torch.arange(256))
        assert abs(c2.stats().payload_bytes - 2 * c1.stats().payload_bytes) < 8


class TestInstallCacheAttention:
    def test_context_sets_and_restores_flag(self) -> None:
        from uniqkache.models.hf_backend import install_cache_attention

        class DummyModel:
            layers = None

            def named_modules(self):
                return iter(())

        cache = FoveatedKVCache(_config(num_layers=1), compression="none")
        assert getattr(cache, "_hf_sparse_attention", False) is False
        with install_cache_attention(DummyModel(), cache):
            assert cache._hf_sparse_attention is True
        assert cache._hf_sparse_attention is False
