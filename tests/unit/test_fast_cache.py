"""Tests for the high-performance KV-cache backends."""

from __future__ import annotations

import pytest
import torch

from uniqkache.bench.config import ExperimentConfig, RunSpec
from uniqkache.cache.fast_cache import FastKVCache
from uniqkache.cache.kv_cache import KVCache
from uniqkache.cache.stream_quant import StreamingQuantKVCache
from uniqkache.metrics.quality import perplexity
from uniqkache.models.synthetic import build_model
from uniqkache.policies import FastImportancePolicy, build_policy
from uniqkache.runtime.generation import GenerationConfig, GenerationEngine
from uniqkache.utils.errors import CacheStateError, ConfigError, PolicyError


class TestFastLayerMetadata:
    def test_append_and_keep_preserve_signals(self) -> None:
        from uniqkache.cache.fast_cache import FastLayerMetadata

        meta = FastLayerMetadata(num_sinks=2, device=torch.device("cpu"), alloc_cap=8)
        meta.append(5, step=0)
        meta.note_attention(torch.tensor([0.1, 0.2, 0.3, 0.4, 0.0]), step=1)
        assert meta.num_tokens == 5
        assert meta.positions.tolist() == [0, 1, 2, 3, 4]
        assert meta.is_sink().tolist() == [True, True, False, False, False]
        assert torch.allclose(meta.cum_attention, torch.tensor([0.1, 0.2, 0.3, 0.4, 0.0]))

        keep = torch.tensor([0, 1, 3, 4])
        meta.keep(keep)
        assert meta.num_tokens == 4
        assert meta.positions.tolist() == [0, 1, 3, 4]
        assert torch.allclose(meta.cum_attention, torch.tensor([0.1, 0.2, 0.4, 0.0]))
        assert meta.hit_count.tolist() == [1, 1, 1, 0]

    def test_growth_for_unbounded_cache(self) -> None:
        from uniqkache.cache.fast_cache import FastLayerMetadata

        meta = FastLayerMetadata(device=torch.device("cpu"), alloc_cap=8)
        meta.append(10, step=0)
        assert meta.alloc >= 10
        assert meta.num_tokens == 10
        assert meta.positions.tolist() == list(range(10))

    def test_clear_resets_state(self) -> None:
        from uniqkache.cache.fast_cache import FastLayerMetadata

        meta = FastLayerMetadata(device=torch.device("cpu"), alloc_cap=8)
        meta.append(3, step=0)
        meta.clear()
        assert meta.num_tokens == 0
        meta.append(2, step=0)
        assert meta.positions.tolist() == [0, 1]


class TestFastImportancePolicy:
    def test_select_topk_matches_argsort_on_distinct_scores(self) -> None:
        policy = FastImportancePolicy()
        scores = torch.tensor([0.1, 0.9, 0.3, 0.7, 0.5])
        from uniqkache.policies.base import BaseCachePolicy

        expected = BaseCachePolicy.select(policy, scores, 3, None)
        assert policy.select(scores, 3, None).tolist() == expected.tolist()

    def test_select_respects_protection_and_tie_break(self) -> None:
        policy = FastImportancePolicy()
        scores = torch.tensor([1.0, 1.0, 1.0, 0.5, 0.2])
        protect = torch.tensor([True, False, False, False, False])
        # Sink at 0 is protected; one of the tied indices 1/2 fills the remaining slot.
        assert policy.select(scores, 2, protect).tolist() == [0, 1]
        with pytest.raises(PolicyError):
            policy.select(scores, 1, torch.tensor([True, True, False, False, False]))

    def test_score_is_finite_and_sort_free(self) -> None:
        from uniqkache.cache.types import PolicyState

        n = 32
        state = PolicyState(
            layer_idx=0,
            step=10,
            num_cached=n,
            capacity=16,
            positions=torch.arange(n),
            last_access=torch.arange(n) % 8,
            cum_attention=torch.rand(n) * 10,
            hit_count=torch.arange(n),
            is_sink=torch.arange(n) < 4,
            memory_pressure=0.5,
        )
        scores = FastImportancePolicy().score(state)
        assert scores.shape == (n,)
        assert torch.isfinite(scores).all()


class TestFastKVCache:
    @pytest.mark.parametrize("policy", ["sliding_window", "attention_based", "token_importance"])
    def test_bit_for_bit_equivalence_with_reference(self, policy: str) -> None:
        model = build_model("tiny", device="cpu", dtype=torch.float32)
        prompt = torch.randint(0, model.config.vocab_size, (1, 64))
        outputs = []
        for cls in (KVCache, FastKVCache):
            cfg = model.config.cache_config(
                capacity=32, attention_sinks=4, dtype=torch.float32, device="cpu"
            )
            cache = cls(cfg, policy=build_policy(policy))
            res = GenerationEngine(
                model,
                cache,
                GenerationConfig(max_new_tokens=8, seed=0),
                record_attention=True,
            ).generate(prompt)
            outputs.append((res.generated_ids.tolist(), cache.num_tokens(), cache.stats().payload_bytes))
        assert outputs[0] == outputs[1]

    def test_evict_block_never_exceeds_capacity(self) -> None:
        model = build_model("tiny", device="cpu", dtype=torch.float32)
        cfg = model.config.cache_config(
            capacity=32, attention_sinks=4, dtype=torch.float32, device="cpu"
        )
        cache = FastKVCache(cfg, policy=build_policy("fast_importance"), evict_block=8)
        assert cache.evict_block == 8
        cache.append(0, torch.randn(1, 2, 40, 32), torch.randn(1, 2, 40, 32))
        # First enforced trim stops at capacity - evict_block.
        assert cache.num_tokens() == 24
        assert cache.stats().evictions == 1
        cache.append(0, torch.randn(1, 2, 8, 32), torch.randn(1, 2, 8, 32))
        assert cache.num_tokens() == 32
        assert cache.stats().evictions == 1

    def test_empty_get_raises(self) -> None:
        cfg = torch_config()
        cache = FastKVCache(cfg, policy=None)
        with pytest.raises(CacheStateError):
            cache.get(0)

    def test_bounded_cache_requires_policy(self) -> None:
        cfg = torch_config(capacity=16)
        with pytest.raises(PolicyError):
            FastKVCache(cfg, policy=None)

    def test_negative_evict_block_rejected(self) -> None:
        with pytest.raises(CacheStateError):
            FastKVCache(torch_config(capacity=16), policy=build_policy("full_cache"), evict_block=-1)


class TestStreamingQuantKVCache:
    def test_online_int8_reduces_payload_without_destroying_signal(self) -> None:
        torch.manual_seed(0)
        cfg = torch_config(capacity=None)
        cache = StreamingQuantKVCache(cfg, policy=None, block_size=16, residual=16)
        keys = torch.randn(1, 2, 96, 32)
        cache.append(0, keys, keys)
        out_k, out_v = cache.get(0)
        assert out_k.shape == keys.shape
        assert out_v.shape == keys.shape
        # 96 tokens: 80 cold (5 full blocks of 16) + 16 hot fp32.
        assert cache.store.layer(0).cold_tokens == 80  # type: ignore[attr-defined]
        assert cache.store.layer(0).hot_tokens == 16  # type: ignore[attr-defined]
        assert cache.stats().payload_bytes < cfg.bytes_for_tokens(96)
        assert cache.stats().compression_ratio > 1.0
        # Reconstruction error on the cold prefix must be small for int8.
        err = (out_k[:, :, :80, :] - keys[:, :, :80, :]).abs().max().item()
        assert err < 0.1

    def test_chunked_append_matches_single_append_shape(self) -> None:
        torch.manual_seed(1)
        cfg = torch_config(capacity=None)
        a = StreamingQuantKVCache(cfg, policy=None, block_size=16, residual=16)
        b = StreamingQuantKVCache(cfg, policy=None, block_size=16, residual=16)
        x = torch.randn(1, 2, 48, 32)
        a.append(0, x, x)
        for start in range(0, 48, 3):
            b.append(0, x[:, :, start : start + 3, :], x[:, :, start : start + 3, :])
        assert a.store.layer(0).num_tokens == b.store.layer(0).num_tokens == 48
        assert a.stats().payload_bytes == b.stats().payload_bytes
        assert torch.allclose(a.get(0)[0], b.get(0)[0], atol=1e-5)

    def test_quality_is_measured_through_the_quantized_cache(self) -> None:
        model = build_model("tiny", device="cpu", dtype=torch.float32)
        prompt = torch.randint(0, model.config.vocab_size, (1, 32))
        cfg = model.config.cache_config(capacity=None, dtype=torch.float32, device="cpu")
        cache = StreamingQuantKVCache(cfg, policy=None, block_size=16, residual=16)
        result = perplexity(model, prompt, cache=cache, chunk_size=1)
        assert result.value is not None and torch.isfinite(torch.tensor(result.value))
        assert result.details is not None and result.details["used_cache"] is True

    @pytest.mark.parametrize("chunk", [1, 3, 7, 16, 29])
    def test_ring_buffer_chunked_append_matches_single_shot(self, chunk: int) -> None:
        torch.manual_seed(3)
        cfg = torch_config(capacity=None)
        a = StreamingQuantKVCache(cfg, policy=None, block_size=16, residual=16)
        b = StreamingQuantKVCache(cfg, policy=None, block_size=16, residual=16)
        x = torch.randn(1, 2, 96, 32)
        a.append(0, x, x)
        for start in range(0, 96, chunk):
            b.append(0, x[:, :, start : start + chunk, :], x[:, :, start : start + chunk, :])
        assert a.store.layer(0).num_tokens == b.store.layer(0).num_tokens == 96
        assert a.stats().payload_bytes == b.stats().payload_bytes
        assert torch.allclose(a.get(0)[0], b.get(0)[0], atol=1e-5)
        assert torch.allclose(a.get(0)[1], b.get(0)[1], atol=1e-5)
        assert b.store.layer(0).num_blocks == 5

    def test_keep_rebuilds_packed_cold_blocks_and_ring(self) -> None:
        torch.manual_seed(4)
        cfg = torch_config(capacity=64)
        cache = StreamingQuantKVCache(
            cfg,
            policy=build_policy("fast_importance"),
            evict_block=16,
            block_size=16,
            residual=16,
        )
        x = torch.randn(1, 2, 96, 32)
        cache.append(0, x, x)
        cache.enforce_capacity()
        layer = cache.store.layer(0)
        assert layer.num_tokens <= 64
        assert layer._hot_start + layer._hot_len <= layer.residual or layer._hot_len <= layer.residual
        out_k, out_v = cache.get(0)
        assert out_k.shape[2] == layer.num_tokens == out_v.shape[2]
        # Packed cold codes/scales plus pending/hot must match live payload.
        assert layer.payload_bytes() < cfg.bytes_for_tokens(layer.num_tokens)

    def test_explicit_positions_then_default_positions(self) -> None:
        cfg = torch_config(capacity=None)
        cache = FastKVCache(cfg, policy=None)
        cache.append(0, torch.randn(1, 2, 5, 32), torch.randn(1, 2, 5, 32), positions=torch.arange(10, 15))
        cache.append(0, torch.randn(1, 2, 2, 32), torch.randn(1, 2, 2, 32))
        assert torch.equal(
            cache.store.layer(0).metadata.positions,
            torch.tensor([10, 11, 12, 13, 14, 15, 16]),
        )


class TestRunnerIntegration:
    def test_backend_config_roundtrip(self) -> None:
        spec = RunSpec(
            model="synthetic:tiny",
            policy="fast_importance",
            context_length=64,
            capacity=32,
            cache_backend="fast",
            evict_block=8,
            measure_quality=False,
        )
        cfg = ExperimentConfig(name="test", runs=[spec])
        loaded = ExperimentConfig.from_dict(cfg.to_dict())
        assert loaded.runs[0].cache_backend == "fast"
        assert loaded.runs[0].evict_block == 8

    def test_invalid_backend_combinations_rejected(self) -> None:
        with pytest.raises(ConfigError):
            RunSpec(cache_backend="unknown")
        with pytest.raises(ConfigError):
            RunSpec(capacity=32, evict_block=8, cache_backend="reference")
        with pytest.raises(ConfigError):
            RunSpec(cache_backend="fast", compressor="int8")

    def test_runner_produces_quality_checked_record_for_fast_backend(self) -> None:
        from uniqkache.bench.runner import run_spec

        outcome = run_spec(
            RunSpec(
                model="synthetic:tiny",
                policy="fast_importance",
                context_length=48,
                capacity=24,
                attention_sinks=4,
                max_new_tokens=4,
                cache_backend="fast",
                evict_block=8,
                device="cpu",
                measure_quality=True,
                quality_chunk_size=4,
            )
        )
        assert outcome.record.quality_value is not None
        assert outcome.record.cache_bytes_total is not None
        assert outcome.record.policy_config["cache_backend"] == "FastKVCache"
        assert outcome.record.policy_config["evict_block"] == 8


def torch_config(*, capacity: int | None = None):
    from uniqkache.cache.types import CacheConfig

    return CacheConfig(
        num_layers=1,
        num_kv_heads=2,
        head_dim=32,
        dtype=torch.float32,
        device="cpu",
        capacity=capacity,
        attention_sinks=2 if capacity else 0,
        batch_size=1,
    )
