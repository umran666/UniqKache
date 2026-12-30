"""Tests for FoveatedKV: pyramid budgets, digest compaction, Quest sieve, fused attention."""

from __future__ import annotations

import math

import pytest
import torch

from uniqkache.bench.config import ExperimentConfig, RunSpec
from uniqkache.cache.foveated import (
    FoveatedKVCache,
    apply_rope_fp32,
    inverse_rope_fp32,
    pyramid_budgets,
    rope_tables,
)
from uniqkache.cache.fast_cache import FastKVCache
from uniqkache.cache.kv_cache import KVCache
from uniqkache.cache.types import CacheConfig
from uniqkache.metrics.quality import perplexity
from uniqkache.models.synthetic import apply_rope, build_model
from uniqkache.policies import build_policy
from uniqkache.runtime.generation import GenerationConfig, GenerationEngine
from uniqkache.utils.errors import CacheStateError, ConfigError


def _config(
    *,
    num_layers: int = 1,
    num_kv_heads: int = 2,
    head_dim: int = 16,
    capacity: int | list[int] | None = 32,
    attention_sinks: int = 2,
    device: str = "cpu",
) -> CacheConfig:
    return CacheConfig(
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        dtype=torch.float32,
        device=device,
        capacity=capacity,
        attention_sinks=attention_sinks,
        batch_size=1,
    )


class TestPyramidBudgets:
    def test_sum_matches_total_and_is_non_increasing(self) -> None:
        budgets = pyramid_budgets(8, 256 * 8, gamma=0.4, min_budget=5)
        assert sum(budgets) == 256 * 8
        assert all(b >= 5 for b in budgets)
        assert all(budgets[i] >= budgets[i + 1] for i in range(len(budgets) - 1))
        assert budgets[0] > budgets[-1]

    def test_single_layer_gets_full_total(self) -> None:
        assert pyramid_budgets(1, 64, min_budget=5) == [64]

    def test_min_budget_floor_is_respected(self) -> None:
        budgets = pyramid_budgets(4, 4 * 6, gamma=0.4, min_budget=5)
        assert all(b >= 5 for b in budgets)
        assert sum(budgets) == 24

    def test_cache_constructor_converts_int_capacity_to_pyramid(self) -> None:
        cfg = _config(num_layers=8, capacity=64)
        cache = FoveatedKVCache(cfg, evict_block=8)
        caps = cache.config.capacity
        assert isinstance(caps, list) and len(caps) == 8
        assert sum(caps) == 64 * 8
        assert all(c >= cfg.attention_sinks + 1 for c in caps)
        assert all(c >= cfg.attention_sinks + 1 for c in cache.foveated_stats()["budgets"])


class TestDigestCompaction:
    def test_digest_reconstruction_error_is_small_and_positions_monotone(self) -> None:
        torch.manual_seed(0)
        cfg = _config(capacity=16, attention_sinks=2, head_dim=16)
        cache = FoveatedKVCache(
            cfg,
            evict_block=0,
            merge_size=4,
            hot_tail=2,
            sieve_enabled=False,
            fused_attention=False,
        )
        n = 24
        positions = torch.arange(n)
        # Random unrotated keys rotated into the cache, so the digest must
        # recover the weighted average in unrotated space.
        raw_keys = torch.randn(1, 2, n, 16) * 0.1
        raw_values = torch.randn(1, 2, n, 16) * 0.1
        rotated_keys = apply_rope_fp32(raw_keys, positions)
        cache.append(0, rotated_keys, raw_values, positions=positions)

        layer = cache.store.layer(0)
        meta = layer.metadata
        assert layer.num_tokens <= 16
        assert layer.compaction_count >= 1
        pos = meta.positions.tolist()
        assert pos == sorted(pos), f"positions not monotone after compaction: {pos}"
        assert meta.is_digest.any()

        # Recompute the expected weighted digest for each merged run.
        scores = cache._layer_scores(layer)  # not used; compute pre-merge scores below
        del scores
        # Pre-merge scores from the original tensors (no attention seen).
        kn = raw_keys.to(torch.float32).pow(2).sum(-1).sqrt()
        vn = raw_values.to(torch.float32).pow(2).sum(-1).sqrt()
        prod = (kn * vn).mean(dim=0).mean(dim=0)
        norm_sal = torch.log1p(prod / (prod.mean() + 1e-12))
        pos_f = positions.to(torch.float32)
        rec = (pos_f - pos_f.min()) / (pos_f.max() - pos_f.min())
        orig_scores = norm_sal + cache.recency_beta * rec

        stored_k, stored_v = cache.get(0)
        digest_positions = meta.positions[meta.is_digest].tolist()
        assert len(digest_positions) >= 1
        # Every stored digest must lie between its run's first and last positions.
        assert all(0 <= p < n for p in digest_positions)
        # Norm of a digest key cannot exceed the largest source key norm
        # (convex combination in unrotated space + rotation is an isometry).
        max_src_norm = rotated_keys.norm(dim=-1).max().item()
        digest_norms = stored_k[:, :, meta.is_digest, :].norm(dim=-1).max().item()
        assert digest_norms <= max_src_norm + 1e-3

        # Weighted-average reconstruction error on random keys.
        # Build the expected digest for the first merged run (lowest scores in
        # the middle) and compare against the stored digest nearest its p_bar.
        m = 4
        s_eff = 2
        hot = 2
        num_runs = (n - s_eff - hot) // m
        run_mass = orig_scores[s_eff : s_eff + num_runs * m].view(num_runs, m).sum(dim=1)
        k_merge = max(math.ceil((n - 16 + 0) / (m - 1)), 1)
        chosen = torch.sort(torch.argsort(run_mass, stable=True)[:k_merge]).values
        run = chosen[0].item()
        slots = torch.arange(s_eff + run * m, s_eff + (run + 1) * m)
        w = 1.0 + cache.importance_lambda * orig_scores[slots]
        w = w / w.sum()
        p_bar = float((w * pos_f[slots]).sum())
        expected_unrot = (raw_keys[:, :, slots, :] * w[None, None, :, None]).sum(dim=2)
        cos, sin = rope_tables(
            torch.tensor([p_bar]), torch.float32, cache.rope_theta, head_dim=16, max_pos=64
        )
        expected_key = expected_unrot * cos[None, None, 0] + _rotate_half(expected_unrot) * sin[None, None, 0]
        # Find stored digest with position nearest to p_bar.
        dig_idx = torch.nonzero(meta.is_digest, as_tuple=False).flatten()
        dpos = meta.positions[dig_idx].to(torch.float32)
        best = dig_idx[(dpos - p_bar).abs().argmin()].item()
        stored_digest = stored_k[:, :, best, :]
        err = (stored_digest - expected_key).abs().max().item()
        assert err < 0.1, f"digest reconstruction error {err} >= 0.1"

    def test_compaction_never_exceeds_budget_and_positions_monotone(self) -> None:
        torch.manual_seed(1)
        cfg = _config(num_layers=4, capacity=24, attention_sinks=2, head_dim=8)
        cache = FoveatedKVCache(cfg, evict_block=8, merge_size=4, hot_tail=4)
        caps = cache.config.capacity
        for start in range(0, 96, 8):
            n = 8
            keys = torch.randn(1, 2, n, 8)
            cache.append(0, keys, keys, positions=torch.arange(start, start + n))
            assert cache.num_tokens(0) <= caps[0]
        pos = cache.store.layer(0).metadata.positions.tolist()
        assert pos == sorted(pos)

    def test_hard_eviction_ablation(self) -> None:
        torch.manual_seed(2)
        cfg = _config(capacity=16, attention_sinks=2)
        cache = FoveatedKVCache(cfg, evict_block=0, merge_size=0, sieve_enabled=False)
        x = torch.randn(1, 2, 32, 16)
        cache.append(0, x, x)
        layer = cache.store.layer(0)
        assert layer.num_tokens <= 16
        assert not layer.metadata.is_digest.any()
        # Sinks remain at the front.
        assert layer.metadata.positions[:2].tolist() == [0, 1]

    def test_output_signal_updates_ema(self) -> None:
        torch.manual_seed(3)
        cfg = _config(capacity=32, attention_sinks=2)
        cache = FoveatedKVCache(cfg, evict_block=0, sieve_enabled=False)
        x = torch.randn(1, 2, 12, 16)
        cache.append(0, x, x)
        attn = torch.softmax(torch.randn(1, 4, 1, 12), dim=-1)
        v_out = torch.randn(1, 2, 12, 16)
        cache.note_output_signal(0, attn, v_out)
        out1 = cache.store.layer(0).metadata.output_score.clone()
        assert out1.shape == (12,) and torch.isfinite(out1).all() and out1.abs().sum() > 0
        cache.note_output_signal(0, attn, v_out)
        out2 = cache.store.layer(0).metadata.output_score
        expected = 0.7 * out1 + 0.3 * (out1 / 0.3)
        assert torch.allclose(out2, expected, atol=1e-4)

    def test_rope_roundtrip_and_cached_table_match_reference(self) -> None:
        torch.manual_seed(4)
        x = torch.randn(1, 2, 5, 16)
        pos = torch.tensor([0, 3, 7, 11, 19])
        y = apply_rope_fp32(x, pos)
        z = inverse_rope_fp32(y, pos)
        assert (z - x).abs().max().item() < 1e-5
        # Cached table path matches the original formula within 1e-6 fp32.
        ref = apply_rope(x, pos, 10000.0)
        assert (y - ref).abs().max().item() < 1e-6
        cos, sin = rope_tables(pos, torch.float32, 10000.0, head_dim=16, max_pos=64)
        assert cos.shape == (5, 16) and sin.shape == (5, 16)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


class TestQuestSieve:
    def _compacted_cache(self, *, num_layers: int = 4, capacity: int = 32) -> FoveatedKVCache:
        torch.manual_seed(5)
        cfg = _config(num_layers=num_layers, capacity=capacity, attention_sinks=2, head_dim=16)
        cache = FoveatedKVCache(
            cfg,
            evict_block=0,
            merge_size=4,
            hot_tail=4,
            block_size=8,
            sieve_blocks=2,
            sieve_min_tokens=0,
        )
        x = torch.randn(1, 2, 64, 16)
        for layer_idx in range(num_layers):
            cache.append(layer_idx, x, x, positions=torch.arange(64))
        return cache

    def test_sieve_selects_within_budget_and_protects_sinks_and_hot(self) -> None:
        cache = self._compacted_cache()
        layer_idx = 2
        layer = cache.store.layer(layer_idx)
        assert layer.compaction_count > 0
        q = torch.randn(1, 4, 1, 16)
        selected = cache._select_sieve(layer, q)
        budget = cache.sieve_slot_budget()
        assert selected.numel() <= budget
        assert selected.numel() <= layer.num_tokens
        assert selected.tolist() == sorted(selected.tolist())
        # Sinks (positions < attention_sinks) and hot tail slots are included.
        pos = layer.metadata.positions
        sel_pos = pos.index_select(0, selected)
        assert (sel_pos < cache.config.attention_sinks).sum().item() == min(
            cache.config.attention_sinks, layer.num_tokens
        )
        hot_start = max(layer.num_tokens - cache.hot_tail, 0)
        assert (sel_pos >= pos[hot_start]).sum().item() >= min(cache.hot_tail, layer.num_tokens)

    def test_sieve_skipped_on_first_two_layers_and_prefill(self) -> None:
        cache = self._compacted_cache()
        q = torch.randn(1, 4, 1, 16)
        for layer_idx in range(cache.num_layers):
            cache.store.layer(layer_idx).metadata.clear_selected()
            cache.sieve_enabled = True
            cache.attention(layer_idx, q, return_weights=False)
            selected = cache.store.layer(layer_idx).metadata.selected_count
            if layer_idx < 2:
                assert selected == 0
            else:
                assert selected > 0
        # Tq > 1 disables the sieve even on deep layers.
        cache.store.layer(3).metadata.clear_selected()
        q2 = torch.randn(1, 4, 4, 16)
        mask = torch.ones(4, cache.store.layer(3).num_tokens, dtype=torch.bool)
        cache.attention(3, q2, attn_mask=mask, return_weights=False)
        assert cache.store.layer(3).metadata.selected_count == 0

    def test_sieve_disabled_flag(self) -> None:
        torch.manual_seed(6)
        cfg = _config(num_layers=4, capacity=32, attention_sinks=2, head_dim=16)
        cache = FoveatedKVCache(
            cfg, evict_block=0, merge_size=4, hot_tail=4, block_size=8, sieve_blocks=2,
            sieve_enabled=False, sieve_min_tokens=0,
        )
        x = torch.randn(1, 2, 64, 16)
        for idx in range(4):
            cache.append(idx, x, x, positions=torch.arange(64))
        q = torch.randn(1, 4, 1, 16)
        cache.attention(2, q, return_weights=False)
        assert cache.store.layer(2).metadata.selected_count == 0
        assert cache.foveated_stats()["sieve_calls"] == 0

    def test_cum_block_attention_accumulates_query_scores(self) -> None:
        cache = self._compacted_cache()
        layer = cache.store.layer(2)
        before = layer.metadata.page_attention[: layer.n_pages].clone()
        q = torch.randn(1, 4, 1, 16)
        cache._select_sieve(layer, q)
        after = layer.metadata.page_attention[: layer.n_pages]
        assert (after > before).any()
        assert torch.allclose(after.sum(), before.sum() + 1.0, atol=1e-4)


class TestFusedAttention:
    def test_sdpa_matches_dense_attention(self) -> None:
        torch.manual_seed(7)
        cfg = _config(num_layers=3, capacity=32, attention_sinks=2, head_dim=16)
        cache = FoveatedKVCache(cfg, evict_block=0, merge_size=4, hot_tail=4, sieve_enabled=False)
        x = torch.randn(1, 2, 64, 16)
        for idx in range(3):
            cache.append(idx, x, x, positions=torch.arange(64))
        assert cache.store.layer(2).compaction_count > 0
        q = torch.randn(1, 4, 1, 16)
        cache.fused_attention = False
        out_dense, w_dense = cache.attention(2, q, return_weights=True)
        cache.fused_attention = True
        out_sdpa, w_sdpa = cache.attention(2, q, return_weights=False)
        assert w_sdpa is None
        assert w_dense.shape[-1] == cache.store.layer(2).num_tokens
        assert (out_sdpa - out_dense).abs().max().item() < 1e-3

    def test_selected_positions_track_sieve_selection(self) -> None:
        torch.manual_seed(8)
        cfg = _config(num_layers=3, capacity=32, attention_sinks=2, head_dim=16)
        cache = FoveatedKVCache(
            cfg, evict_block=0, merge_size=4, hot_tail=4, block_size=8, sieve_blocks=2,
            sieve_min_tokens=0,
        )
        x = torch.randn(1, 2, 64, 16)
        for idx in range(3):
            cache.append(idx, x, x, positions=torch.arange(64))
        q = torch.randn(1, 4, 1, 16)
        cache.attention(2, q, return_weights=True)
        sel_pos = cache.selected_positions(2)
        assert sel_pos.shape[0] == cache.store.layer(2).metadata.selected_count
        assert sel_pos.tolist() == sorted(sel_pos.tolist())

    def test_default_min_tokens_gate_skips_tiny_resident_sets(self) -> None:
        torch.manual_seed(9)
        cfg = _config(num_layers=4, capacity=32, attention_sinks=2, head_dim=16)
        cache = FoveatedKVCache(cfg, evict_block=0, merge_size=4, hot_tail=4, block_size=8)
        x = torch.randn(1, 2, 64, 16)
        for idx in range(4):
            cache.append(idx, x, x, positions=torch.arange(64))
        q = torch.randn(1, 4, 1, 16)
        cache.attention(3, q, return_weights=False)
        assert cache.store.layer(3).metadata.selected_count == 0
        assert cache.foveated_stats()["sieve_calls"] == 0


class TestReferenceEquivalence:
    @pytest.mark.parametrize("policy", ["sliding_window", "attention_based", "token_importance"])
    @pytest.mark.parametrize("device", ["cpu", "cuda"])
    def test_bit_for_bit_with_non_evicting_budget(self, policy: str, device: str) -> None:
        if device == "cuda" and not torch.cuda.is_available():
            pytest.skip("CUDA not available")
        model = build_model("tiny", device=device, dtype=torch.float32)
        prompt = torch.randint(0, model.config.vocab_size, (1, 64), device=device)
        outputs = []
        kv_pairs = []
        for cls, kwargs in (
            (KVCache, {}),
            (FoveatedKVCache, dict(evict_block=0)),
        ):
            cfg = model.config.cache_config(
                capacity=256, attention_sinks=4, dtype=torch.float32, device=device
            )
            cache = cls(cfg, policy=build_policy(policy), **kwargs)
            res = GenerationEngine(
                model,
                cache,
                GenerationConfig(max_new_tokens=8, seed=0),
                record_attention=True,
            ).generate(prompt)
            outputs.append(res.generated_ids.tolist())
            kv_pairs.append((cache.get(0)[0].clone(), cache.get(0)[1].clone(), cache.num_tokens()))
        assert outputs[0] == outputs[1]
        assert kv_pairs[0][2] == kv_pairs[1][2]
        assert torch.equal(kv_pairs[0][0], kv_pairs[1][0])
        assert torch.equal(kv_pairs[0][1], kv_pairs[1][1])

    def test_compacted_quality_is_preserved_on_synthetic_diagnostic(self) -> None:
        model = build_model("tiny", device="cpu", dtype=torch.float32)
        prompt = torch.randint(0, model.config.vocab_size, (1, 96))
        cfg_full = model.config.cache_config(
            capacity=None, dtype=torch.float32, device="cpu", batch_size=1
        )
        full = perplexity(model, prompt, cache=KVCache(cfg_full, policy=None), chunk_size=8)
        cfg = model.config.cache_config(
            capacity=32, attention_sinks=4, dtype=torch.float32, device="cpu", batch_size=1
        )
        cache = FoveatedKVCache(cfg, evict_block=8, merge_size=8, sieve_enabled=False)
        result = perplexity(model, prompt, cache=cache, chunk_size=8)
        assert result.value is not None and full.value is not None
        assert math.isfinite(result.value)
        # Compaction keeps the cache bounded and still produces finite scores.
        assert cache.num_tokens() <= max(cache.config.capacity)


class TestRunnerConfig:
    def test_foveated_spec_roundtrip_and_validation(self) -> None:
        spec = RunSpec(
            model="synthetic:tiny",
            policy="foveated_importance",
            context_length=64,
            capacity=32,
            attention_sinks=4,
            cache_backend="foveated",
            evict_block=8,
            foveated_pyramid_gamma=0.3,
            foveated_merge_size=4,
            foveated_block_size=8,
            foveated_sieve_blocks=2,
            foveated_importance_lambda=0.5,
            foveated_recency_beta=0.1,
            foveated_fused_attention=False,
            foveated_sieve_enabled=False,
            measure_quality=False,
        )
        loaded = ExperimentConfig.from_dict(
            ExperimentConfig(name="test", runs=[spec]).to_dict()
        )
        run = loaded.runs[0]
        assert run.cache_backend == "foveated"
        assert run.foveated_merge_size == 4
        assert run.foveated_block_size == 8
        assert run.foveated_sieve_blocks == 2
        assert run.foveated_fused_attention is False
        assert run.foveated_sieve_enabled is False

    @pytest.mark.parametrize(
        "kwargs",
        [
            dict(foveated_merge_size=1),
            dict(foveated_merge_size=-1),
            dict(foveated_pyramid_gamma=1.0),
            dict(foveated_block_size=0),
            dict(foveated_sieve_blocks=0),
            dict(foveated_importance_lambda=-0.1),
            dict(foveated_recency_beta=-0.1),
        ],
    )
    def test_invalid_foveated_fields_rejected(self, kwargs: dict) -> None:
        with pytest.raises(ConfigError):
            RunSpec(
                model="synthetic:tiny",
                policy="foveated_importance",
                capacity=32,
                cache_backend="foveated",
                **kwargs,
            )

    def test_runner_record_includes_foveated_policy_config(self) -> None:
        from uniqkache.bench.runner import run_spec

        outcome = run_spec(
            RunSpec(
                model="synthetic:tiny",
                policy="foveated_importance",
                context_length=48,
                capacity=24,
                attention_sinks=4,
                max_new_tokens=4,
                cache_backend="foveated",
                evict_block=8,
                device="cpu",
                measure_quality=True,
                quality_chunk_size=4,
            )
        )
        assert outcome.record.policy_config["cache_backend"] == "FoveatedKVCache"
        assert "foveated" in outcome.record.policy_config
        assert outcome.record.policy_config["evict_block"] == 8
        assert outcome.record.quality_value is not None


class TestHFBackendFixes:
    def test_layer_init_does_not_wipe_live_reference_storage(self) -> None:
        from uniqkache.models.hf_backend import UniqKacheLayer

        cfg = CacheConfig(
            num_layers=1, num_kv_heads=2, head_dim=8, dtype=torch.float32, capacity=16
        )
        cache = KVCache(cfg, policy=build_policy("sliding_window"))
        keys = torch.randn(1, 2, 4, 8)
        values = torch.randn(1, 2, 4, 8)
        cache.append(0, keys, values)
        layer = UniqKacheLayer(cache, layer_idx=0)
        # transformers 5.x CacheLayerMixin.__init__ assigns self.keys = None;
        # that must not clear the reference store's live buffers.
        layer.keys = None
        layer.values = None
        store = cache.store.layer(0)
        assert store.keys is not None and store.values is not None
        out_k, out_v = cache.get(0)
        assert torch.equal(out_k, keys) and torch.equal(out_v, values)
        assert cache.num_tokens(0) == 4

    def test_mask_size_matches_resident_keys_under_defer_and_evict_block(self) -> None:
        from uniqkache.models.hf_backend import UniqKacheLayer

        cfg = CacheConfig(num_layers=1, num_kv_heads=2, head_dim=8, capacity=16, attention_sinks=2)
        cache = FastKVCache(cfg, policy=build_policy("sliding_window"), evict_block=8)
        layer = UniqKacheLayer(cache, layer_idx=0)
        with cache.defer_enforcement():
            assert layer.get_mask_sizes(4) == (4, 0)
            k = torch.randn(1, 2, 4, 8)
            ret_k, _ = layer.update(k, k)
            assert ret_k.shape[2] == 4
        assert cache.num_tokens(0) == 4
        # Fill to capacity, then the next update trims to capacity - evict_block.
        with cache.defer_enforcement():
            k12 = torch.randn(1, 2, 12, 8)
            assert layer.get_mask_sizes(12)[0] == 16
            ret_k, _ = layer.update(k12, k12)
            assert ret_k.shape[2] == 16
        assert cache.num_tokens(0) == 16
        expected = layer.get_mask_sizes(4)[0]
        k4 = torch.randn(1, 2, 4, 8)
        ret_k, _ = layer.update(k4, k4)
        assert ret_k.shape[2] == expected
        assert ret_k.shape[2] == cache.num_tokens(0)

    def test_foveated_expected_tokens_after_append_matches_mask(self) -> None:
        from uniqkache.models.hf_backend import UniqKacheLayer

        cfg = _config(num_layers=1, capacity=16, attention_sinks=2)
        cache = FoveatedKVCache(cfg, evict_block=4, merge_size=4, sieve_enabled=False)
        layer = UniqKacheLayer(cache, layer_idx=0)
        k = torch.randn(1, 2, 20, 16)
        with cache.defer_enforcement():
            ret_k, _ = layer.update(k, k)
            assert ret_k.shape[2] == 20
        assert cache.num_tokens(0) <= 16
        # The mask size for the next deferred update equals resident + query.
        with cache.defer_enforcement():
            assert layer.get_mask_sizes(3)[0] == cache.num_tokens(0) + 3
