"""Regression tests for issues #102, #103 and #119 (research integrity).

#102: controller/post-hoc actions must be traced deterministically, and quality
      must be measured on the ACTUAL transformed cache (never a fresh untouched
      reference cache), with distinct online and exact-replay modes.
#103: physical byte accounting must include peak allocated HBM and temporary
      dequantisation scratch.
#119: AdaptivePolicy's pressure interpolation must engage in real eviction.
"""

from __future__ import annotations

import json

import pytest
import torch

from uniqkache.bench.config import RunSpec
from uniqkache.bench.runner import run_spec
from uniqkache.cache.kv_cache import KVCache
from uniqkache.cache.types import CacheConfig
from uniqkache.controllers.types import ActionKind, Constraints, Decision, Objective
from uniqkache.metrics.cache_trace import (
    CacheActionTrace,
    attach_action_trace,
    replay_trace,
    token_prefix_hash,
)
from uniqkache.metrics.quality import evaluate_actual_path, perplexity, random_token_ids
from uniqkache.metrics.record import validate_record
from uniqkache.models.synthetic import build_model
from uniqkache.policies import AdaptivePolicy, build_policy
from uniqkache.runtime.generation import GenerationConfig, GenerationEngine


def _tiny_model():
    return build_model("tiny", device="cpu", dtype=torch.float32)


def _prompt(model):
    return random_token_ids(model.config.vocab_size, 32, seed=0)


def _integrity_problems(record):
    """Ignore environment caveats that are constant across all runs here."""
    return [
        p
        for p in validate_record(record)
        if not p.startswith("working tree was dirty")
        and not p.startswith("quality was measured on a randomly-initialised model")
    ]


class TestNoActionEquivalence:
    def test_full_cache_has_empty_trace_and_matches_untouched_reference(self):
        model = _tiny_model()
        prompt = _prompt(model)
        cfg = model.config.cache_config(capacity=None, dtype=torch.float32, device="cpu")
        ref = perplexity(model, prompt, cache=KVCache(cfg, policy=None), chunk_size=4)

        outcome = run_spec(
            RunSpec(
                model="synthetic:tiny",
                policy="full_cache",
                context_length=32,
                max_new_tokens=3,
                measure_quality=True,
                quality_chunk_size=4,
                device="cpu",
            )
        )
        record = outcome.record
        assert record.cache_action_trace["actions"] == []
        assert record.cache_action_trace_sha256 == record.cache_action_trace["sha256"]
        assert record.quality_eval_mode == "no_action_equivalence"
        assert record.quality_value == pytest.approx(ref.value)
        assert _integrity_problems(record) == []


class TestDestructiveEvictionQuality:
    def test_bounded_eviction_trace_and_detectable_quality_loss(self):
        outcome = run_spec(
            RunSpec(
                model="synthetic:tiny",
                policy="sliding_window",
                context_length=32,
                capacity=1,
                attention_sinks=0,
                max_new_tokens=3,
                measure_quality=True,
                quality_chunk_size=1,
                device="cpu",
            )
        )
        record = outcome.record
        actions = record.cache_action_trace["actions"]
        assert actions, "bounded eviction must appear in the cache-action trace"
        assert any(a["action"] in {"evict", "enforce_capacity"} and a["result"] == "applied" for a in actions)
        assert record.quality_eval_mode.startswith("teacher_forced_perplexity_online")
        assert record.quality_details.get("replay_verified") is True
        assert record.quality_reference is not None and record.quality_value is not None
        # The quality number is no longer the untouched reference cache's value.
        assert record.quality_value != record.quality_reference
        assert _integrity_problems(record) == []

    def test_destructive_eviction_loss_is_detected_on_diagnostic_model(self):
        """A cache whose first token carries the answer must show real PPL loss.

        On randomly-initialised synthetic weights, eviction can *improve*
        perplexity by removing long-range noise, so a fixed diagnostic model
        with a causal dependency on position 0 isolates the integrity claim:
        measuring the actual evicted cache must detect the loss.
        """

        class _PositionZeroModel(torch.nn.Module):
            weights_are_random = False

            def __init__(self, vocab_size: int = 8):
                super().__init__()
                self._vocab = vocab_size

            def forward(self, input_ids, cache=None, *, start_pos=0, return_attention=False):
                b, t = input_ids.shape
                keys = torch.ones((b, 1, t, 1), dtype=torch.float32, device=input_ids.device)
                pos = torch.arange(start_pos, start_pos + t, device=input_ids.device)
                # Only position 0 carries the predictive value signal.
                vals = (pos == 0).to(torch.float32).reshape(1, 1, t, 1).expand(b, 1, t, 1)
                if cache is not None:
                    cache.append(0, keys, vals, positions=pos)
                    _, values = cache.get(0)
                    key_pos = cache.store.layer(0).metadata.positions
                else:
                    values, key_pos = vals, pos
                qpos = pos.reshape(t, 1)
                kpos = key_pos.reshape(1, -1)
                causal = kpos <= qpos
                hit = (kpos == 0) & causal
                k = int(key_pos.numel())
                scores = torch.where(hit, 0.0, -1e4).reshape(1, 1, t, k).expand(b, 1, t, k)
                weights = torch.softmax(scores, dim=-1)
                signal = (weights * values.squeeze(-1).unsqueeze(2)).sum(dim=-1).reshape(b, t)
                # Constant next token (1) so chunked teacher forcing is exact.
                logits = torch.zeros(
                    (b, t, self._vocab), dtype=torch.float32, device=input_ids.device
                )
                logits[..., 1] = 50.0 * signal
                return logits, (weights if return_attention else None)

        model = _PositionZeroModel()
        prompt = torch.ones((1, 32), dtype=torch.long)
        cfg = CacheConfig(
            num_layers=1,
            num_kv_heads=1,
            head_dim=1,
            dtype=torch.float32,
            capacity=None,
            attention_sinks=0,
            device="cpu",
        )
        full = perplexity(model, prompt, cache=KVCache(cfg, policy=None), chunk_size=1)
        bounded_cfg = cfg.with_capacity(8)
        trace = CacheActionTrace()
        evicted = KVCache(bounded_cfg, policy=build_policy("sliding_window"))
        result = perplexity(
            model, prompt, cache=evicted, chunk_size=1, action_trace=trace
        )
        assert full.value is not None and result.value is not None
        assert result.value > full.value * 2.0, (
            f"destructive eviction not detected: {result.value} vs {full.value}"
        )
        assert any(a.result == "applied" for a in trace.actions)
        assert result.details["quality_eval_mode"] == "teacher_forced_perplexity"


class TestActualInt8Cache:
    def test_direct_actual_state_quality_evaluates_compressed_cache(self):
        from uniqkache.cache.stream_quant import StreamingQuantKVCache

        torch.manual_seed(0)
        model = _tiny_model()
        prompt = _prompt(model)
        continuation = torch.randint(
            0, model.config.vocab_size, (1, 16), dtype=torch.long
        )
        cfg = model.config.cache_config(capacity=None, dtype=torch.float32, device="cpu")
        compressed = StreamingQuantKVCache(cfg, policy=None, block_size=8, residual=8)
        with torch.no_grad():
            model.forward(prompt, cache=compressed, start_pos=0)
        after = compressed.stats().payload_bytes
        assert after < cfg.bytes_for_tokens(compressed.num_tokens(0))

        # reset_cache=False keeps the online INT8 state and prices it on the
        # continuation tokens (no future-token leakage).
        result = perplexity(
            model, continuation, cache=compressed, chunk_size=4, reset_cache=False
        )
        assert result.details["quality_eval_mode"] == "teacher_forced_perplexity_actual_state"
        assert compressed.stats().payload_bytes < cfg.bytes_for_tokens(compressed.num_tokens(0))

    def test_runner_compressor_action_is_traced_and_replay_verified(self):
        outcome = run_spec(
            RunSpec(
                model="synthetic:tiny",
                policy="full_cache",
                context_length=24,
                max_new_tokens=3,
                compressor="int8",
                measure_quality=True,
                quality_chunk_size=4,
                device="cpu",
            )
        )
        record = outcome.record
        actions = record.cache_action_trace["actions"]
        assert any(a["action"] == "compress" and a["result"] == "applied" for a in actions)
        assert record.cache_action_trace_sha256 == record.cache_action_trace["sha256"]
        assert record.quality_value is not None
        assert _integrity_problems(record) == []


class TestDeterministicTraceAndReplay:
    def test_serialization_is_deterministic_and_timestamp_free(self):
        model = _tiny_model()
        prompt = _prompt(model)
        cfg = model.config.cache_config(capacity=16, dtype=torch.float32, device="cpu")
        cache = KVCache(cfg, policy=build_policy("sliding_window"))
        trace = CacheActionTrace()
        attach_action_trace(cache, trace)
        trace.set_prefix(0, prompt)
        cache.append(0, torch.randn(1, 2, 20, 32), torch.randn(1, 2, 20, 32))
        cache.set_capacity(8)
        cache.compress(method="int8")

        d1 = json.dumps(trace.to_dict(), sort_keys=True)
        d2 = json.dumps(trace.to_dict(), sort_keys=True)
        assert d1 == d2
        assert "timestamp" not in d1.lower()
        assert trace.sha256() == trace.to_dict()["sha256"]
        assert any(a.result == "applied" for a in trace.actions)

    def test_replay_verifies_identical_prefix_and_refuses_changed_prefix(self):
        model = _tiny_model()
        prompt = _prompt(model)
        cfg = model.config.cache_config(capacity=None, dtype=torch.float32, device="cpu")
        cache = KVCache(cfg, policy=None)
        trace = CacheActionTrace()
        attach_action_trace(cache, trace)
        trace.set_prefix(int(cache.step), prompt)
        cache.compress(method="int8")

        fresh = KVCache(cfg, policy=None)
        report = replay_trace(
            fresh, trace, token_prefix_hashes={int(cache.step): token_prefix_hash(prompt)}
        )
        assert report.verified and report.replayed == 1
        assert report.replay_trace.boundary_signature() == trace.boundary_signature()

        wrong = prompt.clone()
        wrong[0, -1] = (wrong[0, -1] + 1) % model.config.vocab_size
        refused = replay_trace(
            KVCache(cfg, policy=None),
            trace,
            token_prefix_hashes={int(cache.step): token_prefix_hash(wrong)},
        )
        assert not refused.verified
        assert "prefix mismatch" in refused.reason

    def test_evaluate_actual_path_verifies_controller_action_boundaries(self):
        model = _tiny_model()
        prompt = _prompt(model)
        cfg = model.config.cache_config(capacity=16, dtype=torch.float32, device="cpu")
        cache = KVCache(cfg, policy=build_policy("sliding_window"))
        trace = CacheActionTrace()
        engine = GenerationEngine(
            model,
            cache,
            GenerationConfig(max_new_tokens=4, seed=0),
            record_attention=True,
            trace=trace,
        )
        generated = engine.generate(prompt)
        trace = getattr(cache, "action_trace", trace)
        assert len(trace.actions) > 0

        replay_cache = KVCache(cfg, policy=build_policy("sliding_window"))
        result, report = evaluate_actual_path(
            model,
            generated.realized_token_ids,
            replay_cache,
            trace,
            chunk_sizes=generated.chunk_sizes,
            device="cpu",
        )
        assert report.verified, report.reason
        assert result.value is not None and result.details["replay_verified"] is True


class TestRejectedControllerActions:
    def test_infeasible_decision_is_recorded_as_rejected(self):
        class _RecomputeOnlyController:
            name = "recompute_only"
            constraints = Constraints(objective=Objective.MAX_QUALITY_SUBJECT_TO)

            def __init__(self):
                self.trace: list[Decision] = []

            def decide(self, state):
                decision = Decision(
                    kind=ActionKind.RECOMPUTE,
                    layer_idx=0,
                    reason="infeasible recompute probe",
                )
                self.trace.append(decision)
                return decision

            def apply(self, cache, decision, **kwargs):
                raise RuntimeError("recompute_fn not supplied")

        model = _tiny_model()
        prompt = _prompt(model)
        cfg = model.config.cache_config(capacity=None, dtype=torch.float32, device="cpu")
        cache = KVCache(cfg, policy=None)
        trace = CacheActionTrace()
        engine = GenerationEngine(
            model,
            cache,
            GenerationConfig(max_new_tokens=3, seed=0),
            controller=_RecomputeOnlyController(),
            trace=trace,
        )
        result = engine.generate(prompt)
        assert result.generated_tokens == 3
        actions = trace.actions
        assert actions and all(a.result == "rejected" for a in actions)
        assert all("recompute_fn" in a.detail for a in actions)
        # Replay records rejections without executing them.
        report = replay_trace(
            KVCache(cfg, policy=None),
            trace,
            token_prefix_hashes=dict(trace.token_prefix_hashes),
        )
        assert report.verified, report.reason


class TestCausalBoundaries:
    def test_online_prefix_hashes_never_include_future_tokens(self):
        model = _tiny_model()
        prompt = _prompt(model)
        cfg = model.config.cache_config(capacity=16, dtype=torch.float32, device="cpu")
        cache = KVCache(cfg, policy=build_policy("sliding_window"))
        trace = CacheActionTrace()
        controller = __import__(
            "uniqkache.controllers.adaptive", fromlist=["AdaptiveController"]
        ).AdaptiveController(Constraints(memory_budget_bytes=1))
        result = perplexity(
            model,
            prompt,
            cache=cache,
            chunk_size=4,
            action_trace=trace,
            controller=controller,
        )
        assert result.details["quality_eval_mode"] == "teacher_forced_perplexity_online_controller"
        # Prefix hashes are keyed by causal step; each action's prefix hash must
        # equal the hash of some strict causal prefix of prompt, never a future
        # token beyond that step's processed chunk.
        candidate_hashes = {
            token_prefix_hash(prompt[:, :end]) for end in range(1, prompt.shape[1] + 1)
        }
        for action in trace.actions:
            assert action.token_prefix_hash in candidate_hashes
            if action.step < 7:
                assert action.token_prefix_hash != token_prefix_hash(prompt)
        assert len(controller.trace) > 0


class TestPhysicalAccounting:
    def test_cpu_physical_fields_are_none_not_zero(self):
        cfg = CacheConfig(num_layers=2, num_kv_heads=1, head_dim=8, device="cpu")
        cache = KVCache(cfg, policy=None)
        stats = cache.stats()
        assert stats.physical_allocated_bytes is None
        assert stats.peak_allocated_bytes is None
        assert stats.dequant_scratch_bytes is None

    def test_cuda_traces_physical_hbm_and_scratch_around_int8(self):
        if not torch.cuda.is_available():
            pytest.skip("CUDA unavailable")
        model = build_model("tiny", device="cuda", dtype=torch.float32)
        prompt = _prompt(model).to("cuda")
        cfg = model.config.cache_config(capacity=None, dtype=torch.float32, device="cuda")
        cache = KVCache(cfg, policy=None)
        trace = CacheActionTrace()
        attach_action_trace(cache, trace)
        trace.set_prefix(0, prompt)
        with torch.no_grad():
            model.forward(prompt, cache=cache, start_pos=0)
        cache.compress(method="int8")
        stats = cache.stats()
        action = trace.actions[-1]
        assert action.action == "compress" and action.result == "applied"
        assert action.physical_bytes_before is not None and action.physical_bytes_before > 0
        assert action.physical_bytes_after is not None and action.physical_bytes_after > 0
        assert action.peak_scratch_bytes is not None and action.peak_scratch_bytes >= 0
        assert stats.peak_allocated_bytes is not None
        assert stats.peak_allocated_bytes >= stats.payload_bytes
        assert stats.dequant_scratch_bytes is not None


class TestIssue119AdaptivePressure:
    def test_real_eviction_interpolates_pressure_below_one(self):
        policy = AdaptivePolicy(
            recency_weight_at_low_pressure=0.0,
            recency_weight_at_high_pressure=1.0,
            pressure_floor=0.5,
            pressure_ceiling=1.0,
            min_free_fraction=0.0,
        )
        cfg = CacheConfig(
            num_layers=1,
            num_kv_heads=2,
            head_dim=8,
            dtype=torch.float32,
            capacity=32,
            attention_sinks=2,
        )
        cache = KVCache(cfg, policy=policy)
        cache.append(0, torch.randn(1, 2, 33, 8), torch.randn(1, 2, 33, 8))
        assert cache.num_tokens(0) <= 32
        realised = policy.last_realised_weights
        assert 0.5 < realised["memory_pressure"] < 1.0
        assert 0.0 < realised["recency"] < 1.0
        assert realised["attention"] + realised["recency"] == pytest.approx(1.0)

    def test_fast_cache_eviction_headroom_raises_pressure_toward_one(self):
        from uniqkache.cache.fast_cache import FastKVCache

        policy = AdaptivePolicy(
            recency_weight_at_low_pressure=0.0,
            recency_weight_at_high_pressure=1.0,
            pressure_floor=0.5,
            pressure_ceiling=1.0,
            min_free_fraction=0.0,
        )
        cfg = CacheConfig(
            num_layers=1,
            num_kv_heads=2,
            head_dim=8,
            dtype=torch.float32,
            capacity=32,
            attention_sinks=2,
        )
        cache = FastKVCache(cfg, policy=policy, evict_block=8)
        cache.append(0, torch.randn(1, 2, 40, 8), torch.randn(1, 2, 40, 8))
        p_big_headroom = policy.last_realised_weights["memory_pressure"]
        assert 0.5 < p_big_headroom < 1.0
        # Shrinking the eviction headroom at the same occupancy raises pressure
        # monotonically (issue #119): 8 -> 4 -> 0.
        for headroom in (4, 0):
            tight = FastKVCache(cfg, policy=policy, evict_block=headroom)
            tight.append(0, torch.randn(1, 2, 40, 8), torch.randn(1, 2, 40, 8))
            p = policy.last_realised_weights["memory_pressure"]
            assert p > p_big_headroom or (
                headroom == 0 and p == 1.0 and p_big_headroom < 1.0
            )
            p_big_headroom = min(p_big_headroom, p)
