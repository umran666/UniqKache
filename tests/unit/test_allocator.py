"""Tests for the Joint Block-Action Allocator (M3)."""

from __future__ import annotations

import pytest
import torch

from uniqkache.allocator import (
    AllocationPlan,
    BlockAction,
    BlockActionExecutor,
    BlockRecord,
    CalibratedSensitivityEstimator,
    EVICT_ACTION,
    HardwareBudget,
    HardwareCostModel,
    InfeasibleAllocationError,
    JointBlockActionAllocator,
    KEEP_FP16_GPU,
    KEEP_INT8_GPU,
    Precision,
    QualityBudget,
    Recovery,
    Residency,
    Retention,
    UncalibratedActionError,
    UnsupportedActionError,
)
from uniqkache.cache.block_cache import BlockActionKVCache
from uniqkache.cache.kv_cache import KVCache
from uniqkache.cache.types import CacheConfig
from uniqkache.controllers.joint_allocator import JointAllocatorController
from uniqkache.models.synthetic import build_model
from uniqkache.runtime.generation import GenerationConfig, GenerationEngine


def _cost_model() -> HardwareCostModel:
    return HardwareCostModel().calibrate_from(
        gpu_bandwidth_bps=1e9,
        launch_overhead_ms=0.01,
        host_bandwidth_bps=None,
        recompute_ms_per_token=None,
        int4_bandwidth_bps=None,
    )


def _records(n: int = 8, *, bytes_per: int = 4096) -> list[BlockRecord]:
    return [
        BlockRecord(
            layer_idx=i // 4,
            block_idx=i % 4,
            start_pos=i * 8,
            end_pos=i * 8 + 7,
            token_count=8,
            weight_bytes_fp16=bytes_per,
            attn_mass_ema=0.1 + 0.1 * (i % 5),
            output_sensitivity=0.05 + 0.02 * (i % 4),
            k_norm_ema=1.0 + 0.1 * i,
            v_norm_ema=1.2 + 0.1 * i,
            q_ema=0.5,
        )
        for i in range(n)
    ]


def _block_cache(
    *,
    num_layers: int = 1,
    num_kv_heads: int = 2,
    head_dim: int = 8,
    block_size: int = 4,
    hot_tail: int = 4,
    attention_sinks: int = 4,
    num_tokens: int = 12,
    default_action: BlockAction = KEEP_FP16_GPU,
) -> BlockActionKVCache:
    cfg = CacheConfig(
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        dtype=torch.float32,
        device="cpu",
        capacity=None,
        attention_sinks=attention_sinks,
        batch_size=1,
    )
    cache = BlockActionKVCache(
        cfg,
        block_size=block_size,
        hot_tail=hot_tail,
        default_action=default_action,
    )
    if num_tokens:
        x = torch.randn(1, num_kv_heads, num_tokens, head_dim)
        for layer_idx in range(num_layers):
            cache.append(layer_idx, x, x, positions=torch.arange(num_tokens))
    return cache


class TestActionTypes:
    def test_evict_implies_fp16_gpu(self):
        with pytest.raises(ValueError, match="EVICT implies FP16/GPU"):
            BlockAction(Retention.EVICT, Precision.INT8, Residency.GPU, Recovery.DIRECT)
        with pytest.raises(ValueError, match="EVICT implies FP16/GPU"):
            BlockAction(Retention.EVICT, Precision.FP16, Residency.HOST, Recovery.DIRECT)
        with pytest.raises(ValueError, match="EVICT implies DIRECT"):
            BlockAction(Retention.EVICT, Precision.FP16, Residency.GPU, Recovery.RECOMPUTE)
        assert EVICT_ACTION.precision is Precision.FP16
        assert EVICT_ACTION.residency is Residency.GPU


class TestDeterministicPlanning:
    def test_identical_inputs_produce_identical_plan(self):
        records = _records(8, bytes_per=4096)
        hardware = HardwareBudget(hbm_bytes=16384, host_bytes=0)
        quality = QualityBudget(delta_max=3.0, latency_max_ms=10.0)
        cost = _cost_model()
        p1 = JointBlockActionAllocator().plan(records, quality, hardware, cost)
        p2 = JointBlockActionAllocator().plan(records, quality, hardware, cost)
        assert p1.to_dict() == p2.to_dict()
        assert p1.gpu_bytes <= hardware.hbm_bytes
        assert p1.ucb_quality <= quality.delta_max

    def test_hbm_and_ucb_budgets_respected_or_infeasible(self):
        # bytes_per=1536: fp16 needs 8*1536=12288B (over budget), int8 needs
        # 8*768=6144B (fits), so the allocator must compress to respect HBM.
        records = _records(8, bytes_per=1536)
        cost = _cost_model()
        planner = JointBlockActionAllocator()
        tight_hbm = HardwareBudget(hbm_bytes=8192, host_bytes=0)
        plan = planner.plan(records, QualityBudget(delta_max=4.0), tight_hbm, cost)
        assert plan.gpu_bytes <= tight_hbm.hbm_bytes
        assert plan.ucb_quality <= 4.0
        # Impossible: zero HBM and zero quality distortion.
        with pytest.raises(InfeasibleAllocationError):
            planner.plan(
                records,
                QualityBudget(delta_max=0.0),
                HardwareBudget(hbm_bytes=0, host_bytes=0),
                cost,
            )

    def test_uncalibrated_cost_model_raises(self):
        with pytest.raises(UncalibratedActionError):
            JointBlockActionAllocator().plan(
                _records(2),
                QualityBudget(delta_max=1.0),
                HardwareBudget(100000, 0),
                HardwareCostModel(),
            )

    def test_explain_reports_binding_constraints(self):
        records = _records(8, bytes_per=4096)
        cost = _cost_model()
        allocator = JointBlockActionAllocator()
        plan = allocator.plan(
            records,
            QualityBudget(delta_max=1.5),
            HardwareBudget(hbm_bytes=16384, host_bytes=0),
            cost,
        )
        info = allocator.explain(plan)
        assert info["binding_constraints"]
        assert "quality" in info["binding_constraints"] or "hbm" in info["binding_constraints"]
        assert "binding_constraints" in info and "rejected_alternatives" in info


class TestConformalCalibration:
    def test_conformal_coverage_at_least_95_percent(self):
        torch.manual_seed(7)
        residuals = torch.randn(2000)
        cal, val = residuals[:1600], residuals[1600:]
        estimator = CalibratedSensitivityEstimator()
        q = estimator.calibrate_conformal(cal, alpha=0.05)
        coverage = float((val.abs() <= q).float().mean().item())
        assert coverage >= 0.95
        x = torch.randn(200, 3)
        y = 0.3 * x[:, 0] + 0.1 * x[:, 1] + 0.02 * torch.randn(200)
        mu, sigma = estimator.fit(x, y)
        assert sigma > 0 and abs(mu) < 1.0
        assert estimator.predict(x).shape == (200,)

    def test_aatc_distortion_and_retrieval_risk(self):
        attn = torch.tensor([[[[0.7, 0.3]]]], dtype=torch.float32)
        v_out = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]], dtype=torch.float32)
        o = torch.tensor([[[[0.7, 0.3]]]], dtype=torch.float32)
        w_o = torch.eye(2, dtype=torch.float32)
        d8 = CalibratedSensitivityEstimator.estimate_distortion_attn(
            attn, v_out, o, w_o, 1.0, 1.0, 8, 8
        )
        d4 = CalibratedSensitivityEstimator.estimate_distortion_attn(
            attn, v_out, o, w_o, 1.0, 1.0, 4, 4
        )
        assert d8 >= 0.0 and d4 > d8
        assert CalibratedSensitivityEstimator.retrieval_risk(0.8, 0.5) > CalibratedSensitivityEstimator.retrieval_risk(0.1, 0.5)


class TestBlockCacheAndExecutor:
    def test_sink_and_hot_protection_and_supported_actions(self):
        cache = _block_cache(num_tokens=12, block_size=4, hot_tail=4, attention_sinks=4)
        recs = cache.blocks(0)
        assert len(recs) >= 3
        assert recs[0].is_sink
        assert recs[-1].is_hot
        cost = _cost_model()
        executor = BlockActionExecutor(
            hardware_budget=HardwareBudget(100000, 0),
            quality_budget=QualityBudget(delta_max=4.0),
        )
        bad_plan = AllocationPlan(actions={(0, 0): EVICT_ACTION, (0, 2): EVICT_ACTION})
        with pytest.raises(Exception):
            executor.validate(bad_plan, cache)
        # Middle block can be evicted; sink/hot stay FP16/GPU.
        good = AllocationPlan(actions={(0, 1): EVICT_ACTION}, plan_epoch=1)
        assert executor.validate(good, cache)
        assert executor.apply(good, cache) == 1
        assert cache.allocator_stats()["evictions"] == 1
        assert cache.allocator_stats()["actions"]["keep:fp16"] >= 2
        del cost

    def test_int8_action_does_not_silently_expand_to_fp16(self):
        cache = _block_cache(num_tokens=12, block_size=4, hot_tail=4, attention_sinks=4,
                             default_action=KEEP_INT8_GPU)
        recs = cache.blocks(0)
        int8_block = [r for r in recs if not r.is_sink and not r.is_hot][0]
        assert cache.apply_plan(AllocationPlan(actions={(0, int8_block.block_idx): KEEP_INT8_GPU})) >= 0
        layer = cache.store.layer(0)
        assert layer.blocks_[int8_block.block_idx].is_int8
        before = layer.gpu_bytes()
        # Reading attention dequantises on demand without mutating block storage.
        q = torch.randn(1, 2, 1, 8)
        cache.attention(0, q, return_weights=False)
        assert layer.blocks_[int8_block.block_idx].is_int8
        assert layer.gpu_bytes() == before

    def test_unsupported_actions_rejected_explicitly(self):
        cache = _block_cache(num_tokens=12, block_size=4, hot_tail=4, attention_sinks=4)
        unsupported = [
            BlockAction(Retention.KEEP, Precision.FP16, Residency.HOST, Recovery.DIRECT),
            BlockAction(Retention.KEEP, Precision.INT4, Residency.GPU, Recovery.DIRECT),
            BlockAction(Retention.KEEP, Precision.FP16, Residency.GPU, Recovery.RECOMPUTE),
            BlockAction(Retention.MERGE, Precision.FP16, Residency.GPU, Recovery.DIRECT),
        ]
        executor = BlockActionExecutor()
        for action in unsupported:
            plan = AllocationPlan(actions={(0, 1): action})
            with pytest.raises(UnsupportedActionError):
                executor.validate(plan, cache)

    def test_feedback_updates_mu_sigma_and_conformal_quantile(self):
        cache = _block_cache(num_tokens=12, block_size=4, hot_tail=4, attention_sinks=4)
        estimator = CalibratedSensitivityEstimator()
        executor = BlockActionExecutor(estimator=estimator)
        plan = AllocationPlan(actions={(0, 1): KEEP_INT8_GPU}, plan_epoch=1)
        executor.apply(plan, cache)
        fb = executor.observe(
            plan,
            cache,
            {"observed_delta": 0.4, "observed_ms": 0.02},
        )
        assert fb.mu_after > fb.mu_before
        assert fb.sigma_after > fb.sigma_before
        assert fb.conformal_quantile > 0
        assert cache.allocator_stats()["feedback_count"] == 1
        assert cache.blocks(0)[1].mu_quality > 0


class TestControllerBridgeAndNoRegression:
    def test_controller_bridge_produces_decision(self):
        cache = _block_cache(num_tokens=12, block_size=4, hot_tail=4, attention_sinks=4)
        cost = _cost_model()
        planner = JointBlockActionAllocator()
        controller = JointAllocatorController(
            planner,
            cost,
            HardwareBudget(hbm_bytes=100000, host_bytes=0),
            QualityBudget(delta_max=4.0),
        )
        decision = controller.plan_and_decide(cache)
        assert decision.reason and "joint block-action plan" in decision.reason
        assert controller.last_plan is not None
        assert decision.to_dict()["kind"] in {"retain", "compress", "evict"}

    def test_no_regression_when_allocator_disabled(self):
        model = build_model("tiny", device="cpu", dtype=torch.float32)
        prompt = torch.randint(0, model.config.vocab_size, (1, 32))
        cfg = model.config.cache_config(capacity=None, attention_sinks=0, dtype=torch.float32, device="cpu")
        ref = KVCache(cfg, policy=None)
        block = BlockActionKVCache(cfg, policy=None, block_size=8, hot_tail=8, attention_sinks=0)
        outputs = []
        for cache in (ref, block):
            res = GenerationEngine(
                model, cache, GenerationConfig(max_new_tokens=6, seed=0), record_attention=True
            ).generate(prompt)
            outputs.append(res.generated_ids.tolist())
        assert outputs[0] == outputs[1]
        assert block.allocator_stats()["blocks"] > 0
