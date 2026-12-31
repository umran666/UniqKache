"""The benchmark runner.

Ties together a model, a cache policy, a workload and the measurement layer, and
emits one :class:`~uniqkache.metrics.record.BenchmarkRecord` per run.

Two invariants this module maintains
------------------------------------
**A run is reproducible from its spec.** Everything that could change a number —
seed, precision, device, context length, capacity, sink count, chunk size, model
revision, git commit — is either in the spec or captured in the record. Nothing
that affects the result is left implicit.

**Quality is measured alongside performance.** When ``measure_quality`` is set,
each run also evaluates perplexity through a cache configured identically to the
generation cache. A run whose performance improves while its quality collapses
is visible in a single record rather than requiring a reader to join two tables.
"""

from __future__ import annotations

import json
import math
import time
import uuid
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import torch

from uniqkache.bench.config import ExperimentConfig, RunSpec
from uniqkache.cache.kv_cache import KVCache
from uniqkache.cache.types import CacheConfig
from uniqkache.controllers import ActionKind, AdaptiveController, Constraints
from uniqkache.metrics.cache_trace import CacheActionTrace, token_prefix_hash
from uniqkache.metrics.latency import LatencyStats
from uniqkache.metrics.quality import (
    QualityResult,
    evaluate_actual_path,
    needle_retrieval,
    perplexity,
    random_token_ids,
)
from uniqkache.metrics.record import (
    SCHEMA_VERSION,
    BenchmarkRecord,
    MetricAggregate,
    git_commit,
    git_is_dirty,
    validate_record,
)
from uniqkache.models.synthetic import build_model, get_preset
from uniqkache.offload.tiers import TierManager
from uniqkache.policies import build_policy
from uniqkache.prefetch.registry import build_prefetch_policy
from uniqkache.runtime.generation import GenerationConfig, GenerationEngine, GenerationResult
from uniqkache.runtime.pressure import MemoryPressureMonitor
from uniqkache.utils.device import describe_hardware, resolve_device
from uniqkache.utils.errors import BackendError, ConfigError, UniqKacheError
from uniqkache.utils.logging import get_logger
from uniqkache.utils.seed import set_seed

_log = get_logger(__name__)

PRECISION_DTYPES: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "fp32": torch.float32,
    "float16": torch.float16,
    "fp16": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
}


def resolve_dtype(precision: str) -> torch.dtype:
    """Map a precision label to a torch dtype."""
    if precision not in PRECISION_DTYPES:
        raise ConfigError(
            f"unknown precision {precision!r}. Supported: {', '.join(sorted(PRECISION_DTYPES))}"
        )
    return PRECISION_DTYPES[precision]


@dataclass
class RunOutcome:
    """Everything one run produced."""

    record: BenchmarkRecord
    generation: GenerationResult | None
    quality: QualityResult | None
    problems: list[str]
    spec: RunSpec | None = None

    @property
    def ok(self) -> bool:
        return not self.problems


@dataclass
class _BuiltModel:
    """A model plus the metadata needed to describe it in a record."""

    model: Any
    identifier: str
    revision: str | None
    num_parameters: int
    weights_are_random: bool
    vocab_size: int
    tokenizer: str | None
    config: dict[str, Any]
    cache_config_factory: Any  # Callable[[capacity, sinks, dtype, device], CacheConfig]
    # True when the model came from uniqkache.models.hf_backend, whose K/V mirror
    # overstates the recorded cache memory and must be annotated on the record.
    is_hf_backend: bool = False
    # Extra K/V bytes the run holder keeps on top of the model's own cache
    # (the HF adapter's mirror duplication). A callable resolved after the run,
    # so a live counter can be read at record time; None when not measurable.
    mirror_overhead_bytes_fn: Any = None


def _build_synthetic(spec: RunSpec, dtype: torch.dtype, device: str) -> _BuiltModel:
    """Build the zero-download synthetic model."""
    preset = spec.model.split(":", 1)[1] if ":" in spec.model else spec.model
    config = get_preset(preset)
    if spec.model_config:
        # Allow a config file to reshape the model for a targeted experiment,
        # while keeping the preset as the named default.
        from dataclasses import replace as _replace

        allowed = set(config.__dataclass_fields__)  # type: ignore[attr-defined]
        unknown = set(spec.model_config) - allowed
        if unknown:
            raise ConfigError(
                f"model_config has unknown key(s) {sorted(unknown)}. Valid keys: {sorted(allowed)}"
            )
        config = _replace(config, **spec.model_config)

    model = build_model(config=config, seed=spec.seed, device=device, dtype=dtype)

    def cache_config_factory(
        capacity: int | list[int] | None, sinks: int, cache_dtype: torch.dtype, cache_device: str
    ) -> CacheConfig:
        return config.cache_config(
            capacity=capacity,
            attention_sinks=sinks,
            dtype=cache_dtype,
            device=cache_device,
            batch_size=spec.batch_size,
        )

    return _BuiltModel(
        model=model,
        identifier=f"synthetic:{preset}",
        revision=None,
        num_parameters=model.num_parameters,
        weights_are_random=True,
        vocab_size=config.vocab_size,
        tokenizer=None,
        config=config.to_dict(),
        cache_config_factory=cache_config_factory,
    )


def build_model_for_spec(spec: RunSpec, dtype: torch.dtype, device: str) -> _BuiltModel:
    """Resolve a spec's model identifier into a built model.

    ``synthetic:<preset>`` builds the built-in model. Any other identifier is
    treated as a Hugging Face repository id and routed to
    :mod:`uniqkache.models.hf_backend`.
    """
    if spec.model.startswith("synthetic:") or spec.model in {"tiny", "small", "medium"}:
        return _build_synthetic(spec, dtype, device)

    from uniqkache.models.hf_backend import build_hf_model

    return build_hf_model(spec, dtype=dtype, device=device)


def _make_cache(
    spec: RunSpec,
    built: _BuiltModel,
    *,
    capacity: int | list[int] | None,
    dtype: torch.dtype,
    device: str,
) -> KVCache:
    """Construct a cache matching the spec, with the spec's policy and backend."""
    config = built.cache_config_factory(capacity, spec.attention_sinks, dtype, device)
    config = replace(config, attention_access_threshold=spec.attention_access_threshold)
    if capacity is None and spec.policy == "full_cache":
        # An unbounded cache needs no decisions, so no policy is required.
        policy = None
    else:
        policy = build_policy(spec.policy, **spec.policy_kwargs)

    if spec.cache_backend == "reference":
        return KVCache(config, policy=policy)
    if spec.cache_backend == "fast":
        from uniqkache.cache.fast_cache import FastKVCache

        return FastKVCache(config, policy=policy, evict_block=spec.evict_block)
    if spec.cache_backend == "stream_quant":
        from uniqkache.cache.stream_quant import StreamingQuantKVCache

        return StreamingQuantKVCache(
            config,
            policy=policy,
            evict_block=spec.evict_block,
            block_size=spec.quant_block_size,
            residual=spec.quant_residual,
        )
    if spec.cache_backend == "foveated":
        from uniqkache.cache.foveated import FoveatedKVCache

        return FoveatedKVCache(
            config,
            policy=policy,
            evict_block=spec.evict_block,
            pyramid_gamma=spec.foveated_pyramid_gamma,
            merge_size=spec.foveated_merge_size,
            block_size=spec.foveated_block_size,
            sieve_blocks=spec.foveated_sieve_blocks,
            importance_lambda=spec.foveated_importance_lambda,
            recency_beta=spec.foveated_recency_beta,
            fused_attention=spec.foveated_fused_attention,
            sieve_enabled=spec.foveated_sieve_enabled,
            compression=spec.foveated_compression,
            residual=spec.foveated_residual,
            quant_block_size=spec.foveated_quant_block_size,
        )
    raise ConfigError(f"unknown cache_backend {spec.cache_backend!r}")


def _build_pressure_monitor(spec: RunSpec, cache: KVCache) -> MemoryPressureMonitor | None:
    """Build the memory-pressure monitor when the spec asks for adaptive eviction.

    The ceiling is the spec's *device* byte budget, not the token-budget
    conversion ``memory_budget_mb`` performs: the monitor measures observed
    device bytes against a whole-device ceiling, and a cache whose capacity
    was already derived from that same ceiling could never be tightened
    further (the arithmetic is inert once ``capacity ==
    tokens_for_bytes(budget)``). ``device_budget_mb`` is the field that means
    "the device may hold this many bytes", so it is the one pressure is
    measured against.
    """
    if not spec.adaptive_eviction:
        return None
    if spec.device_budget_mb is None:
        raise ConfigError(
            "adaptive_eviction needs a device byte budget to measure pressure "
            "against: set device_budget_mb"
        )
    monitor = MemoryPressureMonitor(cache.config, int(spec.device_budget_mb * 1024 * 1024))
    _log.info(
        "adaptive eviction on: device byte budget %d, watermarks %.2f/%.2f, min interval %d steps",
        monitor.device_byte_budget,
        monitor.low_watermark,
        monitor.high_watermark,
        monitor.min_interval,
    )
    return monitor


def _build_controller(spec: RunSpec) -> AdaptiveController | None:
    """Construct the spec's controller, or ``None`` for a policy-driven run.

    The controller's native unit is a device byte ceiling, so its memory
    budget comes from ``device_budget_mb``. ``allow_recompute`` is explicitly
    False: ``RECOMPUTE`` is in the action vocabulary, but re-running the model
    is the runtime's responsibility and the controller would refuse without a
    callback - the experiment must not depend on a decision that cannot fire.
    """
    if spec.controller is None:
        return None
    if spec.controller != "adaptive":
        raise ConfigError(f"unknown controller {spec.controller!r}. Available: adaptive")

    memory_budget = None
    if spec.device_budget_mb is not None:
        memory_budget = int(spec.device_budget_mb * 1024 * 1024)
    constraints = Constraints(memory_budget_bytes=memory_budget)
    controller = AdaptiveController(constraints, allow_recompute=False)
    _log.info(
        "controller %r driving this run: memory_budget_bytes=%s allow_recompute=False",
        spec.controller,
        memory_budget,
    )
    return controller


def _apply_tier_actions(spec: RunSpec, cache: KVCache, device: str) -> dict[str, Any]:
    """Apply the spec's prefetch policy and offload plan to ``cache``.

    This is the benchmark-side wiring that makes the offload and prefetch
    layers reachable from a run: ``offload/tiers.py`` and ``prefetch/`` were
    implemented and unit-tested, but nothing in ``bench/`` referenced them, so
    no experiment could observe them.

    The order mirrors serving: shed device bytes down to the tier budget, then
    bring back what the next layer will need. It runs *after* the decode loop
    because the runtime executes a layer's compute inside one model forward
    pass, so there is no per-layer cursor to hook between layers; the transfer
    cost is therefore **not** overlapped with compute here, and the recorded
    latency columns say nothing about offload speed.

    Returns a record-friendly description of what happened. On a single-tier
    device (CPU) :class:`TierManager` correctly refuses to construct, and that
    refusal is recorded as the offload's outcome — a documented no-op, not a
    silent skip and not a fake success.
    """
    info: dict[str, Any] = {}

    if spec.device_budget_mb is not None:
        budget = int(spec.device_budget_mb * 1024 * 1024)
        try:
            manager = TierManager(device=device, host="cpu")
        except UniqKacheError as exc:
            # A single-tier device has no cheaper tier to offload to. The
            # refusal is recorded rather than skipped, so the record cannot
            # claim an offload that never happened.
            info["offload"] = {
                "requested_budget_bytes": budget,
                "layers_moved": 0,
                "applied": False,
                "reason": str(exc),
            }
            manager = None
        if manager is not None:
            plan = manager.plan_offload(cache.store, budget)
            moved = sum(cache.offload(idx, target="cpu") for idx in plan.layers)
            info["offload"] = {
                "requested_budget_bytes": budget,
                "layers_moved": moved,
                "applied": True,
                **plan.to_dict(),
            }

    if spec.prefetch_policy is not None:
        policy = build_prefetch_policy(spec.prefetch_policy)
        prefetch_plan = policy.plan(cache.store, cursor=0, resident_budget=None)
        moved = sum(cache.prefetch(idx) for idx in prefetch_plan.layers)
        info["prefetch"] = {
            "name": spec.prefetch_policy,
            "layers_moved": moved,
            **prefetch_plan.to_dict(),
        }

    return info


def _quality_reference(
    spec: RunSpec,
    built: _BuiltModel,
    prompt: torch.Tensor,
    *,
    dtype: torch.dtype,
    device: str,
    memo: dict[tuple[Any, ...], float],
    token_ids: torch.Tensor | None = None,
    chunk_sizes: list[int] | None = None,
) -> float | None:
    """Full-cache quality in the spec's metric for this run, memoised.

    The reference is the no-information-loss value *in the same metric as the
    run*: a perplexity reference against a needle value would make
    `quality_delta` meaningless. Without the reference, a bounded run's quality
    is a bare number with nothing to compare against, and the reader cannot
    tell whether the policy cost anything.
    """
    eval_ids = token_ids if token_ids is not None else prompt
    key = (
        spec.model,
        spec.model_revision,
        json.dumps(built.config, sort_keys=True, default=str),
        str(device),
        spec.seed,
        int(eval_ids.shape[0]),
        int(eval_ids.shape[1]),
        spec.quality_chunk_size,
        str(dtype),
        spec.quality_metric,
        spec.needle_length,
        spec.needle_depth,
        tuple(chunk_sizes) if chunk_sizes is not None else None,
    )
    if key in memo:
        return memo[key]

    unbounded = _make_cache(spec, built, capacity=None, dtype=dtype, device=device)
    if spec.quality_metric == "needle_retrieval":
        needle = random_token_ids(
            built.vocab_size, spec.needle_length, seed=spec.seed + 1, batch_size=spec.batch_size
        )
        needle = needle.to(device)
        result = needle_retrieval(
            built.model,
            haystack_length=max(spec.context_length, spec.needle_length + 2),
            needle=needle,
            vocab_size=built.vocab_size,
            depth=spec.needle_depth,
            seed=spec.seed,
            cache=unbounded,
        )
    else:
        result = perplexity(
            built.model,
            eval_ids,
            cache=unbounded,
            chunk_size=spec.quality_chunk_size,
            device=device,
            chunk_sizes=chunk_sizes,
        )
    if result.value is not None and math.isfinite(result.value):
        memo[key] = result.value
    return result.value


def _warmup(
    spec: RunSpec,
    built: _BuiltModel,
    *,
    dtype: torch.dtype,
    device: str,
) -> None:
    """Pay one-off device costs before any timed work.

    The first CUDA operation in a process initialises the CUDA context and cuDNN
    handles, which can cost hundreds of milliseconds. If that cost lands inside
    the first timed prefill, whichever policy happens to run first is recorded as
    dramatically slower than the others — a pure measurement artefact that would
    be read as a real difference between policies.

    Warmup must exercise **every code path the measurement will take**, not just
    the model forward pass. In particular, the eviction path (policy scoring, a
    descending argsort, and a gather on the K/V tensors) has its own first-call
    cost on an accelerator. A warmup that never evicts leaves that cost to be
    paid inside the first *bounded* run, which then looks anomalous relative to
    its neighbours. That is exactly what happened during development: the first
    evicting run measured ~292ms TTFT against ~40ms for the others. Hence the
    second warmup phase below, which forces eviction regardless of the spec's own
    capacity.

    Warmup cost is not recorded, because it is not part of the measured workload.
    """
    tokens = random_token_ids(built.vocab_size, 8, seed=spec.seed, batch_size=spec.batch_size).to(
        device
    )

    # Phase 1: the plain forward path.
    plain_cache = _make_cache(spec, built, capacity=None, dtype=dtype, device=device)
    with torch.no_grad():
        built.model.forward(tokens, cache=plain_cache, start_pos=0)
    plain_cache.clear()

    # Phase 2: the eviction path, if this run can evict. A deliberately tiny
    # warmup capacity guarantees eviction fires several times.
    warm_budget: int | None = spec.resolved_capacity
    if spec.memory_budget_mb is not None:
        # A byte budget is not yet resolved to tokens at warmup time (that needs
        # the built model in the caller's scope); warm with a fixed tiny budget.
        warm_budget = 8
    if warm_budget is not None:
        warm_capacity = max(2, min(warm_budget, 8))
        warm_spec = RunSpec(
            model=spec.model,
            policy=spec.policy,
            policy_kwargs=dict(spec.policy_kwargs),
            context_length=spec.context_length,
            batch_size=spec.batch_size,
            capacity=warm_capacity,
            keep_ratio=None,
            memory_budget_mb=None,  # capacity is already resolved for the warmup
            attention_sinks=min(spec.attention_sinks, warm_capacity - 1),
            attention_access_threshold=spec.attention_access_threshold,
            precision=spec.precision,
            device=spec.device,
            cache_backend=spec.cache_backend,
            evict_block=spec.evict_block,
            quant_block_size=spec.quant_block_size,
            quant_residual=spec.quant_residual,
            foveated_pyramid_gamma=spec.foveated_pyramid_gamma,
            foveated_merge_size=spec.foveated_merge_size,
            foveated_block_size=spec.foveated_block_size,
            foveated_sieve_blocks=spec.foveated_sieve_blocks,
            foveated_importance_lambda=spec.foveated_importance_lambda,
            foveated_recency_beta=spec.foveated_recency_beta,
            foveated_fused_attention=spec.foveated_fused_attention,
            foveated_sieve_enabled=spec.foveated_sieve_enabled,
            foveated_compression=spec.foveated_compression,
            foveated_residual=spec.foveated_residual,
            foveated_quant_block_size=spec.foveated_quant_block_size,
            seed=spec.seed,
            max_new_tokens=spec.max_new_tokens,
            measure_quality=False,
        )
        evict_cache = _make_cache(
            warm_spec, built, capacity=warm_capacity, dtype=dtype, device=device
        )
        long_tokens = random_token_ids(
            built.vocab_size, 24, seed=spec.seed, batch_size=spec.batch_size
        ).to(device)
        with torch.no_grad():
            built.model.forward(long_tokens, cache=evict_cache, start_pos=0)
        evict_cache.clear()

    if device == "cuda":
        torch.cuda.synchronize()
    _log.debug("warmup complete on %s", device)


def _run_single_spec(
    spec: RunSpec,
    built: _BuiltModel,
    *,
    capacity: int | None,
    dtype: torch.dtype,
    device: str,
    repo_path: str | Path | None = None,
    memo: dict[tuple[Any, ...], float],
) -> RunOutcome:
    """Execute one single-seed run iteration."""
    set_seed(spec.seed)
    run_id = f"{spec.policy}-{spec.model}-{spec.context_length}-{uuid.uuid4().hex[:8]}"

    prompt = random_token_ids(
        built.vocab_size, spec.context_length, seed=spec.seed, batch_size=spec.batch_size
    )
    prompt = prompt.to(device)

    # ---- generation ------------------------------------------------------
    gen_cache = _make_cache(spec, built, capacity=capacity, dtype=dtype, device=device)
    if spec.compressor is not None:
        from uniqkache.compression.quantize import Int8KVCompressor

        if spec.compressor != "int8":
            raise ConfigError(f"unknown compressor {spec.compressor!r}; only 'int8' is implemented")
        gen_cache.compressor = Int8KVCompressor()

    allocation_strategy = None
    if spec.capacity_schedule is not None:
        from uniqkache.allocation import build_allocation_strategy

        allocation_strategy = build_allocation_strategy(spec.capacity_schedule)

    controller = _build_controller(spec)
    pressure_monitor = _build_pressure_monitor(spec, gen_cache)
    trace = CacheActionTrace()

    engine = GenerationEngine(
        built.model,
        gen_cache,
        GenerationConfig(max_new_tokens=spec.max_new_tokens, seed=spec.seed),
        allocation_strategy=allocation_strategy,
        controller=controller,
        pressure_monitor=pressure_monitor,
        trace=trace,
    )
    generation = engine.generate(prompt)
    latencies = LatencyStats.from_samples(generation.per_step_ms)
    trace = getattr(gen_cache, "action_trace", trace)

    if spec.compressor is not None:
        # Compression is applied here, after the generation phase, and is
        # applied to the *generation* cache only: the quality pass runs through
        # its own uncompressed cache, so `quality_value` stays comparable to
        # the no-compressor run and the record does not mix two cache states.
        # The recorded bytes/ratio are therefore the end-of-run compressed
        # state, while TTFT/TPOT were measured uncompressed. Both facts are
        # stated in docs/benchmarks.md so the record cannot be misread.
        compressed_layers = gen_cache.compress(method=spec.compressor)
        if compressed_layers == 0:
            raise BackendError(
                f"--compressor {spec.compressor} compressed nothing; the record would "
                "claim a mechanism that never ran"
            )
        generation.cache_stats = gen_cache.stats().to_dict()

    # ---- memory tiers ---------------------------------------------------
    # Offload planning and prefetch run after decode: the runtime computes a
    # whole layer inside one model forward pass, so there is no per-layer
    # cursor to hook between layers. The record therefore reports the
    # post-offload byte split, and its latency columns say nothing about
    # transfer cost (see docs/benchmarks.md and docs/research.md F15).
    tier_actions = _apply_tier_actions(spec, gen_cache, device)
    if tier_actions:
        generation.cache_stats = gen_cache.stats().to_dict()
    # Post-hoc compression / offload actions execute after the last decode step
    # at cache.step == len(generated); record the causal token prefix they saw
    # so replay can verify the exact same boundary.
    if generation.realized_token_ids is not None:
        trace.set_prefix(int(gen_cache.step), generation.realized_token_ids)

    # ---- quality ---------------------------------------------------------
    # Primary quality is measured on the ACTUAL transformed cache via online
    # evaluation on the teacher-forced prompt prefix (same policy/controller,
    # no future-token leakage). Exact action-trace replay on the realized
    # sequence is additionally verified when token sequence and action
    # boundaries are identical (issue #102).
    quality: QualityResult | None = None
    reference: float | None = None
    quality_eval_mode = "no_action_equivalence"
    replay_verified: bool | None = None
    replay_reason: str | None = None
    quality_actions_trace: CacheActionTrace | None = None
    if spec.measure_quality:
        quality_capacity = gen_cache.capacity if allocation_strategy is not None else capacity
        actions_present = len(trace.actions) > 0
        if spec.quality_metric == "needle_retrieval":
            needle = random_token_ids(
                built.vocab_size, spec.needle_length, seed=spec.seed + 1, batch_size=spec.batch_size
            )
            needle = needle.to(device)
            needle_cache = _make_cache(
                spec, built, capacity=quality_capacity, dtype=dtype, device=device
            )
            needle_trace = CacheActionTrace(mode="online")
            quality = needle_retrieval(
                built.model,
                haystack_length=max(spec.context_length, spec.needle_length + 2),
                needle=needle,
                vocab_size=built.vocab_size,
                depth=spec.needle_depth,
                seed=spec.seed,
                cache=needle_cache,
                controller=_build_controller(spec),
                action_trace=needle_trace,
            )
            quality_eval_mode = "needle_free_running_online_controller"
            quality_actions_trace = needle_trace
            if quality.details is None:
                quality.details = {}
            quality.details["replay_verified"] = None
            quality.details["replay_unsupported_reason"] = (
                "needle retrieval uses a different token sequence; action-trace replay "
                "requires identical token sequence and action boundaries"
            )
        else:
            online_cache = _make_cache(
                spec, built, capacity=quality_capacity, dtype=dtype, device=device
            )
            online_trace = CacheActionTrace(mode="online")
            quality = perplexity(
                built.model,
                prompt,
                cache=online_cache,
                chunk_size=spec.quality_chunk_size,
                device=device,
                action_trace=online_trace,
                controller=_build_controller(spec),
            )
            quality_actions_trace = online_trace
            if not actions_present:
                quality_eval_mode = "no_action_equivalence"
            elif controller is not None:
                quality_eval_mode = "teacher_forced_perplexity_online_controller"
            else:
                quality_eval_mode = "teacher_forced_perplexity_online_policy"

            if quality.details is None:
                quality.details = {}
            if actions_present and generation.realized_token_ids is not None:
                replay_cache = _make_cache(
                    spec, built, capacity=quality_capacity, dtype=dtype, device=device
                )
                if replay_cache.policy is None and gen_cache.policy is not None:
                    from uniqkache.policies import build_policy

                    replay_cache.policy = build_policy(spec.policy, **spec.policy_kwargs)
                replay_quality, report = evaluate_actual_path(
                    built.model,
                    generation.realized_token_ids,
                    replay_cache,
                    trace,
                    chunk_sizes=generation.chunk_sizes
                    or [int(generation.realized_token_ids.shape[1])],
                    device=device,
                )
                replay_verified = report.verified
                replay_reason = None if report.verified else report.reason
                quality.details["replay_quality"] = replay_quality.value
                quality.details["replay_verified"] = report.verified
                quality.details["replay_trace_sha256"] = report.replay_trace.sha256()
                if report.verified:
                    quality_eval_mode += "_verified_replay"
                else:
                    quality.details["replay_reason"] = report.reason
            else:
                if quality.details is None:
                    quality.details = {}
                quality.details["replay_verified"] = None
                quality.details["replay_unsupported_reason"] = (
                    "no cache actions were executed; free-running generation quality and "
                    "teacher-forced perplexity remain distinct"
                )
        if spec.policy == "full_cache":
            reference = quality.value
        else:
            reference = _quality_reference(
                spec, built, prompt, dtype=dtype, device=device, memo=memo
            )
        if quality.details is None:
            quality.details = {}
        # Generation and quality evaluation share one model instance, so the
        # attention backend cannot silently differ between them. Record it
        # explicitly for auditability (issue #102).
        hf_config = getattr(getattr(built.model, "model", None), "config", None)
        attention_backend = (
            getattr(hf_config, "_attn_implementation", "eager")
            if hf_config is not None
            else "synthetic_dense"
        )
        quality.details["attention_backend"] = attention_backend
        quality.details["quality_eval_mode"] = quality_eval_mode
        quality.details["action_trace_sha256"] = trace.sha256()
        quality.details["quality_trace_sha256"] = (
            (quality_actions_trace.sha256() if quality_actions_trace is not None else None)
        )
        quality.details["token_sequence_sha256"] = (
            token_prefix_hash(generation.realized_token_ids)
            if generation.realized_token_ids is not None
            else None
        )
        if replay_verified is not None:
            quality.details["replay_verified"] = replay_verified
        if replay_reason is not None:
            quality.details["replay_reason"] = replay_reason

    # ---- record ----------------------------------------------------------
    hardware = describe_hardware(resolve_device(device))
    cache_stats = generation.cache_stats

    notes = spec.notes
    if built.is_hf_backend:
        # The HF backend mirrors K/V into the UniqKache cache in addition to the
        # model's own DynamicCache, so its memory figures overstate the cache's
        # footprint. The adapter's docstring promises records carry that caveat;
        # append it rather than overwrite any notes the spec author wrote.
        notes = (
            (notes + " " if notes else "")
            + "memory figures include the HF backend's K/V mirror; see "
            "uniqkache.models.hf_backend's docstring"
        )
    if tier_actions.get("offload", {}).get("applied") is False:
        # A single-tier run records the refusal as the offload's outcome, so a
        # reader cannot mistake "budget requested" for "bytes moved".
        notes = (
            (notes + " " if notes else "")
            + "offload requested on a single-tier device (no cheaper tier to move "
            "bytes to); see policy_config.tier_actions"
        )
    if quality_eval_mode.startswith("teacher_forced_perplexity_online"):
        notes = (
            (notes + " " if notes else "")
            + f"quality evaluated on the actual transformed cache ({quality_eval_mode}); "
            "see quality_details and cache_action_trace"
        )
    if replay_reason is not None:
        notes = (
            (notes + " " if notes else "")
            + f"action-trace replay was refused ({replay_reason}); "
            "quality fell back to online controller evaluation on the teacher-forced prefix"
        )

    record = BenchmarkRecord(
        run_id=run_id,
        schema_version=SCHEMA_VERSION,
        git_commit=git_commit(str(repo_path) if repo_path else None),
        git_dirty=git_is_dirty(str(repo_path) if repo_path else None),
        model=built.identifier,
        model_revision=built.revision,
        model_num_parameters=built.num_parameters,
        model_config=built.config,
        weights_are_random=built.weights_are_random,
        tokenizer=built.tokenizer,
        model_loaded_offline=spec.offline if built.is_hf_backend else None,
        mirror_overhead_bytes=(
            int(built.mirror_overhead_bytes_fn())
            if built.mirror_overhead_bytes_fn is not None
            else None
        ),
        task=spec.task,
        dataset=spec.dataset,
        context_length=spec.context_length,
        generated_tokens=generation.generated_tokens,
        batch_size=spec.batch_size,
        precision=spec.precision,
        policy=spec.policy,
        policy_config={
            **_policy_config(gen_cache),
            **({"tier_actions": tier_actions} if tier_actions else {}),
            **({"controller": controller.state_dict()} if controller is not None else {}),
        },
        controller_trace=(
            [decision.to_dict() for decision in controller.trace]
            if controller is not None
            else None
        ),
        # The realised budget over time, not just the initial value: a run
        # that tightened itself mid-decode must be able to show it.
        adaptation_events=(
            [event.to_dict() for event in pressure_monitor.events]
            if pressure_monitor is not None
            else []
        ),
        capacity=gen_cache.capacity,
        capacity_schedule=spec.capacity_schedule,
        attention_sinks=spec.attention_sinks,
        memory_budget_mb=spec.memory_budget_mb,
        compressor=spec.compressor,
        device=hardware.device_type,
        gpu_name=hardware.device_name if hardware.device_type == "cuda" else None,
        gpu_total_memory_bytes=hardware.total_memory_bytes,
        gpu_compute_capability=hardware.compute_capability,
        peak_memory_bytes=generation.peak_memory_bytes,
        cache_peak_allocated_bytes=cache_stats.get("peak_allocated_bytes"),
        cache_dequant_scratch_bytes=(
            cache_stats.get("dequant_scratch_bytes")
            if cache_stats.get("dequant_scratch_bytes") is not None
            else generation.dequant_scratch_bytes
        ),
        cache_action_trace=trace.to_dict(),
        cache_action_trace_sha256=trace.sha256(),
        token_sequence_sha256=(
            token_prefix_hash(generation.realized_token_ids)
            if generation.realized_token_ids is not None
            else None
        ),
        cache_bytes_total=cache_stats.get("bytes_total"),
        cache_payload_bytes=cache_stats.get("payload_bytes"),
        cache_bytes_on_device=cache_stats.get("bytes_on_device"),
        cache_bytes_offloaded=cache_stats.get("bytes_offloaded"),
        cache_compression_ratio=cache_stats.get("compression_ratio"),
        cache_final_tokens=cache_stats.get("total_tokens"),
        tokens_per_layer=cache_stats.get("tokens_per_layer", []),
        utilization_per_layer=cache_stats.get("utilization_per_layer"),
        ttft_ms=generation.ttft_ms,
        tpot_ms=generation.tpot_ms,
        prefill_ms=generation.prefill_ms,
        decode_ms=generation.decode_ms,
        total_ms=generation.total_ms,
        latency_p50_ms=latencies.p50_ms,
        latency_p90_ms=latencies.p90_ms,
        tokens_per_second=generation.tokens_per_second,
        quality_metric=quality.metric if quality else None,
        quality_value=quality.value if quality else None,
        quality_reference=reference,
        quality_details=(quality.details or {}) if quality else {},
        quality_eval_mode=quality_eval_mode,
        quality_trace_sha256=(
            (quality_actions_trace.sha256() if quality_actions_trace is not None else None)
            if quality
            else None
        ),
        repetitions=spec.repetitions,
        seeds=[spec.seed],
        seed=spec.seed,
        torch_version=hardware.torch_version,
        cuda_version=hardware.cuda_version,
        platform=hardware.platform,
        python_version=hardware.python_version,
        environment={
            "device_name": hardware.device_name,
            "device_total_memory_bytes": hardware.total_memory_bytes,
            "compute_capability": hardware.compute_capability,
            "torch_version": hardware.torch_version,
            "cuda_version": hardware.cuda_version,
            "quality_chunk_size": spec.quality_chunk_size,
            "quality_used_cache": quality.details.get("used_cache")
            if quality and quality.details
            else None,
            "quality_is_interpretable": quality.is_interpretable if quality else None,
            "quality_caveat": quality.caveat if quality else None,
        },
        # The HF backend's mirror caveat and any single-tier offload refusal are
        # appended above, never overwriting what the spec author wrote.
        notes=notes,
        status="research prototype" if spec.policy in {"adaptive"} else "experimental",
    )

    problems = validate_record(record)
    for problem in problems:
        _log.warning("record integrity: %s: %s", run_id, problem)

    return RunOutcome(
        record=record, generation=generation, quality=quality, problems=problems, spec=spec
    )


def run_spec(
    spec: RunSpec,
    *,
    repo_path: str | Path | None = None,
    reference_memo: dict[tuple[Any, ...], float] | None = None,
) -> RunOutcome:
    """Execute one benchmark run (or multi-seed repetitions) and produce its record.

    Parameters
    ----------
    spec:
        What to run.
    repo_path:
        Repository root, used to read the git commit for the record.
    reference_memo:
        Shared cache of full-cache reference perplexities, so a sweep computes
        the reference once rather than once per run.

    Returns
    -------
    RunOutcome
        The record, the raw generation and quality results, and any integrity
        problems detected.
    """
    memo = reference_memo if reference_memo is not None else {}
    device = str(resolve_device(spec.device))
    dtype = resolve_dtype(spec.precision)

    run_id = f"{spec.policy}-{spec.model}-{spec.context_length}-{uuid.uuid4().hex[:8]}"
    _log.info(
        "run %s: model=%s policy=%s ctx=%d capacity=%s sinks=%d device=%s repetitions=%d",
        run_id,
        spec.model,
        spec.policy,
        spec.context_length,
        spec.resolved_capacity if spec.memory_budget_mb is None else "<from budget>",
        spec.attention_sinks,
        device,
        spec.repetitions,
    )

    built = build_model_for_spec(spec, dtype, device)

    # A byte budget is resolved here, in the runner, because the translation
    # needs the built model's exact cache shape (layers, heads, head_dim,
    # dtype, batch). `tokens_for_bytes` floors, so the derived capacity never
    # exceeds the requested budget. The requested budget is recorded alongside
    # the derived capacity: `capacity` alone cannot distinguish "I asked for
    # 4096 tokens" from "I asked for 512 MiB and got 4096 tokens".
    capacity = spec.resolved_capacity
    if spec.memory_budget_mb is not None:
        byte_budget = int(spec.memory_budget_mb * 1024 * 1024)
        probe_config = built.cache_config_factory(None, spec.attention_sinks, dtype, device)
        capacity = probe_config.tokens_for_bytes(byte_budget)
        if capacity < 1:
            raise ConfigError(
                f"memory budget {spec.memory_budget_mb} MiB fits 0 tokens at this "
                f"model's cache shape ({probe_config.bytes_per_token()} bytes/token "
                "across all layers); the budget is too small to be meaningful"
            )
        if spec.attention_sinks > capacity:
            raise ConfigError(
                f"attention_sinks {spec.attention_sinks} exceeds the capacity {capacity} "
                f"derived from the {spec.memory_budget_mb} MiB budget"
            )
        if spec.policy == "full_cache":
            raise ConfigError(
                "memory_budget_mb sets a token budget, but policy 'full_cache' never "
                "evicts; the budget would be recorded but never enforced. Use an "
                "evicting policy."
            )

    if device == "cpu" and dtype in {torch.float16, torch.bfloat16}:
        # Half precision on CPU is slow and, for some ops, unsupported. The
        # result would be a latency number that says more about the CPU backend
        # than about the cache, so we refuse rather than emit it.
        raise ConfigError(
            f"precision {spec.precision!r} on CPU would produce latency figures that "
            "reflect the CPU half-precision path rather than the cache. Use float32 "
            "on CPU, or run on a CUDA device."
        )

    # Pay device initialisation costs outside the timed region.
    _warmup(spec, built, dtype=dtype, device=device)

    if spec.repetitions == 1:
        return _run_single_spec(
            spec,
            built,
            capacity=capacity,
            dtype=dtype,
            device=device,
            repo_path=repo_path,
            memo=memo,
        )

    # Multi-seed run: repetitions > 1
    rep_outcomes: list[RunOutcome] = []
    for i in range(spec.repetitions):
        rep_seed = spec.seed + i
        rep_spec = spec.with_overrides(seed=rep_seed, repetitions=1)
        if i > 0 and not built.is_hf_backend:
            # Synthetic weights are seeded; each repetition must match a standalone run.
            built = build_model_for_spec(rep_spec, dtype, device)
            _warmup(rep_spec, built, dtype=dtype, device=device)
        outcome = _run_single_spec(
            rep_spec,
            built,
            capacity=capacity,
            dtype=dtype,
            device=device,
            repo_path=repo_path,
            memo=memo,
        )
        rep_outcomes.append(outcome)

    aggregates: dict[str, MetricAggregate] = {}
    metric_fields = [
        "ttft_ms",
        "tpot_ms",
        "prefill_ms",
        "decode_ms",
        "total_ms",
        "latency_p50_ms",
        "latency_p90_ms",
        "tokens_per_second",
        "quality_value",
        "quality_reference",
        "peak_memory_bytes",
        "cache_bytes_total",
        "cache_bytes_on_device",
        "cache_bytes_offloaded",
        "cache_compression_ratio",
        "cache_final_tokens",
    ]

    for field_name in metric_fields:
        vals: list[float] = []
        for o in rep_outcomes:
            v = getattr(o.record, field_name, None)
            if v is not None and math.isfinite(v):
                vals.append(float(v))
        if vals:
            mean = sum(vals) / len(vals)
            if len(vals) > 1:
                variance = sum((x - mean) ** 2 for x in vals) / (len(vals) - 1)
                std = variance**0.5
            else:
                std = 0.0
            aggregates[field_name] = MetricAggregate(
                mean=mean,
                std=std,
                min=min(vals),
                max=max(vals),
                values=vals,
            )

    q_deltas: list[float] = []
    for o in rep_outcomes:
        qd = o.record.quality_delta
        if qd is not None and math.isfinite(qd):
            q_deltas.append(float(qd))
    if q_deltas:
        mean = sum(q_deltas) / len(q_deltas)
        std = (
            (sum((x - mean) ** 2 for x in q_deltas) / (len(q_deltas) - 1)) ** 0.5
            if len(q_deltas) > 1
            else 0.0
        )
        aggregates["quality_delta"] = MetricAggregate(
            mean=mean,
            std=std,
            min=min(q_deltas),
            max=max(q_deltas),
            values=q_deltas,
        )

    all_problems: list[str] = []
    for o in rep_outcomes:
        for p in o.problems:
            if p not in all_problems:
                all_problems.append(p)

    base_record = rep_outcomes[0].record
    agg_run_id = f"{spec.policy}-{spec.model}-{spec.context_length}-rep{spec.repetitions}-{uuid.uuid4().hex[:8]}"

    aggregated_record = BenchmarkRecord(
        run_id=agg_run_id,
        schema_version=SCHEMA_VERSION,
        timestamp=base_record.timestamp,
        git_commit=base_record.git_commit,
        git_dirty=base_record.git_dirty,
        model=base_record.model,
        model_revision=base_record.model_revision,
        model_num_parameters=base_record.model_num_parameters,
        model_config=base_record.model_config,
        weights_are_random=base_record.weights_are_random,
        tokenizer=base_record.tokenizer,
        model_loaded_offline=base_record.model_loaded_offline,
        mirror_overhead_bytes=base_record.mirror_overhead_bytes,
        task=base_record.task,
        dataset=base_record.dataset,
        context_length=base_record.context_length,
        generated_tokens=base_record.generated_tokens,
        batch_size=base_record.batch_size,
        precision=base_record.precision,
        policy=base_record.policy,
        policy_config=base_record.policy_config,
        controller_trace=base_record.controller_trace,
        adaptation_events=base_record.adaptation_events,
        capacity=base_record.capacity,
        attention_sinks=base_record.attention_sinks,
        memory_budget_mb=base_record.memory_budget_mb,
        compressor=base_record.compressor,
        capacity_schedule=base_record.capacity_schedule,
        cache_payload_bytes=base_record.cache_payload_bytes,
        tokens_per_layer=base_record.tokens_per_layer,
        utilization_per_layer=base_record.utilization_per_layer,
        device=base_record.device,
        gpu_name=base_record.gpu_name,
        gpu_total_memory_bytes=base_record.gpu_total_memory_bytes,
        gpu_compute_capability=base_record.gpu_compute_capability,
        peak_memory_bytes=int(aggregates["peak_memory_bytes"].mean)
        if "peak_memory_bytes" in aggregates
        else None,
        cache_bytes_total=int(aggregates["cache_bytes_total"].mean)
        if "cache_bytes_total" in aggregates
        else None,
        cache_bytes_on_device=int(aggregates["cache_bytes_on_device"].mean)
        if "cache_bytes_on_device" in aggregates
        else None,
        cache_bytes_offloaded=int(aggregates["cache_bytes_offloaded"].mean)
        if "cache_bytes_offloaded" in aggregates
        else None,
        cache_compression_ratio=aggregates["cache_compression_ratio"].mean
        if "cache_compression_ratio" in aggregates
        else None,
        cache_final_tokens=int(aggregates["cache_final_tokens"].mean)
        if "cache_final_tokens" in aggregates
        else None,
        ttft_ms=aggregates["ttft_ms"].mean if "ttft_ms" in aggregates else None,
        tpot_ms=aggregates["tpot_ms"].mean if "tpot_ms" in aggregates else None,
        prefill_ms=aggregates["prefill_ms"].mean if "prefill_ms" in aggregates else None,
        decode_ms=aggregates["decode_ms"].mean if "decode_ms" in aggregates else None,
        total_ms=aggregates["total_ms"].mean if "total_ms" in aggregates else None,
        latency_p50_ms=aggregates["latency_p50_ms"].mean
        if "latency_p50_ms" in aggregates
        else None,
        latency_p90_ms=aggregates["latency_p90_ms"].mean
        if "latency_p90_ms" in aggregates
        else None,
        tokens_per_second=aggregates["tokens_per_second"].mean
        if "tokens_per_second" in aggregates
        else None,
        quality_metric=base_record.quality_metric,
        quality_details={"repetitions": [o.record.quality_details for o in rep_outcomes]},
        quality_value=aggregates["quality_value"].mean if "quality_value" in aggregates else None,
        quality_reference=aggregates["quality_reference"].mean
        if "quality_reference" in aggregates
        else None,
        repetitions=spec.repetitions,
        seeds=[spec.seed + i for i in range(spec.repetitions)],
        aggregates=aggregates,
        repetition_records=[o.record.to_dict() for o in rep_outcomes],
        seed=spec.seed,
        torch_version=base_record.torch_version,
        cuda_version=base_record.cuda_version,
        platform=base_record.platform,
        python_version=base_record.python_version,
        environment=base_record.environment,
        notes=base_record.notes,
        status=base_record.status,
    )

    rec_problems = validate_record(aggregated_record)
    for p in rec_problems:
        if p not in all_problems:
            all_problems.append(p)

    return RunOutcome(
        record=aggregated_record,
        generation=rep_outcomes[-1].generation,
        quality=rep_outcomes[-1].quality,
        problems=all_problems,
        spec=spec,
    )


def _policy_config(cache: KVCache) -> dict[str, Any]:
    """Serialise the policy and cache configuration actually used."""
    config: dict[str, Any] = {
        "cache_config": cache.config.to_dict(),
        "cache_backend": type(cache).__name__,
    }
    if hasattr(cache, "evict_block"):
        config["evict_block"] = cache.evict_block
    if hasattr(cache, "quantization_stats"):
        config["quantization"] = cache.quantization_stats()
    if hasattr(cache, "foveated_stats"):
        config["foveated"] = cache.foveated_stats()
    if cache.policy is not None:
        config["policy"] = cache.policy.state_dict()
    compressor = getattr(cache, "compressor", None)
    if compressor is not None:
        config["compressor"] = compressor.state_dict()
    return config


def run_config(
    config: ExperimentConfig,
    *,
    output_dir: str | Path,
    repo_path: str | Path | None = None,
    write: bool = True,
) -> list[RunOutcome]:
    """Run every spec in an experiment and write the results.

    A failure in one run does not abort the sweep: the failure is logged and
    re-raised only after all other runs have been attempted, so a single bad
    configuration does not discard the rest of an expensive sweep. The raised
    error lists which runs failed.
    """
    started = time.time()
    memo: dict[tuple[Any, ...], float] = {}
    outcomes: list[RunOutcome] = []
    failures: list[tuple[int, str, str]] = []

    for index, spec in enumerate(config.runs):
        _log.info("[%d/%d] %s", index + 1, len(config.runs), spec.model)
        try:
            outcomes.append(run_spec(spec, repo_path=repo_path, reference_memo=memo))
        except Exception as exc:
            _log.error("run %d failed: %s: %s", index, type(exc).__name__, exc)
            failures.append((index, spec.model, f"{type(exc).__name__}: {exc}"))

    if write and outcomes:
        paths = write_results(outcomes, output_dir, config.name)
        _log.info("wrote results to %s", ", ".join(str(p) for p in paths.values()))

    elapsed = time.time() - started
    _log.info(
        "experiment %r finished: %d/%d runs succeeded in %.1fs",
        config.name,
        len(outcomes),
        len(config.runs),
        elapsed,
    )

    if failures:
        detail = "; ".join(f"run[{i}] {model}: {err}" for i, model, err in failures)
        raise BackendError(
            f"{len(failures)} of {len(config.runs)} runs failed in experiment "
            f"{config.name!r}: {detail}"
        )

    return outcomes


def write_results(
    outcomes: list[RunOutcome],
    output_dir: str | Path,
    name: str,
) -> dict[str, Path]:
    """Write JSONL/CSV records, a replayable source config, and diagnostics.

    Both formats are written because they serve different readers: JSONL keeps
    full nested fidelity for analysis, CSV is what a spreadsheet or a plot
    script consumes.

    Allocates a unique output basename and avoids overwriting earlier experiments
    with the same name in the same second, including concurrent writers.
    Manually constructed outcomes must supply ``spec``; guessing missing source
    parameters from result records would fabricate experiment provenance.
    """
    from uniqkache.metrics.report import records_to_csv

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")

    records = [outcome.record for outcome in outcomes]
    if not outcomes or any(outcome.spec is None for outcome in outcomes):
        raise ConfigError("write_results requires the source RunSpec for every outcome")

    counter = 0
    while True:
        if counter > 10_000:
            raise RuntimeError(f"could not allocate unique output basename in {output_dir}")
        suffix = f"-{counter}" if counter > 0 else ""
        base = f"{name}-{stamp}{suffix}"

        jsonl_path = output_dir / f"{base}.jsonl"
        csv_path = output_dir / f"{base}.csv"
        config_path = output_dir / f"{base}.config.json"
        diagnostics_path = output_dir / f"{base}.diagnostics.json"

        # Check if any artifact for this candidate basename already exists on disk
        if any(p.exists() for p in (jsonl_path, csv_path, config_path, diagnostics_path)):
            counter += 1
            continue

        # Atomically reserve the basename by exclusively creating `{base}.jsonl`.
        # Every artifact is written with "\n" endings explicitly, on every platform.
        # `.gitattributes` normalises these files to LF, so a Windows run would
        # otherwise produce a file that differs from the index in line endings and
        # make git warn on each add -- recurring warning noise on a data artifact,
        # which is the kind of thing that trains people to ignore warnings. The CSV
        # writer needs `lineterminator` because it emits "\r\n" by default.
        try:
            handle = jsonl_path.open("x", encoding="utf-8", newline="\n")
        except FileExistsError:
            counter += 1
            continue

        created: list[Path] = [jsonl_path]
        try:
            with handle:
                for record in records:
                    handle.write(json.dumps(record.to_dict(), default=str, allow_nan=False) + "\n")

            records_to_csv(records, csv_path, mode="x")
            created.append(csv_path)

            with config_path.open("x", encoding="utf-8", newline="\n") as cfg_handle:
                created.append(config_path)
                cfg_handle.write(
                    json.dumps(
                        {
                            "name": name,
                            "runs": [o.spec.to_dict() for o in outcomes if o.spec is not None],
                        },
                        indent=2,
                        default=str,
                        allow_nan=False,
                    )
                    # json.dumps does not end with a newline, and a text file without one
                    # shows up as "\ No newline at end of file" in every diff.
                    + "\n"
                )
            with diagnostics_path.open("x", encoding="utf-8", newline="\n") as diag_handle:
                created.append(diagnostics_path)
                diag_handle.write(
                    json.dumps(
                        {
                            "problems": {
                                o.record.run_id: o.problems or validate_record(o.record)
                                for o in outcomes
                            }
                        },
                        indent=2,
                        allow_nan=False,
                    )
                    + "\n"
                )
            break
        except FileExistsError:
            for p in created:
                p.unlink(missing_ok=True)
            counter += 1
            continue
        except BaseException:
            for p in created:
                p.unlink(missing_ok=True)
            raise

    return {
        "jsonl": jsonl_path,
        "csv": csv_path,
        "config": config_path,
        "diagnostics": diagnostics_path,
    }


__all__ = [
    "PRECISION_DTYPES",
    "RunOutcome",
    "build_model_for_spec",
    "resolve_dtype",
    "run_config",
    "run_spec",
    "write_results",
]
