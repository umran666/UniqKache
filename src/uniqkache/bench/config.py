"""Experiment configuration.

Every experiment in this repository is described by a configuration file, and
every result is reproducible from that file. That requirement is why the config
is a typed dataclass with validation rather than a loose dictionary: a config
that silently omits a field produces a result that cannot be recreated.

Example
-------
.. code-block:: json

    {
      "name": "policy-sweep",
      "runs": [
        {"model": "synthetic:small", "policy": "full_cache", "context_length": 4096},
        {"model": "synthetic:small", "policy": "sliding_window",
         "context_length": 4096, "keep_ratio": 0.25, "attention_sinks": 4}
      ]
    }
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from uniqkache.policies import available_policies, resolve_name
from uniqkache.utils.errors import ConfigError
from uniqkache.utils.logging import get_logger

_log = get_logger(__name__)


@dataclass
class RunSpec:
    """A single benchmark run.

    Parameters
    ----------
    model:
        Model identifier. ``synthetic:<preset>`` selects the built-in
        zero-download model; anything else is treated as a Hugging Face
        repository id.
    policy:
        Registered policy name. Aliases (``h2o``, ``streamingllm``) are
        accepted and resolved to canonical names, and the canonical name is what
        gets recorded.
    policy_kwargs:
        Keyword arguments forwarded to the policy constructor. Defaults to an
        empty mapping.
    context_length:
        Prompt length in tokens.
    model_revision:
        Hugging Face model revision (branch, tag, or commit) to load. Ignored by
        the synthetic backend.
    offline:
        Hugging Face models only: resolve strictly from the local cache, never
        reaching the network. Default is False. Ignored by the synthetic backend.
    keep_ratio:
        Fraction of ``context_length`` to retain. ``1.0`` is a full cache,
        ``0.25`` keeps a quarter. Mutually exclusive with ``capacity``. This is
        the knob behind the 100/75/50/25/10 percent sweeps.
    capacity:
        Explicit per-layer token budget, overriding ``keep_ratio``.
    attention_sinks:
        Leading tokens protected from eviction.
    device_budget_mb:
        Ceiling on device-resident cache bytes, in MiB, used for offload
        planning (and, when a controller is configured, for its memory
        constraint). This is a *tier* budget, not a token budget: it does not
        set ``capacity`` and may be combined with any of the token-budget
        fields. Offloading only moves bytes, so it is available to
        ``full_cache`` too — the one budget that reduces device footprint
        without discarding tokens.
    prefetch_policy:
        Registered prefetch policy name (``none``, ``next_layer``,
        ``recency``). Applied after offload planning, mirroring serving order:
        shed to the tier budget, then bring back what the next layer needs.
        ``None`` means no prefetch, which is the correct default until a
        measurement shows it pays for itself.
    controller:
        Name of an action-selection controller to drive the run. ``adaptive``
        consults :class:`~uniqkache.controllers.adaptive.AdaptiveController`
        once after prefill and between decode steps, recording every decision
        in the record's ``controller_trace``. Its memory budget comes from
        ``device_budget_mb`` (a byte ceiling is the controller's native unit);
        ``allow_recompute`` is False, because re-running the model is the
        runtime's job and the controller refuses to fake it.
    adaptive_eviction:
        Recompute the token budget from *observed* device memory pressure
        between decode steps, via
        :class:`~uniqkache.runtime.pressure.MemoryPressureMonitor`, instead of
        holding the initial budget fixed. Requires ``device_budget_mb`` (the
        device-wide byte ceiling pressure is measured against — deliberately
        not ``memory_budget_mb``, whose whole job is to derive the initial
        capacity, leaving the monitor nothing to tighten); every tightening
        lands in the record's ``adaptation_events``.
    """

    model: str = "synthetic:tiny"
    model_revision: str | None = None
    offline: bool = False
    quality_metric: str = "perplexity"
    needle_length: int = 16
    needle_depth: float = 0.5
    policy: str = "full_cache"
    policy_kwargs: dict[str, Any] = field(default_factory=dict)
    context_length: int = 1024
    batch_size: int = 1
    capacity: int | None = None
    keep_ratio: float | None = None
    memory_budget_mb: float | None = None
    device_budget_mb: float | None = None
    prefetch_policy: str | None = None
    controller: str | None = None
    adaptive_eviction: bool = False
    cache_backend: str = "reference"
    evict_block: int = 0
    quant_block_size: int = 32
    quant_residual: int = 32
    foveated_pyramid_gamma: float = 0.4
    foveated_merge_size: int = 8
    foveated_block_size: int = 16
    foveated_sieve_blocks: int = 4
    foveated_importance_lambda: float = 1.0
    foveated_recency_beta: float = 0.25
    foveated_fused_attention: bool = True
    foveated_sieve_enabled: bool = True
    foveated_compression: str = "none"
    foveated_residual: int = 32
    foveated_quant_block_size: int = 32
    attention_sinks: int = 0
    attention_access_threshold: float = 1e-6
    precision: str = "float32"
    device: str = "auto"
    seed: int = 0
    repetitions: int = 1
    max_new_tokens: int = 8
    task: str = "generation"
    dataset: str | None = None
    measure_quality: bool = True
    quality_chunk_size: int = 1
    compressor: str | None = None
    capacity_schedule: str | None = None
    model_config: dict[str, Any] = field(default_factory=dict)
    notes: str = ""

    def __post_init__(self) -> None:
        if (
            not math.isfinite(self.attention_access_threshold)
            or self.attention_access_threshold < 0
        ):
            raise ConfigError("attention_access_threshold must be finite and >= 0")
        if self.repetitions < 1:
            raise ConfigError(f"repetitions must be >= 1, got {self.repetitions}")
        if self.context_length < 2:
            raise ConfigError(f"context_length must be >= 2, got {self.context_length}")
        budget_fields = [
            name
            for name, value in (
                ("capacity", self.capacity),
                ("keep_ratio", self.keep_ratio),
                ("memory_budget_mb", self.memory_budget_mb),
            )
            if value is not None
        ]
        if len(budget_fields) > 1:
            raise ConfigError(
                f"pass exactly one token-budget field, got {budget_fields}: they all "
                "set the per-layer budget and silently preferring one would make the "
                "config ambiguous"
            )
        if self.keep_ratio is not None and not 0.0 < self.keep_ratio <= 1.0:
            raise ConfigError(f"keep_ratio must be in (0, 1], got {self.keep_ratio}")
        if self.capacity is not None and self.capacity < 1:
            raise ConfigError(f"capacity must be >= 1, got {self.capacity}")
        if self.memory_budget_mb is not None and self.memory_budget_mb <= 0:
            raise ConfigError(f"memory_budget_mb must be > 0, got {self.memory_budget_mb}")
        if self.device_budget_mb is not None and self.device_budget_mb <= 0:
            raise ConfigError(f"device_budget_mb must be > 0, got {self.device_budget_mb}")
        if self.prefetch_policy is not None:
            from uniqkache.prefetch.registry import available_prefetch_policies

            if self.prefetch_policy not in available_prefetch_policies():
                raise ConfigError(
                    f"unknown prefetch_policy {self.prefetch_policy!r}. "
                    f"Available: {', '.join(available_prefetch_policies())}"
                )
        if self.controller is not None and self.controller != "adaptive":
            # One controller is implemented; an unknown name must fail here
            # rather than silently running without one and recording a trace
            # of nothing.
            raise ConfigError(f"unknown controller {self.controller!r}. Available: adaptive")
        if self.cache_backend not in {"reference", "fast", "stream_quant", "foveated"}:
            raise ConfigError(
                f"unknown cache_backend {self.cache_backend!r}. "
                "Available: reference, fast, stream_quant, foveated"
            )
        if self.evict_block < 0:
            raise ConfigError(f"evict_block must be >= 0, got {self.evict_block}")
        if self.cache_backend == "reference" and self.evict_block:
            raise ConfigError(
                "evict_block is only implemented by the 'fast', 'stream_quant' and "
                "'foveated' cache backends; the reference KVCache evicts every step"
            )
        if not 0.0 <= self.foveated_pyramid_gamma < 1.0:
            raise ConfigError(
                f"foveated_pyramid_gamma must be in [0, 1), got {self.foveated_pyramid_gamma}"
            )
        if self.foveated_merge_size < 0 or self.foveated_merge_size == 1:
            raise ConfigError(
                "foveated_merge_size must be 0 (hard-eviction ablation) or >= 2, "
                f"got {self.foveated_merge_size}"
            )
        if self.foveated_block_size < 1:
            raise ConfigError(
                f"foveated_block_size must be >= 1, got {self.foveated_block_size}"
            )
        if self.foveated_sieve_blocks < 1:
            raise ConfigError(
                f"foveated_sieve_blocks must be >= 1, got {self.foveated_sieve_blocks}"
            )
        if self.foveated_importance_lambda < 0:
            raise ConfigError(
                f"foveated_importance_lambda must be >= 0, got {self.foveated_importance_lambda}"
            )
        if self.foveated_recency_beta < 0:
            raise ConfigError(
                f"foveated_recency_beta must be >= 0, got {self.foveated_recency_beta}"
            )
        if self.foveated_compression not in {"none", "int8"}:
            raise ConfigError(
                f"foveated_compression must be 'none' or 'int8', got {self.foveated_compression!r}"
            )
        if self.foveated_residual < 1:
            raise ConfigError(f"foveated_residual must be >= 1, got {self.foveated_residual}")
        if self.foveated_quant_block_size < 2:
            raise ConfigError(
                f"foveated_quant_block_size must be >= 2, got {self.foveated_quant_block_size}"
            )
        if self.foveated_compression == "int8" and self.capacity is not None:
            raise ConfigError(
                "foveated_compression='int8' keeps every token (lossless occupancy); "
                "leave capacity/keep_ratio unset instead of bounding it"
            )
        if self.cache_backend != "stream_quant" and (
            self.quant_block_size != 32 or self.quant_residual != 32
        ):
            raise ConfigError(
                "quant_block_size / quant_residual require cache_backend='stream_quant'"
            )
        if self.quant_block_size < 1 or self.quant_residual < 1:
            raise ConfigError("quant_block_size and quant_residual must be >= 1")
        if self.cache_backend != "reference" and (
            self.controller is not None
            or self.adaptive_eviction
            or self.device_budget_mb is not None
            or self.prefetch_policy is not None
            or self.compressor is not None
        ):
            raise ConfigError(
                f"cache_backend={self.cache_backend!r} does not support controller, "
                "adaptive_eviction, device_budget_mb, prefetch_policy or compressor; "
                "use cache_backend='reference' for those mechanisms"
            )
        if self.adaptive_eviction and self.device_budget_mb is None:
            # The monitor measures observed device bytes against a device-wide
            # ceiling; without one there is nothing to compare the observation
            # to. ``memory_budget_mb`` is deliberately not accepted here: it
            # derives the initial capacity, so measuring against it could never
            # tighten (capacity already equals tokens_for_bytes(budget)).
            raise ConfigError(
                "adaptive_eviction needs a device byte budget to measure pressure "
                "against: set device_budget_mb"
            )
        if self.attention_sinks < 0:
            raise ConfigError(f"attention_sinks must be >= 0, got {self.attention_sinks}")
        if self.batch_size < 1:
            raise ConfigError(f"batch_size must be >= 1, got {self.batch_size}")
        if self.max_new_tokens < 0:
            raise ConfigError(f"max_new_tokens must be >= 0, got {self.max_new_tokens}")
        if self.quality_metric not in {"perplexity", "needle_retrieval"}:
            raise ConfigError(
                f"quality_metric must be 'perplexity' or 'needle_retrieval', "
                f"got {self.quality_metric!r}"
            )
        if self.needle_length < 1:
            raise ConfigError(f"needle_length must be >= 1, got {self.needle_length}")
        if not 0.0 <= self.needle_depth <= 1.0:
            raise ConfigError(f"needle_depth must be in [0, 1], got {self.needle_depth}")
        if self.quality_chunk_size < 1:
            raise ConfigError(f"quality_chunk_size must be >= 1, got {self.quality_chunk_size}")

        if self.capacity_schedule is not None:
            from uniqkache.allocation.registry import (
                available_allocation_strategies,
                resolve_allocation_strategy_name,
            )

            canonical_schedule = resolve_allocation_strategy_name(self.capacity_schedule)
            if canonical_schedule not in available_allocation_strategies():
                raise ConfigError(
                    f"unknown capacity_schedule {self.capacity_schedule!r}. "
                    f"Available: {', '.join(available_allocation_strategies())}"
                )
            self.capacity_schedule = canonical_schedule

        # Resolve the policy name early so a typo fails before any model loads.
        try:
            self.policy = resolve_name(self.policy)
            if self.policy not in available_policies():
                raise ConfigError(
                    f"unknown policy {self.policy!r}. Available: {', '.join(available_policies())}"
                )
            if self.policy_kwargs:
                from uniqkache.policies import build_policy

                build_policy(self.policy, **self.policy_kwargs)
        except ConfigError:
            raise
        except Exception as exc:
            raise ConfigError(str(exc)) from exc

        if self.resolved_capacity is not None and self.attention_sinks > self.resolved_capacity:
            raise ConfigError(
                f"attention_sinks {self.attention_sinks} exceeds the resolved capacity "
                f"{self.resolved_capacity}; the protected tokens would leave no room "
                "for any evictable token"
            )
        if self.policy == "full_cache" and budget_fields:
            raise ConfigError(
                "full_cache is an unbounded reference; token-budget fields are not allowed"
            )
        if (
            self.policy != "full_cache"
            and self.resolved_capacity is None
            and self.memory_budget_mb is None
            and not (
                self.cache_backend == "foveated"
                and self.foveated_compression == "int8"
            )
        ):
            raise ConfigError(
                f"policy {self.policy!r} evicts, but no budget was given. Set "
                "keep_ratio, capacity or memory_budget_mb, or use policy 'full_cache'."
            )

    @property
    def resolved_capacity(self) -> int | None:
        """The token budget this run will actually use."""
        if self.capacity is not None:
            return self.capacity
        if self.keep_ratio is not None:
            return max(1, int(self.context_length * self.keep_ratio))
        return None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["resolved_capacity"] = self.resolved_capacity
        return data

    def with_overrides(self, **kwargs: Any) -> RunSpec:
        """Return a copy with fields replaced, re-validating the result."""
        return replace(self, **kwargs)


@dataclass
class ExperimentConfig:
    """A named collection of runs."""

    name: str
    runs: list[RunSpec]
    description: str = ""

    def __post_init__(self) -> None:
        if not self.runs:
            raise ConfigError(f"experiment {self.name!r} contains no runs")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExperimentConfig:
        """Parse an experiment config, reporting unknown keys."""
        known = {"name", "runs", "description"}
        unknown = set(data) - known
        if unknown:
            raise ConfigError(
                f"unknown top-level key(s) {sorted(unknown)} in experiment config. "
                f"Expected any of: {sorted(known)}"
            )
        if "runs" not in data:
            raise ConfigError("experiment config must contain a 'runs' list")

        runs: list[RunSpec] = []
        spec_fields = set(RunSpec.__dataclass_fields__)  # type: ignore[attr-defined]
        # `resolved_capacity` is emitted by RunSpec.to_dict() as a convenience
        # for records but is derived, not an input, so it is accepted and
        # ignored on the way back in.
        derived = {"resolved_capacity"}
        for index, raw in enumerate(data["runs"]):
            if not isinstance(raw, dict):
                raise ConfigError(f"runs[{index}] must be an object, got {type(raw).__name__}")
            extra = set(raw) - spec_fields - derived
            if extra:
                raise ConfigError(
                    f"runs[{index}] has unknown key(s) {sorted(extra)}. "
                    f"Valid keys: {sorted(spec_fields)}"
                )
            runs.append(RunSpec(**{k: v for k, v in raw.items() if k in spec_fields}))

        return cls(
            name=data.get("name", "unnamed"),
            runs=runs,
            description=data.get("description", ""),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "runs": [run.to_dict() for run in self.runs],
        }


def load_config(path: str | Path) -> ExperimentConfig:
    """Load an experiment config from JSON.

    Raises
    ------
    ConfigError
        If the file is missing, malformed, or fails validation.
    """
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"config file not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigError(f"{path}: invalid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be an object, got {type(data).__name__}")

    config = ExperimentConfig.from_dict(data)
    _log.info("loaded experiment %r with %d run(s) from %s", config.name, len(config.runs), path)
    return config


def percent_sweep(
    *,
    model: str,
    policy: str,
    context_length: int,
    ratios: tuple[float, ...] = (1.0, 0.75, 0.5, 0.25, 0.1),
    attention_sinks: int = 4,
    **kwargs: Any,
) -> ExperimentConfig:
    """Build the standard retention-ratio sweep.

    Produces one run per ratio, which is the sweep the project's research plan
    calls for. ``attention_sinks`` is applied only to bounded runs: a full cache
    has nothing to protect, and setting sinks there would record a meaningless
    non-zero value.
    """
    runs: list[RunSpec] = []
    full_cache_kwargs = dict(kwargs)
    full_cache_kwargs.pop("policy_kwargs", None)
    for ratio in ratios:
        if ratio >= 1.0:
            runs.append(
                RunSpec(
                    model=model,
                    policy="full_cache",
                    context_length=context_length,
                    attention_sinks=0,
                    **full_cache_kwargs,
                )
            )
        else:
            runs.append(
                RunSpec(
                    model=model,
                    policy=policy,
                    context_length=context_length,
                    keep_ratio=ratio,
                    attention_sinks=attention_sinks,
                    **kwargs,
                )
            )
    return ExperimentConfig(
        name=f"{policy}-retention-sweep",
        description=(
            f"Retention ratio sweep for {policy} at context {context_length}. "
            "Ratio 1.0 is the full-cache reference."
        ),
        runs=runs,
    )


__all__ = [
    "ExperimentConfig",
    "RunSpec",
    "load_config",
    "percent_sweep",
]
