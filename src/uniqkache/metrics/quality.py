"""Quality measurement.

The rule this module exists to enforce
--------------------------------------
A memory or latency improvement is only a *result* if the quality cost is
measured. "We reduced KV memory by 4x" is not a finding; "we reduced KV memory
by 4x and perplexity rose from 12.4 to 13.1" is. Every evaluator here returns a
:class:`QualityResult` that carries its own caveat, so a number cannot be lifted
out of context and quoted on its own.

On randomly-initialised models
------------------------------
The synthetic backend has random weights. Running perplexity on it produces a
number, and that number is **not** model quality. It is, however, a valid
*diagnostic of the cache*: if a policy discards information the model was using,
perplexity on that same random model must get worse. So the measurement is
useful for detecting that a policy destroys information, and useless as evidence
about language modelling.

:class:`QualityResult` marks this explicitly via ``is_interpretable``, and
:func:`uniqkache.metrics.record.validate_record` flags any record that reports
such a number as model quality.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn.functional as F

from uniqkache.cache.kv_cache import KVCache
from uniqkache.metrics.cache_trace import (
    CacheActionTrace,
    ReplayReport,
    attach_action_trace,
    replay_action,
    token_prefix_hash,
)
from uniqkache.models.base import LanguageModel
from uniqkache.utils.device import resolve_device
from uniqkache.utils.errors import BackendError
from uniqkache.utils.logging import get_logger

_log = get_logger(__name__)

RANDOM_WEIGHT_CAVEAT = (
    "measured on a randomly-initialised model. Valid as a diagnostic of cache "
    "behaviour (information loss must worsen it) but NOT valid as model quality. "
    "Do not quote as a language-modelling result."
)


def _absorb_attention(
    cache: KVCache,
    weights: list[torch.Tensor] | None,
    *,
    num_queries: int,
) -> None:
    """Feed per-layer attention weights into the cache's signal bookkeeping.

    Mirrors :meth:`uniqkache.runtime.generation.GenerationEngine._absorb_attention`,
    so a policy sees the same signals during the quality pass as during
    generation. If it did not, the quality number would describe a policy that
    was never run -- which is precisely what happened before this existed; see
    ``docs/research.md``, F13.

    ``mode`` follows the chunk: more than one query position is a prefill-like
    chunk and every query's attention counts, while a single query is a decode
    step and only the last query's attention is meaningful.
    """
    if weights is None:
        return
    mode = "all_queries" if num_queries > 1 else "last_query"
    for layer_idx, layer_weights in enumerate(weights):
        try:
            cache.note_attention(layer_idx, layer_weights, mode=mode)
        except Exception as exc:
            # Deliberately broad, and deliberately not silent: a length mismatch
            # means the policy's view of the cache and the attention tensor
            # disagree. That is a correctness problem, so it is reported rather
            # than continuing with stale signals.
            _log.warning(
                "could not record attention for layer %d during quality evaluation "
                "(%s); an attention-based policy will score this layer from stale "
                "signals and the quality number will not describe that policy",
                layer_idx,
                exc,
            )


@dataclass
class QualityResult:
    """A quality measurement together with what it does and does not mean."""

    metric: str
    value: float | None
    num_tokens: int
    is_interpretable: bool
    caveat: str = ""
    details: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def summary(self) -> str:
        if self.value is None:
            return f"{self.metric}: not measured"
        flag = "" if self.is_interpretable else "  [NOT INTERPRETABLE AS MODEL QUALITY]"
        return f"{self.metric}={self.value:.4f} (n={self.num_tokens}){flag}"


def _model_has_random_weights(model: object) -> bool:
    """Whether a model advertises that its weights are random."""
    return bool(getattr(model, "weights_are_random", False))


def random_token_ids(
    vocab_size: int, length: int, seed: int = 0, *, batch_size: int = 1
) -> torch.Tensor:
    """Deterministic pseudo-random token ids of shape ``[batch_size, length]``.

    Used to build a workload of a given length without a dataset or a tokenizer.
    Deterministic from ``seed`` so that two cache policies are evaluated on
    byte-identical inputs, which is what makes their quality numbers comparable.
    """
    if vocab_size < 1:
        raise BackendError(f"vocab_size must be >= 1, got {vocab_size}")
    if length < 1:
        raise BackendError(f"length must be >= 1, got {length}")
    if batch_size < 1:
        raise BackendError(f"batch_size must be >= 1, got {batch_size}")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randint(0, vocab_size, (batch_size, length), generator=generator)


def _chunk_ends(seq_len: int, chunk_size: int, chunk_sizes: list[int] | None) -> list[int]:
    """Causal chunk boundaries; ``chunk_sizes`` pins exact step boundaries."""
    ends: list[int] = []
    start = 0
    if chunk_sizes is None:
        while start < seq_len:
            end = min(start + chunk_size, seq_len)
            if end <= start:
                break
            ends.append(end)
            start = end
    else:
        for size in chunk_sizes:
            if start >= seq_len:
                break
            end = min(start + max(1, int(size)), seq_len)
            if end <= start:
                break
            ends.append(end)
            start = end
    return ends


def _controller_step_on_prefix(
    cache: KVCache,
    controller: Any,
    trace: CacheActionTrace | None,
    device: str | torch.device | None,
) -> int:
    """Run one online controller decision on the teacher-forced prefix (issue #102).

    Only cache statistics from tokens already processed are visible; no future
    token or generated-token information is passed. Actions are recorded in
    ``trace`` with ``origin='controller'`` so replay can distinguish them from
    policy-driven evictions that happen automatically inside ``forward()``.
    """
    from uniqkache.controllers.types import ActionKind, ControllerState

    stats = cache.stats()
    capacity = cache.config.capacity_for_layer(0)
    if isinstance(capacity, list):
        capacity = capacity[0] if capacity else None
    dev = resolve_device(device)
    state = ControllerState(
        layer_idx=0,
        step=int(cache.step),
        num_tokens=int(cache.num_tokens(0)),
        capacity=capacity,
        device_bytes=int(stats.bytes_on_device),
        offloaded_bytes=int(stats.bytes_offloaded),
        device_byte_budget=controller.constraints.memory_budget_bytes,
        latency_budget_ms=controller.constraints.latency_budget_ms,
        recent_tpot_ms=None,
        num_layers=int(cache.num_layers),
        is_offloaded=bool(getattr(cache.store.layer(0), "is_offloaded", False)),
        can_offload=dev.type != "cpu",
    )
    decision = controller.decide(state)
    if trace is not None:
        trace.pending_detail = decision.reason
        trace.pending_origin = "controller"
    try:
        controller.apply(cache, decision)
    except Exception as exc:
        if trace is not None:
            trace.record(
                cache=cache,
                step=int(cache.step),
                action=decision.kind.value,
                scope=(
                    f"layer:{decision.layer_idx}"
                    if isinstance(decision.layer_idx, int)
                    else "all_layers"
                ),
                config={"origin": "controller", "reason": decision.reason},
                result="rejected",
                detail=f"{type(exc).__name__}: {exc}",
            )
    finally:
        if trace is not None:
            trace.pending_detail = ""
            trace.pending_origin = None
    return 1 if decision.kind is not ActionKind.RETAIN else 0


def perplexity(
    model: LanguageModel,
    input_ids: torch.Tensor,
    cache: KVCache | None = None,
    *,
    chunk_size: int = 1,
    device: str | torch.device | None = None,
    action_trace: CacheActionTrace | None = None,
    controller: Any = None,
    reset_cache: bool = True,
    chunk_sizes: list[int] | None = None,
) -> QualityResult:
    """Teacher-forced perplexity over ``input_ids``.

    Parameters
    ----------
    model:
        The model to evaluate.
    input_ids:
        ``[batch, seq]`` tokens. Scoring starts from the second token, since the
        first has no preceding context to predict it.
    cache:
        When provided, the sequence is fed through it incrementally so that the
        policy's eviction actually happens and its quality effect is measured.
        When ``None``, the sequence is scored in a single pass — the
        no-cache upper bound.
    chunk_size:
        Tokens per forward pass when a cache is used. ``1`` reproduces true
        streaming decode, which is the honest setting for a streaming policy.
        Larger values are faster but change when eviction occurs, so a result
        must record the value used.
    device:
        Device to synchronise against; informational only.
    action_trace:
        Optional :class:`~uniqkache.metrics.cache_trace.CacheActionTrace` to
        attach to ``cache``; every transformation executed during this pass is
        recorded with its causal token-prefix hash.
    controller:
        Optional adaptive controller. Consulted online at each causal chunk
        boundary on the teacher-forced prefix only (no future-token leakage).
    reset_cache:
        Default True. Set False to evaluate the *existing transformed cache*
        state without wiping it (e.g. after compression or offloading).
    chunk_sizes:
        Optional exact causal chunk sizes, overriding uniform ``chunk_size``.

    Returns
    -------
    QualityResult
        ``metric="perplexity"``. Lower is better. ``details`` carries
        ``quality_eval_mode`` to distinguish free-running generation quality,
        online teacher-forced controller evaluation and direct actual-state
        evaluation.
    """
    if input_ids.dim() != 2:
        raise BackendError(f"input_ids must be [batch, seq], got {tuple(input_ids.shape)}")
    if input_ids.shape[1] < 2:
        raise BackendError("perplexity needs at least 2 tokens to score any prediction")
    if chunk_size < 1:
        raise BackendError(f"chunk_size must be >= 1, got {chunk_size}")

    # An attention-based policy must be fed attention here, exactly as it is
    # during generation. Without this, `cum_attention` stays all-zero for the
    # whole quality pass, and every attention-based policy silently scores every
    # token equally -- which means the quality number describes a policy that
    # was never actually run. See docs/research.md, F13.
    record_attention = bool(
        cache is not None and cache.policy is not None and cache.policy.uses_attention
    )

    vocab_size = int(input_ids.max().item()) + 1
    total_loss = 0.0
    total_scored = 0
    trace: CacheActionTrace | None = None
    controller_actions = 0
    mode = "teacher_forced_perplexity"

    with torch.no_grad():
        if cache is None:
            logits, _ = model.forward(input_ids)
            vocab_size = logits.shape[-1]
            shifted_logits = logits[:, :-1, :].reshape(-1, vocab_size)
            targets = input_ids[:, 1:].reshape(-1)
            total_loss = float(F.cross_entropy(shifted_logits, targets, reduction="sum").item())
            total_scored = int(targets.numel())
        else:
            if reset_cache:
                cache.reset()
            trace = (
                attach_action_trace(cache, action_trace)
                if action_trace is not None
                else getattr(cache, "action_trace", None)
            )
            if controller is not None:
                mode = "teacher_forced_perplexity_online_controller"
            elif not reset_cache:
                mode = "teacher_forced_perplexity_actual_state"
            seq_len = int(input_ids.shape[1])
            ends = _chunk_ends(seq_len, chunk_size, chunk_sizes)
            start_offset = 0 if reset_cache else int(cache.num_tokens(0))
            previous_end = 0
            for end in ends:
                start = previous_end
                previous_end = end
                step = int(cache.step)
                if trace is not None:
                    trace.set_prefix(step, input_ids[:, :end])
                chunk = input_ids[:, start:end]
                with cache.defer_enforcement():
                    logits, weights = model.forward(
                        chunk, cache=cache, start_pos=start_offset + start, return_attention=record_attention
                    )
                    _absorb_attention(cache, weights, num_queries=end - start)
                if controller is not None:
                    controller_actions += _controller_step_on_prefix(
                        cache, controller, trace, device
                    )
                cache.advance()
                vocab_size = logits.shape[-1]

                # Logit at absolute position p predicts the token at p+1. So this
                # chunk can score tokens start+1 .. end, with the token at `end`
                # scored by the chunk's final logit. Nothing is double-counted
                # because the next chunk starts scoring at end+1.
                num_targets = min(end, seq_len - 1) - start
                if num_targets <= 0:
                    continue
                shifted_logits = logits[:, :num_targets, :].reshape(-1, vocab_size)
                targets = input_ids[:, start + 1 : start + 1 + num_targets].reshape(-1)
                total_loss += float(
                    F.cross_entropy(shifted_logits, targets, reduction="sum").item()
                )
                total_scored += int(targets.numel())

    if total_scored == 0:
        return QualityResult(
            metric="perplexity",
            value=None,
            num_tokens=0,
            is_interpretable=False,
            caveat="no token could be scored; the sequence was too short",
            details={"quality_eval_mode": mode},
        )

    mean_loss = total_loss / total_scored
    value = float(torch.exp(torch.tensor(mean_loss)).item())

    random_weights = _model_has_random_weights(model)
    return QualityResult(
        metric="perplexity",
        value=value,
        num_tokens=total_scored,
        is_interpretable=not random_weights,
        caveat=RANDOM_WEIGHT_CAVEAT if random_weights else "",
        details={
            "mean_cross_entropy": mean_loss,
            "chunk_size": chunk_size,
            "used_cache": cache is not None,
            "vocab_size": vocab_size,
            "quality_eval_mode": mode,
            "action_trace_sha256": trace.sha256() if trace is not None else None,
            "controller_actions": controller_actions,
            "reset_cache": reset_cache,
        },
    )


def evaluate_actual_path(
    model: LanguageModel,
    token_ids: torch.Tensor,
    cache: KVCache,
    trace: CacheActionTrace,
    *,
    chunk_sizes: list[int],
    device: str | torch.device | None = None,
) -> tuple[QualityResult, ReplayReport]:
    """Teacher-forced perplexity on the realized token sequence with trace replay.

    Quality is measured on a cache that undergoes the exact recorded
    transformations at the exact causal boundaries. Actions marked
    ``origin='policy'`` are produced automatically by the cache during
    ``forward()`` and are verified rather than re-executed; controller and
    post-hoc actions are replayed at their recorded step. Replay is refused if
    the token prefix hash or action boundary disagrees (issue #102).
    """
    replay = CacheActionTrace(mode="replay")
    attach_action_trace(cache, replay)
    actions_by_step: dict[int, list[Any]] = defaultdict(list)
    for action in trace.actions:
        actions_by_step[int(action.step)].append(action)

    seq_len = int(token_ids.shape[1])
    vocab_size = int(token_ids.max().item()) + 1
    total_loss = 0.0
    total_scored = 0
    record_attention = bool(cache.policy is not None and cache.policy.uses_attention)
    ends = _chunk_ends(seq_len, 1, chunk_sizes)

    def _refuse(reason: str, num_tokens: int) -> tuple[QualityResult, ReplayReport]:
        report = ReplayReport(False, len(replay.actions), reason, replay)
        result = QualityResult(
            metric="perplexity",
            value=None,
            num_tokens=num_tokens,
            is_interpretable=False,
            caveat=f"action-trace replay refused: {reason}",
            details={
                "quality_eval_mode": "teacher_forced_perplexity_replay_refused",
                "action_trace_sha256": trace.sha256(),
                "replay_verified": False,
                "replay_reason": reason,
            },
        )
        return result, report

    with torch.no_grad():
        previous_end = 0
        for end in ends:
            start = previous_end
            previous_end = end
            step = int(cache.step)
            replay.set_prefix(step, token_ids[:, :end])
            expected = trace.token_prefix_hashes.get(step)
            if expected is not None and expected != replay.token_prefix_hashes[step]:
                return _refuse(f"token prefix mismatch at step {step}", total_scored)
            chunk = token_ids[:, start:end]
            with cache.defer_enforcement():
                logits, weights = model.forward(
                    chunk, cache=cache, start_pos=start, return_attention=record_attention
                )
                _absorb_attention(cache, weights, num_queries=end - start)
            for action in actions_by_step.get(step, []):
                if action.config.get("origin") == "policy":
                    continue
                ok, reason = replay_action(cache, action, replay)
                if not ok:
                    return _refuse(reason, total_scored)
            cache.advance()
            vocab_size = logits.shape[-1]
            num_targets = min(end, seq_len - 1) - start
            if num_targets <= 0:
                continue
            shifted_logits = logits[:, :num_targets, :].reshape(-1, vocab_size)
            targets = token_ids[:, start + 1 : start + 1 + num_targets].reshape(-1)
            total_loss += float(F.cross_entropy(shifted_logits, targets, reduction="sum").item())
            total_scored += int(targets.numel())

    # Post-hoc actions (compression, offload/prefetch) executed after generation
    # are recorded at the final cache.step; replay them before comparing traces.
    final_step = int(cache.step)
    for action in actions_by_step.get(final_step, []):
        if action.config.get("origin") == "policy":
            continue
        ok, reason = replay_action(cache, action, replay)
        if not ok:
            return _refuse(reason, total_scored)

    ok, reason = trace.verify_compatible(replay, require_prefix=True)
    if not ok:
        return _refuse(reason, total_scored)

    mean_loss = total_loss / total_scored if total_scored else 0.0
    value = float(torch.exp(torch.tensor(mean_loss)).item()) if total_scored else None
    random_weights = _model_has_random_weights(model)
    result = QualityResult(
        metric="perplexity",
        value=value,
        num_tokens=total_scored,
        is_interpretable=not random_weights,
        caveat=RANDOM_WEIGHT_CAVEAT if random_weights else "",
        details={
            "mean_cross_entropy": mean_loss,
            "chunk_size": 1,
            "used_cache": True,
            "vocab_size": vocab_size,
            "quality_eval_mode": "teacher_forced_perplexity_replay",
            "action_trace_sha256": trace.sha256(),
            "replay_trace_sha256": replay.sha256(),
            "replay_verified": True,
            "chunk_sizes": chunk_sizes,
        },
    )
    return result, ReplayReport(True, len(replay.actions), reason, replay)


def exact_match(prediction: torch.Tensor, reference: torch.Tensor) -> float:
    """Fraction of positions where two equal-length token tensors agree.

    Returns a value in ``[0, 1]``. Raises on a shape mismatch rather than
    broadcasting, because silently comparing misaligned tensors is how a
    retrieval score becomes meaningless.
    """
    if prediction.shape != reference.shape:
        raise BackendError(
            f"exact_match requires identical shapes, got {tuple(prediction.shape)} "
            f"and {tuple(reference.shape)}"
        )
    if prediction.numel() == 0:
        return 0.0
    return float((prediction == reference).float().mean().item())


def needle_retrieval(
    model: LanguageModel,
    *,
    haystack_length: int,
    needle: torch.Tensor,
    vocab_size: int,
    depth: float = 0.5,
    seed: int = 0,
    cache: KVCache | None = None,
    controller: Any = None,
    action_trace: CacheActionTrace | None = None,
) -> QualityResult:
    """Measure whether the model can retrieve an inserted token sequence.

    A synthetic long-context retrieval task: filler tokens fill a context of
    ``haystack_length``, the ``needle`` is inserted at a relative ``depth``, and
    the model must reproduce the needle from the last position.

    Parameters
    ----------
    model:
        Model to evaluate.
    haystack_length:
        Total context length including the needle.
    needle:
        ``[batch_size, k]`` token ids to insert and then attempt to recover.
    vocab_size:
        Vocabulary size for generating filler.
    depth:
        Where in the haystack to insert the needle, as a fraction in ``[0, 1]``.
        ``0.0`` is the very beginning, ``1.0`` the very end.
    seed:
        Filler seed. Fixed so two policies see identical contexts.
    cache:
        Optional cache; when supplied the policy's eviction is exercised, which
        is the point — a policy that evicts the needle should fail this task.

    Returns
    -------
    QualityResult
        ``metric="needle_retrieval"``. Higher is better, in ``[0, 1]``.

    Notes
    -----
    On a randomly-initialised model this measures chance-level behaviour and is
    flagged as not interpretable. Its value there is as a *negative control*: it
    demonstrates the harness runs and that a policy which evicts the needle
    cannot score well by accident.
    """
    if not 0.0 <= depth <= 1.0:
        raise BackendError(f"depth must be in [0, 1], got {depth}")
    if needle.ndim != 2 or needle.shape[0] < 1:
        raise BackendError("needle must have shape [batch_size, length] with batch_size >= 1")
    batch_size = int(needle.shape[0])
    needle_len = int(needle.shape[1])
    if needle_len < 1:
        raise BackendError("needle must contain at least one token")
    if haystack_length < needle_len + 2:
        raise BackendError(
            f"haystack_length {haystack_length} is too short for a {needle_len}-token "
            "needle plus context"
        )

    filler = random_token_ids(vocab_size, haystack_length, seed=seed, batch_size=batch_size)
    # The needle may live on another device (the runner pins it to the model's
    # device); the haystack adopts the needle's device so the concatenation and
    # the forward pass see one device.
    filler = filler.to(needle.device)
    insert_at = int(depth * (haystack_length - needle_len))
    insert_at = max(0, min(insert_at, haystack_length - needle_len))
    context = torch.cat(
        [
            filler[:, :insert_at],
            needle.to(dtype=filler.dtype),
            filler[:, insert_at + needle_len :],
        ],
        dim=1,
    )

    with torch.no_grad():
        trace: CacheActionTrace | None = None
        if cache is not None:
            cache.reset()
            trace = (
                attach_action_trace(cache, action_trace)
                if action_trace is not None
                else getattr(cache, "action_trace", None)
            )
            record_attention = cache.policy is not None and cache.policy.uses_attention
            with cache.defer_enforcement():
                logits, weights = model.forward(
                    context, cache=cache, start_pos=0, return_attention=record_attention
                )
                _absorb_attention(cache, weights, num_queries=context.shape[1])
            if controller is not None:
                _controller_step_on_prefix(cache, controller, trace, cache.config.device)
                if trace is not None:
                    trace.set_prefix(int(cache.step), context)
            cache.advance()
        else:
            logits, _ = model.forward(context)

        # Greedy continuation from the final position, for as many tokens as the
        # needle is long. This is free-running generation quality, distinct from
        # teacher-forced perplexity (issue #102).
        generated = [logits[:, -1, :].argmax(dim=-1, keepdim=True)]
        position = context.shape[1]
        for _ in range(needle_len - 1):
            if cache is not None:
                with cache.defer_enforcement():
                    step_logits, weights = model.forward(
                        generated[-1],
                        cache=cache,
                        start_pos=position,
                        return_attention=record_attention,
                    )
                    _absorb_attention(cache, weights, num_queries=1)
                if controller is not None:
                    _controller_step_on_prefix(cache, controller, trace, cache.config.device)
                    if trace is not None:
                        trace.set_prefix(
                            int(cache.step), torch.cat([context] + generated, dim=1)
                        )
                cache.advance()
            else:
                raise BackendError(
                    "needle_retrieval without a cache can only score a 1-token needle; "
                    "supply a cache for multi-token needles"
                )
            generated.append(step_logits[:, -1, :].argmax(dim=-1, keepdim=True))
            position += 1

        prediction = torch.cat(generated, dim=1)

    score = exact_match(prediction, needle.to(dtype=prediction.dtype))
    random_weights = _model_has_random_weights(model)

    return QualityResult(
        metric="needle_retrieval",
        value=score,
        num_tokens=batch_size * haystack_length,
        is_interpretable=not random_weights,
        caveat=(
            RANDOM_WEIGHT_CAVEAT
            if random_weights
            else (
                "single-sample retrieval. One sample cannot distinguish a policy that "
                "reliably loses the needle from one that loses it by chance; report a "
                "mean over many seeds before drawing conclusions."
            )
        ),
        details={
            "haystack_length": haystack_length,
            "batch_size": batch_size,
            "needle_length": needle_len,
            "depth": depth,
            "seed": seed,
            "predicted": prediction.reshape(-1).tolist(),
            "expected": needle.reshape(-1).tolist(),
            "quality_eval_mode": (
                "needle_free_running_online_controller"
                if controller is not None
                else "needle_free_running"
            ),
            "action_trace_sha256": trace.sha256() if trace is not None else None,
        },
    )


__all__ = [
    "RANDOM_WEIGHT_CAVEAT",
    "QualityResult",
    "evaluate_actual_path",
    "exact_match",
    "needle_retrieval",
    "perplexity",
    "random_token_ids",
]
