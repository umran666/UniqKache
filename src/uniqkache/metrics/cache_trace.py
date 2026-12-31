"""Deterministic, versioned cache-action execution trace (issue #102).

Why this module exists
----------------------
A benchmark record can report ``controller_trace`` (what the controller
*decided*) and ``cache_bytes_total`` (the cache's footprint at the end), yet
still say nothing about *which cache transformations actually executed*, in
what order, or whether they succeeded. Worse, quality used to be evaluated on a
brand-new cache that never saw those actions. That made controller-driven
memory savings unpriceable: a destructive eviction could appear in the latency
column while perplexity was measured on an untouched cache.

:class:`CacheActionTrace` closes that gap. It records one entry per cache
transformation with an execution id, causal step, layer scope, action kind and
config, logical and physical bytes before/after, actual result
(``applied`` / ``no-op`` / ``rejected``), cache-state version, and a SHA256
hash of the token prefix that was visible when the action executed. The trace
is serialisable with a deterministic SHA256 that **excludes wall-clock
timestamps**, so two runs with the same causal sequence and actions hash
identically.

:func:`attach_action_trace` wraps a cache's mutating methods on its instance,
so every execution path (policy eviction, ``defer_enforcement``, pressure
monitor, controller ``apply``, post-hoc compression, tier offload/prefetch)
lands in one trace without modifying cache implementations.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

import torch

from uniqkache.utils.device import current_memory_bytes, peak_memory_bytes, resolve_device
from uniqkache.utils.errors import UniqKacheError

TRACE_SCHEMA_VERSION = "1.0.0"

_APPLIED = "applied"
_NOOP = "no-op"
_REJECTED = "rejected"
_RESULTS = {_APPLIED, _NOOP, _REJECTED}
_TRACED_METHODS = (
    "evict",
    "enforce_capacity",
    "compress",
    "offload",
    "prefetch",
    "set_capacity",
)


class CacheTraceError(UniqKacheError):
    """Raised when a trace cannot be replayed or verified against its prefix."""


def _canonical_json(value: Any) -> str:
    """Canonical, deterministic JSON representation (no timestamps)."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def token_prefix_hash(token_ids: torch.Tensor) -> str:
    """SHA256 of the exact causal token prefix (batch 0, all positions)."""
    ids = token_ids.detach().to(device="cpu", dtype=torch.long).reshape(-1)
    return _sha256_text(json.dumps(ids.tolist(), separators=(",", ":")))


def _json_safe(value: Any) -> Any:
    """Convert an argument into a deterministic, JSON-serialisable config value."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, torch.Tensor):
        return {"shape": list(value.shape), "dtype": str(value.dtype)}
    if isinstance(value, torch.dtype):
        return str(value)
    if isinstance(value, torch.device):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if hasattr(value, "value"):  # Enum
        return value.value
    return str(value)


def _physical_snapshot(device: torch.device) -> tuple[int | None, int | None]:
    return current_memory_bytes(device), peak_memory_bytes(device)


@dataclass(frozen=True)
class CacheAction:
    """One executed (or attempted) cache transformation.

    ``bytes_before`` / ``bytes_after`` are logical resident cache bytes;
    ``physical_bytes_before`` / ``physical_bytes_after`` and
    ``peak_scratch_bytes`` capture allocated HBM and peak temporary
    dequantisation scratch on CUDA (``None`` on CPU, never ``0``).
    """

    action_id: int
    step: int
    order: int
    scope: str
    action: str
    config: dict[str, Any]
    bytes_before: int
    bytes_after: int
    result: str
    cache_state_version: int
    token_prefix_hash: str | None = None
    units: int = 0
    detail: str = ""
    physical_bytes_before: int | None = None
    physical_bytes_after: int | None = None
    peak_scratch_bytes: int | None = None

    def __post_init__(self) -> None:
        if self.result not in _RESULTS:
            raise CacheTraceError(f"invalid action result {self.result!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CacheAction:
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass
class CacheActionTrace:
    """Ordered, versioned, timestamp-free trace of cache actions."""

    schema_version: str = TRACE_SCHEMA_VERSION
    actions: list[CacheAction] = field(default_factory=list)
    token_prefix_hashes: dict[int, str] = field(default_factory=dict)
    state_version: int = 0
    mode: str = "execution"

    def set_prefix(self, step: int, token_ids: torch.Tensor) -> str:
        """Record the causal token prefix visible at ``step``."""
        digest = token_prefix_hash(token_ids)
        self.token_prefix_hashes[int(step)] = digest
        return digest

    def record(
        self,
        *,
        cache: Any,
        step: int,
        action: str,
        scope: str = "cache",
        config: dict[str, Any] | None = None,
        units: int = 0,
        result: str = _APPLIED,
        detail: str = "",
        bytes_before: int | None = None,
        bytes_after: int | None = None,
        physical_bytes_before: int | None = None,
        physical_bytes_after: int | None = None,
        peak_scratch_bytes: int | None = None,
    ) -> CacheAction:
        if result not in _RESULTS:
            raise CacheTraceError(f"invalid action result {result!r}")
        store = getattr(cache, "store", None)
        if bytes_before is None and store is not None:
            bytes_before = int(store.bytes_on_device())
        if bytes_after is None:
            bytes_after = bytes_before if store is None else int(store.bytes_on_device())
        if result == _APPLIED and (units > 0 or bytes_after != bytes_before):
            self.state_version += 1
        entry = CacheAction(
            action_id=len(self.actions),
            step=int(step),
            order=len(self.actions),
            scope=scope,
            action=action,
            config=dict(sorted((config or {}).items())),
            bytes_before=int(bytes_before or 0),
            bytes_after=int(bytes_after or 0),
            result=result,
            cache_state_version=self.state_version,
            token_prefix_hash=self.token_prefix_hashes.get(int(step)),
            units=int(units),
            detail=detail,
            physical_bytes_before=physical_bytes_before,
            physical_bytes_after=physical_bytes_after,
            peak_scratch_bytes=peak_scratch_bytes,
        )
        self.actions.append(entry)
        return entry

    def boundary_signature(self) -> list[dict[str, Any]]:
        """Causal boundary + action signature used to validate replay."""
        return [
            {
                "action_id": a.action_id,
                "step": a.step,
                "scope": a.scope,
                "action": a.action,
                "result": a.result,
                "token_prefix_hash": a.token_prefix_hash,
                "cache_state_version": a.cache_state_version,
            }
            for a in self.actions
        ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "mode": self.mode,
            "state_version": self.state_version,
            "token_prefix_hashes": {
                str(k): self.token_prefix_hashes[k]
                for k in sorted(self.token_prefix_hashes)
            },
            "actions": [a.to_dict() for a in self.actions],
            "sha256": self.sha256(),
        }

    def sha256(self) -> str:
        """Deterministic SHA256 of the trace. No wall-clock timestamps."""
        payload = {
            "schema_version": self.schema_version,
            "mode": self.mode,
            "state_version": self.state_version,
            "token_prefix_hashes": {
                str(k): self.token_prefix_hashes[k]
                for k in sorted(self.token_prefix_hashes)
            },
            "actions": [a.to_dict() for a in self.actions],
        }
        return _sha256_text(_canonical_json(payload))

    def verify_compatible(
        self, other: CacheActionTrace, *, require_prefix: bool = True
    ) -> tuple[bool, str]:
        """Check whether ``other`` can replay this trace on the same token sequence."""
        if self.schema_version != other.schema_version:
            return False, "trace schema version mismatch"
        if len(self.actions) != len(other.actions):
            return False, "action count mismatch"
        for a, b in zip(self.actions, other.actions):
            if a.action_id != b.action_id or a.step != b.step or a.order != b.order:
                return False, f"action boundary mismatch at id {a.action_id}"
            if a.scope != b.scope or a.action != b.action:
                return False, f"action/scope mismatch at id {a.action_id}"
            if a.result != b.result:
                return False, f"action result mismatch at id {a.action_id} ({a.result} vs {b.result})"
            if require_prefix and a.token_prefix_hash and b.token_prefix_hash:
                if a.token_prefix_hash != b.token_prefix_hash:
                    return False, f"token prefix mismatch at action id {a.action_id}"
            elif require_prefix and a.token_prefix_hash is None:
                return False, f"missing token prefix hash at action id {a.action_id}"
        return True, "compatible"

    def __len__(self) -> int:
        return len(self.actions)


def _method_config(name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
    if name == "set_capacity":
        return {"capacity": _json_safe(args[0] if args else kwargs.get("capacity"))}
    if name == "compress":
        return {"method": _json_safe(kwargs.get("method"))}
    if name == "offload":
        return {
            "target": _json_safe(args[0] if args else kwargs.get("target", "cpu")),
            "keep_resident": _json_safe(kwargs.get("keep_resident")),
        }
    if name == "prefetch":
        return {
            "target": _json_safe(kwargs.get("device")),
            "tokens": _json_safe(kwargs.get("tokens")),
        }
    if name == "evict":
        return {
            "indices": "provided" if kwargs.get("indices") is not None else None,
            "keep": "provided" if kwargs.get("keep") is not None else None,
        }
    return {}


def _method_scope(
    name: str, args: tuple[Any, ...], kwargs: dict[str, Any], cache: Any
) -> str:
    layer_idx = kwargs.get("layer_idx")
    if layer_idx is None and args:
        layer_idx = args[0]
    if isinstance(layer_idx, int) and not isinstance(layer_idx, bool):
        return f"layer:{layer_idx}"
    if name == "enforce_capacity" and (args or "layer_idx" in kwargs):
        return "layer:0" if layer_idx is None else f"layer:{layer_idx}"
    return "all_layers"


def _make_traced(
    cache: Any,
    trace: CacheActionTrace,
    name: str,
    original: Callable[..., Any],
) -> Callable[..., Any]:
    device = resolve_device(getattr(cache.config, "device", "cpu"))
    is_cuda = device.type == "cuda" and torch.cuda.is_available()

    def wrapped(*args: Any, **kwargs: Any) -> Any:
        if name == "enforce_capacity" and getattr(cache.config, "capacity", None) is None:
            # Unbounded cache has no budget to enforce; calling enforce_capacity
            # is not a cache action and must not pollute a no-action trace.
            return original(*args, **kwargs)
        store = getattr(cache, "store", None)
        before_bytes = int(store.bytes_on_device()) if store is not None else 0
        phys_before, _ = _physical_snapshot(device) if is_cuda else (None, None)
        if is_cuda:
            try:
                torch.cuda.reset_peak_memory_stats(device)
            except Exception:
                pass
        detail = getattr(trace, "pending_detail", "")
        trace.pending_detail = ""
        origin = getattr(trace, "pending_origin", None)
        trace.pending_origin = None
        if origin is None:
            origin = "policy" if name in {"evict", "enforce_capacity"} else "posthoc"
        cfg = _method_config(name, args, kwargs)
        cfg["origin"] = origin
        units = 0
        result = _APPLIED
        try:
            value = original(*args, **kwargs)
            if isinstance(value, int):
                units = value
            after_bytes = int(store.bytes_on_device()) if store is not None else before_bytes
            phys_after, peak = _physical_snapshot(device) if is_cuda else (None, None)
            scratch = None
            if is_cuda and phys_before is not None and phys_after is not None and peak is not None:
                scratch = max(0, int(peak) - max(phys_before, phys_after))
            if units == 0 and after_bytes == before_bytes and name != "set_capacity":
                result = _NOOP
            elif name == "set_capacity" and after_bytes == before_bytes:
                result = _NOOP
        except Exception as exc:
            after_bytes = int(store.bytes_on_device()) if store is not None else before_bytes
            phys_after, peak = _physical_snapshot(device) if is_cuda else (None, None)
            scratch = None
            if is_cuda and phys_before is not None and phys_after is not None and peak is not None:
                scratch = max(0, int(peak) - max(phys_before, phys_after))
            result = _REJECTED
            detail = (detail + " " if detail else "") + f"{type(exc).__name__}: {exc}"
            trace.record(
                cache=cache,
                step=getattr(cache, "step", 0),
                action=name,
                scope=_method_scope(name, args, kwargs, cache),
                config=cfg,
                units=0,
                result=result,
                detail=detail,
                bytes_before=before_bytes,
                bytes_after=after_bytes,
                physical_bytes_before=phys_before,
                physical_bytes_after=phys_after,
                peak_scratch_bytes=scratch,
            )
            raise
        trace.record(
            cache=cache,
            step=getattr(cache, "step", 0),
            action=name,
            scope=_method_scope(name, args, kwargs, cache),
            config=cfg,
            units=units,
            result=result,
            detail=detail,
            bytes_before=before_bytes,
            bytes_after=after_bytes,
            physical_bytes_before=phys_before,
            physical_bytes_after=phys_after,
            peak_scratch_bytes=scratch,
        )
        return value

    return wrapped


def physical_cache_stats(cache: Any) -> tuple[int | None, int | None, int | None]:
    """Return ``(allocated, peak, max_dequant_scratch)`` for a cache (issue #103).

    On CPU returns ``(None, None, None)``. ``max_dequant_scratch`` is the
    largest peak HBM growth above the final allocation observed during traced
    cache transformations; ``None`` when no transformations were traced.
    """
    store = getattr(cache, "store", None)
    device = getattr(store, "device", None)
    snapshot = _physical_snapshot(resolve_device(device))
    if snapshot[0] is None:
        return None, None, None
    trace = getattr(cache, "action_trace", None)
    scratch: int | None = None
    if trace is not None and getattr(trace, "actions", None):
        scratch = max((a.peak_scratch_bytes or 0 for a in trace.actions), default=0)
    return snapshot[0], snapshot[1], scratch


def attach_action_trace(cache: Any, trace: CacheActionTrace | None = None) -> CacheActionTrace:
    """Attach a trace, wrapping mutating cache methods on this instance only.

    Idempotent: calling it twice returns the existing trace and does not nest
    wrappers. Replay uses :func:`replay_trace` on a fresh cache with the same
    constructor arguments.
    """
    existing = getattr(cache, "action_trace", None)
    if existing is not None and getattr(cache, "_action_trace_attached", False):
        return existing
    trace = trace if trace is not None else CacheActionTrace()
    cache.action_trace = trace
    for name in _TRACED_METHODS:
        original = getattr(cache, name, None)
        if callable(original):
            setattr(cache, name, _make_traced(cache, trace, name, original))
    cache._action_trace_attached = True
    return trace


def replay_action(
    cache: Any, action: CacheAction, replay: CacheActionTrace
) -> tuple[bool, str]:
    """Execute one recorded action on ``cache`` and record it into ``replay``.

    Used both by :func:`replay_trace` and by interleaved quality evaluation,
    where actions must fire at the exact causal token boundaries.
    """
    if action.token_prefix_hash is not None:
        observed = replay.token_prefix_hashes.get(action.step)
        if observed is None:
            return False, f"no token prefix hash recorded for step {action.step}"
        if observed != action.token_prefix_hash:
            return False, f"token prefix mismatch at step {action.step}"
    attach_action_trace(cache, replay)
    if action.result == _REJECTED:
        replay.record(
            cache=cache,
            step=action.step,
            action=action.action,
            scope=action.scope,
            config=action.config,
            result=_REJECTED,
            detail="rejected in original trace, not re-executed",
        )
        return True, "rejected-recorded"
    if action.result == _NOOP:
        replay.record(
            cache=cache,
            step=action.step,
            action=action.action,
            scope=action.scope,
            config=action.config,
            result=_NOOP,
            detail="no-op in original trace, not re-executed",
        )
        return True, "noop-recorded"

    method = getattr(cache, action.action, None)
    if not callable(method):
        return False, f"unknown cache action {action.action!r}; replay refused"
    cfg = action.config
    kwargs: dict[str, Any] = {}
    if action.action == "set_capacity":
        pos = (cfg["capacity"],)
    elif action.action == "compress":
        pos = ()
        if cfg.get("method") is not None:
            kwargs["method"] = cfg["method"]
    elif action.action == "offload":
        pos = (cfg.get("target", "cpu"),)
        if cfg.get("keep_resident") is not None:
            kwargs["keep_resident"] = cfg["keep_resident"]
    elif action.action == "prefetch":
        pos = ()
        if cfg.get("device") is not None:
            kwargs["device"] = cfg["device"]
        if cfg.get("tokens") is not None:
            kwargs["tokens"] = cfg["tokens"]
    elif action.action == "evict":
        pos = ()
        if cfg.get("indices") == "provided":
            return False, "explicit-index eviction cannot be replayed from config"
    else:
        pos = ()
    if action.scope.startswith("layer:") and action.action != "evict":
        kwargs["layer_idx"] = int(action.scope.split(":", 1)[1])
    try:
        method(*pos, **kwargs)
    except Exception as exc:
        return False, f"replay of action {action.action_id} failed: {type(exc).__name__}: {exc}"
    return True, "applied"


@dataclass
class ReplayReport:
    """Outcome of replaying a recorded action trace onto a fresh cache."""

    verified: bool
    replayed: int
    reason: str
    replay_trace: CacheActionTrace


def replay_trace(
    cache: Any,
    trace: CacheActionTrace,
    *,
    token_prefix_hashes: dict[int, str] | None = None,
    require_prefix: bool = True,
) -> ReplayReport:
    """Replay ``trace`` actions onto ``cache``, verifying causal boundaries.

    Replay is only permitted when the token sequence and action boundaries are
    identical (checked via ``token_prefix_hashes`` and
    :meth:`CacheActionTrace.verify_compatible`). Applied actions are executed
    in recorded order; ``no-op`` and ``rejected`` actions are checked but not
    re-executed.
    """
    replay = CacheActionTrace(mode="replay")
    if token_prefix_hashes:
        replay.token_prefix_hashes = dict(token_prefix_hashes)
    attach_action_trace(cache, replay)
    for action in trace.actions:
        ok, reason = replay_action(cache, action, replay)
        if not ok:
            return ReplayReport(False, len(replay.actions), reason, replay)
    ok, reason = trace.verify_compatible(replay, require_prefix=require_prefix)
    return ReplayReport(ok, len(replay.actions), reason, replay)


__all__ = [
    "TRACE_SCHEMA_VERSION",
    "CacheAction",
    "CacheActionTrace",
    "CacheTraceError",
    "ReplayReport",
    "attach_action_trace",
    "physical_cache_stats",
    "replay_action",
    "replay_trace",
    "token_prefix_hash",
]
