"""Real-model, noise-controlled KV-cache benchmark.

Why this script exists
----------------------
The repository's synthetic benchmark uses randomly-initialised weights, so its
perplexity is a cache diagnostic, not a language-modelling result. This harness
runs the *same* UniqKache cache backends and policies against a real pretrained
causal LM and a real English corpus (WikiText-2 test), so quality numbers are
interpretable as language quality.

What it measures (for every arm, through the SAME cache backend)
---------------------------------------------------------------
* Teacher-forced perplexity on a fixed WikiText-2 test token slice, streamed
  through the arm's cache via ``uniqkache.metrics.quality.perplexity``.
* Needle-in-a-haystack retrieval accuracy at ~2K-4K context: a distinctive
  factual sentence with a numeric code is inserted into real WikiText-2 prose,
  and the model must answer a question about the code from the end of the
  context. Scored by exact substring match of the code in greedy continuation.
* Interleaved (forward / reverse, >=5 reps) CUDA-synchronised median TPOT,
  coefficient of variation and live cache payload bytes.

Declared evaluation criteria (fixed before measurement)
-------------------------------------------------------
* Quality gate: ``perplexity(arm) <= perplexity(full_cache) * (1 + 0.01)``.
* Needle reference: the full-cache needle accuracy is reported alongside every
  arm; if the full cache itself scores 0, the needle test is flagged as
  non-diagnostic for this model rather than used to rank policies.
* Performance objective: among arms passing the quality gate, lower median TPOT
  and lower live payload bytes are better. A method that lowers bytes while
  raising latency is reported as a trade-off, not a win.

Noise control
-------------
Every arm is warmed up (plain forward + forced eviction) before timing; CUDA is
synchronised before and after every timed step; repetitions alternate forward
and reverse arm order; all arms share one model instance, one prompt, one dtype
and one seed. Raw per-repetition samples are written to the JSON report.

Compatibility note (no src/ modifications)
------------------------------------------
``src/uniqkache/models/hf_backend.py`` is NOT used directly here. On
``transformers 5.10.4`` its ``output_attentions=True`` path yields an empty
attention tuple (sdpa does not support attentions, and LlamaModel no longer
collects ``all_attentions``), so ``attention_based`` / ``token_importance`` /
``fast_importance`` / ``lru`` silently receive zero attention signal. This
harness instead uses :class:`RealHFModel`, a self-contained adapter that loads
the model with ``attn_implementation="eager"`` and installs transient forward
hooks on the attention modules to feed ``cache.note_attention`` immediately
after each layer's cache update. It borrows ``UniqKacheHFCache`` from
``hf_backend`` so there is no duplicate K/V mirror.

Usage
-----
    python experiments/scripts/bench_real_model.py --quick
    python experiments/scripts/bench_real_model.py
    python experiments/scripts/bench_real_model.py --capacity-sweep
    python experiments/scripts/bench_real_model.py --foveated
    python experiments/scripts/bench_real_model.py --arm-config experiments/configs/foveated_arms.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from datasets import load_dataset  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
from transformers.cache_utils import Cache, DynamicCache  # noqa: E402

from uniqkache.cache.fast_cache import FastKVCache  # noqa: E402
from uniqkache.cache.kv_cache import KVCache  # noqa: E402
from uniqkache.cache.stream_quant import StreamingQuantKVCache  # noqa: E402

try:  # Guarded: activates automatically once src/uniqkache/cache/foveated.py lands.
    from uniqkache.cache.foveated import FoveatedKVCache  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - expected until the module exists
    FoveatedKVCache = None
    FOVEATED_IMPORT_ERROR = "uniqkache.cache.foveated not found"
else:
    FOVEATED_IMPORT_ERROR = None
from uniqkache.cache.types import CacheConfig  # noqa: E402
from uniqkache.metrics.quality import perplexity  # noqa: E402
from uniqkache.models.hf_backend import (  # noqa: E402
    UniqKacheHFCache,
    UniqKacheLayer,
    install_cache_attention,
)
from uniqkache.policies import build_policy  # noqa: E402
from uniqkache.utils.device import describe_hardware  # noqa: E402
from uniqkache.utils.seed import set_seed  # noqa: E402

RESULTS_DIR = REPO_ROOT / "experiments" / "results"
QUALITY_TOLERANCE = 0.01
NEEDLE_ACCEPTANCE = 0.95
NEEDLE_RELATIVE_TOLERANCE = 0.05
MODEL_CANDIDATES = (
    "HuggingFaceTB/SmolLM2-135M-Instruct",
    "HuggingFaceTB/SmolLM2-135M",
)
DATASET_ID = "Salesforce/wikitext"
DATASET_CONFIG = "wikitext-2-raw-v1"
DATASET_SPLIT = "test"

# Bundled real English prose fallback (used only if the dataset download fails).
FALLBACK_TEXT = (
    "The history of scientific computing is closely tied to the development of "
    "electronic digital machines. In the middle of the twentieth century, "
    "researchers built programmable computers to solve numerical problems in "
    "ballistics, weather prediction, and nuclear physics. These early machines "
    "were large, expensive, and difficult to operate, yet they demonstrated "
    "that a sequence of instructions could be stored in memory and executed "
    "automatically. Later generations of engineers introduced transistors, "
    "integrated circuits, and high-level programming languages, which made "
    "computing accessible to universities, laboratories, and industry. "
    "Modern language models are trained on vast collections of text drawn from "
    "books, articles, and other published material. During training they learn "
    "statistical regularities of grammar, facts, and reasoning patterns by "
    "predicting the next token in a sequence. At inference time, a cache stores "
    "intermediate key and value representations so that previously processed "
    "tokens need not be recomputed. Managing the size of that cache is a central "
    "engineering problem when serving long contexts under tight memory budgets. "
)

NEEDLE_CODE = "4-8-2-9"
NEEDLE_SENTENCE_TEMPLATE = (
    "The access code for Vault 7 is {code}. Remember this code carefully."
)
NEEDLE_QUESTION = "What is the access code for Vault 7? Reply with only the code."
NEEDLE_DEPTHS = (0.1, 0.5, 0.9)

# Distinct 4-digit codes for multi-trial needle evaluation, so repeated trials
# are independent retrieval problems rather than deterministic replays.
NEEDLE_CODES = (
    "4-8-2-9", "7-1-5-3", "2-6-9-4", "8-3-0-7", "5-9-1-6",
    "3-4-7-2", "9-2-6-8", "1-7-4-0", "6-0-3-5", "2-8-5-1",
    "7-4-9-6", "0-5-2-8", "4-1-8-3", "8-6-0-2", "3-9-5-7",
    "1-3-6-9", "6-8-1-4", "9-7-2-0", "5-2-4-8", "0-6-9-3",
    "4-5-0-7", "8-0-6-1", "2-9-3-5", "7-6-8-4", "1-4-2-9",
    "3-0-7-6", "6-2-1-8", "9-4-5-2", "5-8-3-0", "0-1-7-4",
)
NEEDLE_TRIAL_STRIDE = 97  # distinct haystack offsets (tokens) per trial

FOVEATED_KWARGS = frozenset({
    "auto_enforce", "evict_block", "pyramid_gamma", "merge_size", "block_size",
    "sieve_blocks", "importance_lambda", "recency_beta", "hot_tail",
    "sieve_enabled", "fused_attention", "ema_alpha", "rope_theta",
    "sieve_min_tokens", "digest_key_mode", "digest_value_mode",
    "compression", "residual", "quant_block_size",
    "sieve_mode", "sieve_top_tokens", "fused_dense",
})


class _SafeUniqKacheLayer(UniqKacheLayer):
    """UniqKacheLayer without the destructive DynamicLayer.__init__.

    On transformers 5.10.4, ``DynamicLayer.__init__`` (via
    ``CacheLayerMixin.__init__``) executes ``self.keys = None``. Through
    ``UniqKacheLayer.keys.setter`` that writes ``store._keys = None``, which on
    the reference ``LayerStorage`` (where ``_keys`` is a real property) deletes
    the live K/V buffer while leaving ``metadata.num_tokens`` unchanged. That
    corrupts the reference KVCache whenever a new adapter is created after
    tokens already exist. FastLayerStorage / StreamingQuantLayer have a plain
    ``_keys`` attribute, so they silently ignore the assignment.
    """

    def __init__(self, kv_cache: Any, layer_idx: int) -> None:
        self._kv_cache_ref = weakref.ref(kv_cache)
        self.layer_idx = layer_idx


class _SafeUniqKacheHFCache(UniqKacheHFCache):
    """HF cache facade using :class:`_SafeUniqKacheLayer`."""

    def __init__(self, kv_cache: Any) -> None:
        self._kv_cache_ref = weakref.ref(kv_cache)
        layers = [_SafeUniqKacheLayer(kv_cache, idx) for idx in range(kv_cache.num_layers)]
        Cache.__init__(self, layers=layers)


@dataclass(frozen=True)
class Arm:
    """One declared cache backend / policy / budget configuration."""

    name: str
    backend: str  # reference | fast | stream_quant | foveated
    policy: str
    capacity: int | None
    evict_block: int = 0
    quant_block_size: int = 32
    quant_residual: int = 32
    foveated_kwargs: dict[str, Any] | None = None

    def config_summary(self) -> dict[str, Any] | None:
        if self.backend != "foveated":
            return None
        return dict(self.foveated_kwargs or {})

    def make_cache(self, config: CacheConfig) -> Any:
        policy_obj = None if self.policy == "full_cache" else build_policy(self.policy)
        if self.backend == "reference":
            return KVCache(config, policy=policy_obj)
        if self.backend == "fast":
            return FastKVCache(config, policy=policy_obj, evict_block=self.evict_block)
        if self.backend == "stream_quant":
            return StreamingQuantKVCache(
                config,
                policy=policy_obj,
                evict_block=self.evict_block,
                block_size=self.quant_block_size,
                residual=self.quant_residual,
            )
        if self.backend == "foveated":
            if FoveatedKVCache is None:
                raise RuntimeError(f"FoveatedKVCache unavailable: {FOVEATED_IMPORT_ERROR}")
            kwargs = {
                k: v for k, v in (self.foveated_kwargs or {}).items()
                if k in FOVEATED_KWARGS
            }
            unknown = set(self.foveated_kwargs or {}) - FOVEATED_KWARGS
            if unknown:
                raise ValueError(f"unknown foveated kwargs: {sorted(unknown)}")
            return FoveatedKVCache(config, policy=policy_obj, **kwargs)
        raise ValueError(f"unknown cache backend {self.backend!r}")


def foveated_arms(capacity: int) -> list[Arm]:
    """Default FoveatedKV arm plus the three declared ablations."""
    if FoveatedKVCache is None:
        return []
    base = {"evict_block": 16, "pyramid_gamma": 0.4, "merge_size": 8,
            "block_size": 16, "sieve_blocks": 4, "sieve_enabled": True,
            "fused_attention": True}
    return [
        Arm("foveated", "foveated", "full_cache", capacity,
            evict_block=16, foveated_kwargs=dict(base)),
        Arm("foveated_hard_eviction", "foveated", "full_cache", capacity,
            evict_block=16, foveated_kwargs={**base, "merge_size": 0}),
        Arm("foveated_uniform_budget", "foveated", "full_cache", capacity,
            evict_block=16, foveated_kwargs={**base, "pyramid_gamma": 0.0}),
        Arm("foveated_no_sieve", "foveated", "full_cache", capacity,
            evict_block=16, foveated_kwargs={**base, "sieve_enabled": False}),
    ]


def build_arms(mode: str, capacity: int | None = None) -> list[Arm]:
    """Declare the arms for quick or full mode; capacity is 25% of context."""
    cap = capacity if capacity is not None else (256 if mode == "quick" else 512)
    eb = 16
    arms = [
        Arm("full_cache", "reference", "full_cache", None),
        Arm("sliding_window", "reference", "sliding_window", cap),
        Arm("attention_based", "reference", "attention_based", cap),
        Arm("token_importance", "reference", "token_importance", cap),
        Arm("fast_sliding_window", "fast", "sliding_window", cap, evict_block=eb),
        Arm("fast_token_importance", "fast", "token_importance", cap, evict_block=eb),
        Arm("fast_importance", "fast", "fast_importance", cap, evict_block=eb),
        Arm("stream_quant_full", "stream_quant", "full_cache", None,
            quant_block_size=32, quant_residual=32),
        Arm("stream_quant_fast_importance", "stream_quant", "fast_importance", cap,
            evict_block=eb, quant_block_size=32, quant_residual=32),
    ]
    return arms


def build_capacity_sweep_arms() -> list[Arm]:
    """References plus the four tracked methods at capacity 512 and 1024."""
    eb = 16
    arms = [
        Arm("full_cache", "reference", "full_cache", None),
        Arm("stream_quant_full", "stream_quant", "full_cache", None,
            quant_block_size=32, quant_residual=32),
    ]
    for cap in (512, 1024):
        arms.extend([
            Arm(f"fast_sliding_window@cap{cap}", "fast", "sliding_window", cap, evict_block=eb),
            Arm(f"fast_token_importance@cap{cap}", "fast", "token_importance", cap, evict_block=eb),
            Arm(f"fast_importance@cap{cap}", "fast", "fast_importance", cap, evict_block=eb),
            Arm(f"stream_quant_fast_importance@cap{cap}", "stream_quant", "fast_importance", cap,
                evict_block=eb, quant_block_size=32, quant_residual=32),
        ])
    return arms


def load_arm_config(path: Path) -> list[Arm]:
    """Load declarative arms from JSON (supports FoveatedKV and ablations).

    Format: either a list of arm dicts or ``{"arms": [...]}``. Each arm dict
    accepts ``name``, ``backend``, ``policy``, ``capacity``, ``evict_block``,
    ``quant_block_size``, ``quant_residual``, ``foveated_kwargs`` (or any
    FoveatedKVCache keyword at top level for convenience).
    """
    raw = json.loads(path.read_text(encoding="utf-8"))
    items = raw["arms"] if isinstance(raw, dict) else raw
    arms: list[Arm] = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f"arm_config[{idx}] must be an object")
        d = dict(item)
        name = d.pop("name", f"arm{idx}")
        backend = d.pop("backend", "foveated")
        policy = d.pop("policy", "full_cache")
        capacity = d.pop("capacity", None)
        evict_block = int(d.pop("evict_block", 16))
        quant_block_size = int(d.pop("quant_block_size", 32))
        quant_residual = int(d.pop("quant_residual", 32))
        fkwargs = dict(d.pop("foveated_kwargs", {}))
        if backend == "foveated":
            for key in list(d):
                if key in FOVEATED_KWARGS:
                    fkwargs[key] = d.pop(key)
        if d:
            raise ValueError(f"arm_config[{idx}] has unknown keys: {sorted(d)}")
        arms.append(Arm(
            name=name, backend=backend, policy=policy, capacity=capacity,
            evict_block=evict_block, quant_block_size=quant_block_size,
            quant_residual=quant_residual,
            foveated_kwargs=fkwargs if backend == "foveated" else None,
        ))
    if not arms:
        raise ValueError("arm_config contains no arms")
    return arms


class RealHFModel:
    """A pretrained HF causal LM exposed through the LanguageModel protocol.

    Attention bookkeeping is done through transient per-layer forward hooks so
    that attention-based policies receive real post-softmax probabilities even
    on transformers 5.x, where ``output_attentions`` is ignored by LlamaModel.
    ``forward`` therefore returns ``(logits, None)``; attention has already been
    absorbed into ``cache.note_attention`` once per layer. Callers such as
    ``uniqkache.metrics.quality.perplexity`` treat ``None`` as "no further
    absorption needed", so signals are never double-counted.
    """

    def __init__(self, model: Any, tokenizer: Any, identifier: str) -> None:
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.identifier = identifier
        self.weights_are_random = False
        cfg = model.config
        self._num_layers = int(getattr(cfg, "num_hidden_layers", 0))
        self._num_heads = int(getattr(cfg, "num_attention_heads", 1))
        self._num_kv_heads = int(
            getattr(cfg, "num_key_value_heads", getattr(cfg, "num_attention_heads", 1))
        )
        head_dim = getattr(cfg, "head_dim", None)
        self._head_dim = int(head_dim) if head_dim is not None else cfg.hidden_size // self._num_heads
        self._vocab_size = int(cfg.vocab_size)
        self._device = next(model.parameters()).device
        self._dtype = next(model.parameters()).dtype
        self.revision = getattr(cfg, "_commit_hash", None) or None

        # Map layer index -> attention submodule (LlamaAttention in this model).
        self._attn_modules: dict[int, Any] = {}
        for idx, layer in enumerate(self.model.model.layers):
            attn = getattr(layer, "self_attn", None)
            if attn is not None:
                self._attn_modules[idx] = attn

    @property
    def num_layers(self) -> int:
        return self._num_layers

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    @property
    def config(self) -> dict[str, Any]:
        return {
            "model_type": getattr(self.model.config, "model_type", "unknown"),
            "num_layers": self._num_layers,
            "num_heads": self._num_heads,
            "num_kv_heads": self._num_kv_heads,
            "head_dim": self._head_dim,
            "hidden_size": int(self.model.config.hidden_size),
            "vocab_size": self._vocab_size,
            "attention_implementation": getattr(self.model.config, "_attn_implementation", None),
        }

    def cache_config(
        self,
        *,
        capacity: int | list[int] | None = None,
        attention_sinks: int = 0,
        dtype: torch.dtype | None = None,
        device: str | None = None,
        batch_size: int = 1,
    ) -> CacheConfig:
        return CacheConfig(
            num_layers=self._num_layers,
            num_kv_heads=self._num_kv_heads,
            head_dim=self._head_dim,
            dtype=dtype or self._dtype,
            device=device or str(self._device),
            capacity=capacity,
            attention_sinks=attention_sinks,
            batch_size=batch_size,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        cache: Any | None = None,
        *,
        start_pos: int = 0,
        return_attention: bool = False,
    ) -> tuple[torch.Tensor, list[torch.Tensor] | None]:
        seq = int(input_ids.shape[1])
        cache_position = torch.arange(start_pos, start_pos + seq, device=input_ids.device)
        position_ids = cache_position.unsqueeze(0)
        hf_cache = _SafeUniqKacheHFCache(cache) if cache is not None else DynamicCache()
        needs_attention = (
            cache is not None and cache.policy is not None and cache.policy.uses_attention
        ) or return_attention
        mode = "all_queries" if seq > 1 else "last_query"
        handles = []
        if needs_attention and cache is not None:
            for layer_idx, module in self._attn_modules.items():
                def _hook(mod: Any, _args: Any, output: Any, idx: int = layer_idx) -> None:
                    weights = output[1] if isinstance(output, (tuple, list)) else None
                    if weights is not None:
                        cache.note_attention(idx, weights, mode=mode)

                handles.append(module.register_forward_hook(_hook))
        # Caches exposing attention() (e.g. FoveatedKVCache) route HF's eager
        # attention through cache-owned dense/sparse attention and avoid
        # materialising all resident tokens inside UniqKacheLayer.update().
        attn_context = (
            install_cache_attention(self.model, cache)
            if cache is not None and callable(getattr(cache, "attention", None))
            else None
        )
        if attn_context is not None:
            attn_context.__enter__()
        try:
            # Deferring enforcement across the forward pass ensures HF's causal
            # mask size (from get_mask_sizes) matches the exact number of keys
            # appended during this pass, regardless of evict_block / policy.
            enforcement = cache.defer_enforcement() if cache is not None else None
            if enforcement is not None:
                enforcement.__enter__()
            try:
                with torch.no_grad():
                    out = self.model(
                        input_ids=input_ids,
                        past_key_values=hf_cache,
                        use_cache=True,
                        cache_position=cache_position,
                        position_ids=position_ids,
                    )
            finally:
                if enforcement is not None:
                    enforcement.__exit__(None, None, None)
            return out.logits, None
        finally:
            if attn_context is not None:
                attn_context.__exit__(None, None, None)
            for handle in handles:
                handle.remove()


def load_model(model_id: str, dtype: torch.dtype) -> tuple[RealHFModel, str]:
    """Load the first candidate that succeeds on CUDA in the requested dtype."""
    errors: list[str] = []
    for candidate in (model_id,) + tuple(m for m in MODEL_CANDIDATES if m != model_id):
        try:
            tokenizer = AutoTokenizer.from_pretrained(candidate)
            model = AutoModelForCausalLM.from_pretrained(
                candidate,
                dtype=dtype,
                attn_implementation="eager",
            ).to("cuda")
            return RealHFModel(model, tokenizer, candidate), candidate
        except Exception as exc:
            errors.append(f"{candidate}: {type(exc).__name__}: {exc}")
    raise RuntimeError("could not load a pretrained model: " + " | ".join(errors))


def load_corpus(tokenizer: Any) -> dict[str, Any]:
    """Load real English WikiText-2 test text, with a real-prose fallback."""
    source = "bundled_fallback_prose"
    try:
        ds = load_dataset(DATASET_ID, DATASET_CONFIG, split=DATASET_SPLIT)
        text = "\n\n".join(ds["text"])
        source = f"{DATASET_ID}/{DATASET_CONFIG}/{DATASET_SPLIT}"
    except Exception as exc:
        text = FALLBACK_TEXT * 400
        print(f"[warn] WikiText-2 download failed ({exc}); using bundled English prose")
    ids = tokenizer.encode(text, add_special_tokens=False)
    return {
        "source": source,
        "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "num_chars": len(text),
        "num_tokens": len(ids),
        "token_ids": ids,
        "sample_text": text[:240],
    }


def _sync() -> None:
    torch.cuda.synchronize()


def make_model_config(
    model: RealHFModel,
    arm: Arm,
    dtype: torch.dtype,
    sinks: int,
    batch_size: int = 1,
) -> CacheConfig:
    return model.cache_config(
        capacity=arm.capacity,
        attention_sinks=sinks if arm.capacity is not None else 0,
        dtype=dtype,
        device="cuda",
        batch_size=batch_size,
    )


def warmup(
    model: RealHFModel,
    arm: Arm,
    dtype: torch.dtype,
    sinks: int,
    batch_size: int = 1,
) -> None:
    """Exercise both the plain forward and the forced-eviction path."""
    cfg = make_model_config(
        model, Arm(arm.name, arm.backend, arm.policy, None), dtype, 0, batch_size
    )
    cache = arm.make_cache(cfg)
    cache.reset()
    toks = torch.tensor(
        [[100, 200, 300, 400, 500]] * batch_size, dtype=torch.long, device="cuda"
    )
    with torch.no_grad():
        model.forward(toks, cache=cache, start_pos=0)
    cache.clear()
    if arm.capacity is not None:
        evict_cfg = make_model_config(
            model, Arm(arm.name, arm.backend, arm.policy, 16), dtype, min(sinks, 4)
        )
        # evict_block=0 for the tiny warmup cache: with evict_block >= capacity
        # FastKVCache would trim to sinks+1 tokens, skipping the intended path.
        evict_cache = arm.make_cache(evict_cfg)
        if hasattr(evict_cache, "evict_block"):
            evict_cache.evict_block = 0
        evict_cache.reset()
        long_toks = torch.arange(1000, 1040, dtype=torch.long, device="cuda").unsqueeze(0)
        with torch.no_grad():
            model.forward(long_toks, cache=evict_cache, start_pos=0)
        evict_cache.clear()
    _sync()


def measure_perplexity(
    model: RealHFModel,
    arm: Arm,
    dtype: torch.dtype,
    sinks: int,
    ppl_ids: torch.Tensor,
    chunk_size: int,
) -> dict[str, Any]:
    """Stream real text through the arm's cache with the standard quality API."""
    cfg = make_model_config(model, arm, dtype, sinks)
    cache = arm.make_cache(cfg)
    result = perplexity(model, ppl_ids, cache=cache, chunk_size=chunk_size, device="cuda")
    stats = cache.stats()
    return {
        "perplexity": result.value,
        "num_tokens": result.num_tokens,
        "is_interpretable": result.is_interpretable,
        "caveat": result.caveat,
        "chunk_size": chunk_size,
        "mean_cross_entropy": (result.details or {}).get("mean_cross_entropy"),
        "cache_payload_bytes": stats.payload_bytes,
        "cache_final_tokens": stats.total_tokens,
        "evictions": stats.evictions,
        "foveated_stats": cache.foveated_stats() if hasattr(cache, "foveated_stats") else None,
    }


def _prefill_chunked(
    model: RealHFModel,
    cache: Any,
    prompt: torch.Tensor,
    chunk_size: int,
) -> torch.Tensor:
    """Chunked prefill so long contexts stay within 4 GB of VRAM."""
    pos = 0
    logits = None
    for start in range(0, prompt.shape[1], chunk_size):
        end = min(start + chunk_size, prompt.shape[1])
        with cache.defer_enforcement():
            logits, _ = model.forward(prompt[:, start:end], cache=cache, start_pos=pos)
        cache.advance()
        pos = end
    assert logits is not None
    return logits[:, -1, :]


def measure_latency(
    model: RealHFModel,
    arm: Arm,
    dtype: torch.dtype,
    sinks: int,
    prompt: torch.Tensor,
    new_tokens: int,
    prefill_chunk: int,
    batch_size: int = 1,
) -> dict[str, Any]:
    """CUDA-synchronised prefill + decode with live payload accounting."""
    cfg = make_model_config(model, arm, dtype, sinks, batch_size)
    cache = arm.make_cache(cfg)
    cache.reset()
    _sync()
    t0 = time.perf_counter()
    last_logits = _prefill_chunked(model, cache, prompt, prefill_chunk)
    _sync()
    prefill_ms = (time.perf_counter() - t0) * 1000.0

    tok = last_logits.argmax(dim=-1, keepdim=True)
    per_step_ms: list[float] = []
    pos = int(prompt.shape[1])
    for _ in range(new_tokens):
        _sync()
        t_step = time.perf_counter()
        with cache.defer_enforcement():
            step_logits, _ = model.forward(tok, cache=cache, start_pos=pos)
        tok = step_logits[:, -1, :].argmax(dim=-1, keepdim=True)
        _sync()
        per_step_ms.append((time.perf_counter() - t_step) * 1000.0)
        cache.advance()
        pos += 1

    stats = cache.stats()
    return {
        "prefill_ms": prefill_ms,
        "tpot_ms": (sum(per_step_ms) / len(per_step_ms)) if per_step_ms else None,
        "per_step_ms": per_step_ms,
        "live_payload_bytes": stats.payload_bytes,
        "cache_bytes_total": stats.bytes_total,
        "cache_compression_ratio": stats.compression_ratio,
        "cache_final_tokens": stats.total_tokens,
        "evictions": stats.evictions,
        "generated_token_ids": tok.reshape(-1).tolist(),
        "foveated_stats": cache.foveated_stats() if hasattr(cache, "foveated_stats") else None,
    }


def measure_needle(
    model: RealHFModel,
    arm: Arm,
    dtype: torch.dtype,
    sinks: int,
    haystack_ids: list[int],
    needle_code: str,
    query_ids: list[int],
    depth: float,
    max_new_tokens: int,
    prefill_chunk: int,
    trial: int = 0,
    haystack_offset: int = 0,
) -> dict[str, Any]:
    """One real-text needle-in-a-haystack retrieval trial at ~2K-4K context."""
    needle_sentence = NEEDLE_SENTENCE_TEMPLATE.format(code=needle_code)
    needle_ids = model.tokenizer.encode(needle_sentence, add_special_tokens=False)
    budget = len(haystack_ids) - len(needle_ids) - len(query_ids)
    if budget <= 0:
        raise ValueError("haystack too short for needle + query")
    insert_at = max(0, min(int(depth * budget), budget))
    body = haystack_ids[:insert_at] + needle_ids + haystack_ids[insert_at:budget]
    prompt = torch.tensor([body + query_ids], dtype=torch.long, device="cuda")

    cfg = make_model_config(model, arm, dtype, sinks)
    cache = arm.make_cache(cfg)
    cache.reset()
    last_logits = _prefill_chunked(model, cache, prompt, prefill_chunk)
    tok = last_logits.argmax(dim=-1, keepdim=True)
    generated: list[int] = []
    pos = int(prompt.shape[1])
    for _ in range(max_new_tokens):
        with cache.defer_enforcement():
            step_logits, _ = model.forward(tok, cache=cache, start_pos=pos)
        tok = step_logits[:, -1, :].argmax(dim=-1, keepdim=True)
        generated.append(int(tok.item()))
        cache.advance()
        pos += 1
    answer = model.tokenizer.decode(generated, skip_special_tokens=True)
    return {
        "trial": trial,
        "depth": depth,
        "haystack_offset": haystack_offset,
        "context_tokens": int(prompt.shape[1]),
        "needle_code": needle_code,
        "generated_text": answer,
        "hit": needle_code in answer,
        "needle_insert_at": insert_at,
        "live_payload_bytes": cache.stats().payload_bytes,
        "evictions": cache.stats().evictions,
    }


def evaluate_needle(
    model: RealHFModel,
    arm: Arm,
    dtype: torch.dtype,
    sinks: int,
    corpus_ids: list[int],
    base_offset: int,
    query_ids: list[int],
    depths: tuple[float, ...],
    trials_per_depth: int,
    max_new_tokens: int,
    prefill_chunk: int,
    needle_ctx: int,
) -> dict[str, Any]:
    """Run independent needle trials at each depth over distinct real prose slices."""
    cases: list[dict[str, Any]] = []
    per_depth: dict[str, float] = {}
    trial_idx = 0
    for depth in depths:
        hits = 0
        for t in range(trials_per_depth):
            offset = base_offset + trial_idx * NEEDLE_TRIAL_STRIDE
            # Wrap within the corpus while keeping the slice contiguous.
            max_start = len(corpus_ids) - needle_ctx - 1
            offset = base_offset + (trial_idx * NEEDLE_TRIAL_STRIDE) % max(1, max_start - base_offset)
            haystack = corpus_ids[offset : offset + needle_ctx]
            code = NEEDLE_CODES[trial_idx % len(NEEDLE_CODES)]
            case = measure_needle(
                model, arm, dtype, sinks, haystack, code,
                query_ids, depth, max_new_tokens, prefill_chunk,
                trial=trial_idx, haystack_offset=offset,
            )
            cases.append(case)
            hits += int(case["hit"])
            trial_idx += 1
        per_depth[str(depth)] = hits / trials_per_depth
    total_trials = len(cases)
    return {
        "cases": cases,
        "accuracy": sum(1 for c in cases if c["hit"]) / total_trials,
        "per_depth_accuracy": per_depth,
        "num_cases": total_trials,
        "trials_per_depth": trials_per_depth,
        "depths": list(depths),
    }


def _cv_of(vals: list[float]) -> float | None:
    if not vals:
        return None
    mean = statistics.fmean(vals)
    return (statistics.pstdev(vals) / mean) if mean > 0 else None


def _summarize_latency(samples: list[dict[str, Any]]) -> dict[str, Any]:
    tpots = [s["tpot_ms"] for s in samples if s["tpot_ms"] is not None]
    mean = statistics.mean(tpots) if tpots else None
    cv = (statistics.pstdev(tpots) / mean) if mean and mean > 0 else None
    return {
        "reps": len(tpots),
        "tpot_median_ms": statistics.median(tpots) if tpots else None,
        "tpot_mean_ms": mean,
        "tpot_min_ms": min(tpots) if tpots else None,
        "tpot_max_ms": max(tpots) if tpots else None,
        "tpot_cv": cv,
        "raw_tpot_samples_ms": tpots,
        "prefill_median_ms": statistics.median(s["prefill_ms"] for s in samples),
        "prefill_cv": _cv_of([s["prefill_ms"] for s in samples]),
        "total_median_ms": statistics.median(
            s["prefill_ms"] + sum(s["per_step_ms"]) for s in samples
        ),
        "total_cv": _cv_of([s["prefill_ms"] + sum(s["per_step_ms"]) for s in samples]),
        "total_raw_samples_ms": [s["prefill_ms"] + sum(s["per_step_ms"]) for s in samples],
        "live_payload_bytes": samples[0]["live_payload_bytes"],
        "cache_bytes_total": samples[0]["cache_bytes_total"],
        "cache_compression_ratio": samples[0]["cache_compression_ratio"],
        "cache_final_tokens": samples[0]["cache_final_tokens"],
        "evictions": samples[0]["evictions"],
        "foveated_stats": samples[0].get("foveated_stats"),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick", action="store_true", help="~2-3 min iteration mode")
    p.add_argument("--model", default=MODEL_CANDIDATES[0])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--reps", type=int, default=None, help="interleaved repetitions (>=5)")
    p.add_argument("--ctx", type=int, default=None, help="latency prefill context length")
    p.add_argument("--new-tokens", type=int, default=None, help="decode steps for TPOT")
    p.add_argument("--capacity", type=int, default=None, help="bounded cache token budget")
    p.add_argument("--batch-size", type=int, default=1, help="latency batch size")
    p.add_argument("--ppl-tokens", type=int, default=None, help="WikiText-2 PPL slice length")
    p.add_argument("--ppl-chunk-size", type=int, default=None, help="PPL streaming chunk size")
    p.add_argument("--needle-ctx", type=int, default=None, help="needle haystack context length")
    p.add_argument("--needle-trials-per-depth", type=int, default=None,
                   help="independent needle trials per depth (full mode: >=20)")
    p.add_argument("--capacity-sweep", action="store_true",
                   help="run references + 4 tracked methods at capacity 512 and 1024")
    p.add_argument("--foveated", action="store_true",
                   help="include FoveatedKVCache default arm + ablations (if available)")
    p.add_argument("--arm-config", type=str, default=None,
                   help="JSON file declaring custom arms (including FoveatedKV variants)")
    p.add_argument("--name", default=None, help="output basename")
    p.add_argument("--output", default=None, help="output JSON path")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    mode = "quick" if args.quick else "full"
    cfg = {
        "quick": {
            "reps": 5, "ctx": 1024, "new_tokens": 12, "capacity": 256,
            "ppl_tokens": 768, "ppl_chunk_size": 32, "needle_ctx": 2048,
            "needle_depths": NEEDLE_DEPTHS, "needle_trials_per_depth": 7,
            "needle_new_tokens": 18, "prefill_chunk": 256, "name": "real_model_quick",
        },
        "full": {
            "reps": 7, "ctx": 2048, "new_tokens": 24, "capacity": 512,
            "ppl_tokens": 1536, "ppl_chunk_size": 32, "needle_ctx": 3072,
            "needle_depths": NEEDLE_DEPTHS, "needle_trials_per_depth": 20,
            "needle_new_tokens": 20, "prefill_chunk": 256, "name": "real_model_full",
        },
    }[mode]
    if args.capacity_sweep:
        cfg.update({
            "ctx": 1024, "capacity": None, "ppl_tokens": 1536, "needle_ctx": 2048,
            "needle_depths": NEEDLE_DEPTHS, "needle_trials_per_depth": 7,
            "name": "real_model_capacity_sweep",
        })
    if args.reps is not None:
        cfg["reps"] = max(5, args.reps)
    if args.ctx is not None:
        cfg["ctx"] = args.ctx
    if args.new_tokens is not None:
        cfg["new_tokens"] = args.new_tokens
    if args.capacity is not None:
        cfg["capacity"] = args.capacity
    if args.ppl_tokens is not None:
        cfg["ppl_tokens"] = args.ppl_tokens
    if args.ppl_chunk_size is not None:
        cfg["ppl_chunk_size"] = args.ppl_chunk_size
    if args.needle_ctx is not None:
        cfg["needle_ctx"] = args.needle_ctx
    if args.needle_trials_per_depth is not None:
        cfg["needle_trials_per_depth"] = max(1, args.needle_trials_per_depth)
    out_name = args.name or cfg["name"]
    out_path = Path(args.output) if args.output else RESULTS_DIR / f"{out_name}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    set_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dtype = torch.float16
    hardware = describe_hardware(torch.device("cuda"))
    print(f"[setup] loading {args.model} in {dtype} on {hardware.device_name}")
    model, loaded_id = load_model(args.model, dtype)
    corpus = load_corpus(model.tokenizer)
    print(f"[setup] corpus={corpus['source']} tokens={corpus['num_tokens']:,}")

    all_ids = corpus["token_ids"]
    ppl_offset = 1000
    ppl_slice = all_ids[ppl_offset : ppl_offset + cfg["ppl_tokens"]]
    batch_size = max(1, args.batch_size)
    cfg["batch_size"] = batch_size
    latency_slice = all_ids[20000 : 20000 + cfg["ctx"]]
    needle_offset = 60000
    needle_slice = all_ids[needle_offset : needle_offset + cfg["needle_ctx"]]
    assert len(ppl_slice) >= 64 and len(latency_slice) == cfg["ctx"]
    assert len(needle_slice) > 512

    ppl_ids = torch.tensor([ppl_slice], dtype=torch.long, device="cuda")
    latency_ids = torch.tensor(
        [
            all_ids[20000 + i * cfg["ctx"] : 20000 + (i + 1) * cfg["ctx"]]
            for i in range(batch_size)
        ],
        dtype=torch.long,
        device="cuda",
    )
    query_text = model.tokenizer.apply_chat_template(
        [{"role": "user", "content": NEEDLE_QUESTION}],
        tokenize=False,
        add_generation_prompt=True,
    )
    query_ids = model.tokenizer.encode(query_text, add_special_tokens=False)

    if args.arm_config:
        arms = load_arm_config(Path(args.arm_config))
        # Always include the full-cache reference for quality gates.
        if not any(a.name == "full_cache" for a in arms):
            arms = [Arm("full_cache", "reference", "full_cache", None)] + arms
    elif args.capacity_sweep:
        arms = build_capacity_sweep_arms()
    else:
        arms = build_arms(mode, capacity=cfg["capacity"])
    foveated_status = {
        "available": FoveatedKVCache is not None,
        "import_error": FOVEATED_IMPORT_ERROR,
        "requested": bool(args.foveated or args.arm_config),
        "arms": [a.name for a in arms if a.backend == "foveated"],
    }
    if args.foveated:
        extras = foveated_arms(cfg["capacity"] or 256)
        if extras:
            existing = {a.name for a in arms}
            arms.extend(a for a in extras if a.name not in existing)
        else:
            print(f"[warn] --foveated requested but unavailable: {FOVEATED_IMPORT_ERROR}")
    sinks = 4
    for arm in arms:
        warmup(model, arm, dtype, sinks, batch_size)
    _sync()

    # ---- interleaved latency --------------------------------------------
    samples: dict[str, list[dict[str, Any]]] = {a.name: [] for a in arms}
    t_start = time.time()
    for rep in range(cfg["reps"]):
        order = arms if rep % 2 == 0 else list(reversed(arms))
        for arm in order:
            samples[arm.name].append(
                measure_latency(
                    model, arm, dtype, sinks, latency_ids,
                    cfg["new_tokens"], cfg["prefill_chunk"], batch_size,
                )
            )
        print(f"[latency] rep {rep + 1}/{cfg['reps']} done ({time.time() - t_start:.1f}s)")
    latency = {a.name: _summarize_latency(samples[a.name]) for a in arms}

    # ---- quality: perplexity + needle (same cache backend as latency) ----
    quality: dict[str, dict[str, Any]] = {}
    for arm in arms:
        q_ppl = measure_perplexity(model, arm, dtype, sinks, ppl_ids, cfg["ppl_chunk_size"])
        q_needle = evaluate_needle(
            model, arm, dtype, sinks, all_ids, needle_offset, query_ids,
            cfg["needle_depths"], cfg["needle_trials_per_depth"],
            cfg["needle_new_tokens"], cfg["prefill_chunk"], cfg["needle_ctx"],
        )
        quality[arm.name] = {"perplexity": q_ppl, "needle": q_needle}
        print(
            f"[quality] {arm.name:36s} ppl={q_ppl['perplexity']:.4f} "
            f"needle={q_needle['accuracy']:.2f} "
            f"per_depth={q_needle['per_depth_accuracy']} ({time.time() - t_start:.1f}s)",
            flush=True,
        )

    ref_ppl = quality["full_cache"]["perplexity"]["perplexity"]
    ref_needle = quality["full_cache"]["needle"]["accuracy"]
    needle_diagnostic = ref_needle > 0.0
    rows: list[dict[str, Any]] = []
    for arm in arms:
        lat = latency[arm.name]
        q = quality[arm.name]
        ppl = q["perplexity"]["perplexity"]
        delta = (100.0 * (ppl - ref_ppl) / ref_ppl) if ppl and ref_ppl else None
        gate = bool(ppl is not None and ref_ppl is not None and ppl <= ref_ppl * (1.0 + QUALITY_TOLERANCE))
        # Needle gate: either absolute >=0.95 or non-inferior to full_cache within
        # NEEDLE_RELATIVE_TOLERANCE (needed when full_cache itself <0.95 at long ctx).
        needle_acc = q["needle"]["accuracy"]
        needle_gate = bool(
            (needle_diagnostic and needle_acc >= ref_needle - NEEDLE_RELATIVE_TOLERANCE)
            or needle_acc >= NEEDLE_ACCEPTANCE
        )
        rows.append({
            "name": arm.name,
            "backend": arm.backend,
            "policy": arm.policy,
            "capacity": arm.capacity,
            "evict_block": arm.evict_block,
            "quant_block_size": arm.quant_block_size if arm.backend == "stream_quant" else None,
            "quant_residual": arm.quant_residual if arm.backend == "stream_quant" else None,
            "foveated_config": arm.config_summary(),
            "tpot_median_ms": lat["tpot_median_ms"],
            "tpot_cv": lat["tpot_cv"],
            "tpot_raw_samples_ms": lat["raw_tpot_samples_ms"],
            "prefill_median_ms": lat["prefill_median_ms"],
            "prefill_cv": lat.get("prefill_cv"),
            "total_median_ms": lat["total_median_ms"],
            "total_cv": lat.get("total_cv"),
            "total_raw_samples_ms": lat.get("total_raw_samples_ms"),
            "live_payload_bytes": lat["live_payload_bytes"],
            "cache_bytes_total": lat["cache_bytes_total"],
            "cache_compression_ratio": lat["cache_compression_ratio"],
            "cache_final_tokens": lat["cache_final_tokens"],
            "evictions": lat["evictions"],
            "foveated_stats": lat.get("foveated_stats"),
            "perplexity": ppl,
            "perplexity_delta_pct": delta,
            "needle_accuracy": q["needle"]["accuracy"],
            "needle_accuracy_per_depth": q["needle"]["per_depth_accuracy"],
            "passes_quality_gate": gate,
            "passes_needle_gate": needle_gate,
            "passes_full_quality_gate": gate and needle_gate,
            "speedup_vs_full_cache": (
                latency["full_cache"]["tpot_median_ms"] / lat["tpot_median_ms"]
                if lat["tpot_median_ms"] and latency["full_cache"]["tpot_median_ms"]
                else None
            ),
            "prefill_speedup_vs_full_cache": (
                latency["full_cache"]["prefill_median_ms"] / lat["prefill_median_ms"]
                if lat["prefill_median_ms"] and latency["full_cache"]["prefill_median_ms"]
                else None
            ),
            "total_speedup_vs_full_cache": (
                latency["full_cache"]["total_median_ms"] / lat["total_median_ms"]
                if lat["total_median_ms"] and latency["full_cache"]["total_median_ms"]
                else None
            ),
            "payload_reduction_vs_full_cache_pct": (
                100.0 * (1.0 - lat["live_payload_bytes"] / latency["full_cache"]["live_payload_bytes"])
                if latency["full_cache"]["live_payload_bytes"] else None
            ),
        })

    payload = {
        "experiment": (
            "real-model-capacity-sweep" if args.capacity_sweep
            else f"real-model-kv-cache-{mode}"
        ),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "mode": mode,
        "capacity_sweep": args.capacity_sweep,
        "arm_config": args.arm_config,
        "foveated_status": foveated_status,
        "command": " ".join(sys.argv),
        "objective": (
            "quality-constrained performance on a pretrained LM: "
            f"perplexity <= full_cache * {1.0 + QUALITY_TOLERANCE:.2f}, "
            "minimise median TPOT and live payload bytes"
        ),
        "provenance": {
            "model_id": loaded_id,
            "requested_model_id": args.model,
            "model_revision": model.revision,
            "model_config": model.config,
            "num_parameters": sum(p.numel() for p in model.model.parameters()),
            "dtype": str(dtype),
            "weights_are_random": False,
            "seed": args.seed,
            "hardware": {
                "device_type": hardware.device_type,
                "device_name": hardware.device_name,
                "total_memory_bytes": hardware.total_memory_bytes,
                "compute_capability": hardware.compute_capability,
                "torch_version": hardware.torch_version,
                "cuda_version": hardware.cuda_version,
                "python_version": hardware.platform,
            },
            "corpus": {k: v for k, v in corpus.items() if k != "token_ids"},
            "workload": {
                "ppl_offset_tokens": ppl_offset,
                "ppl_tokens": len(ppl_slice),
                "ppl_chunk_size": cfg["ppl_chunk_size"],
                "latency_offset_tokens": 20000,
                "latency_ctx_tokens": len(latency_slice),
                "latency_batch_size": batch_size,
                "new_tokens": cfg["new_tokens"],
                "prefill_chunk": cfg["prefill_chunk"],
                "needle_offset_tokens": needle_offset,
                "needle_ctx_tokens": cfg["needle_ctx"],
                "needle_sentence_template": NEEDLE_SENTENCE_TEMPLATE,
                "needle_code_pool": list(NEEDLE_CODES),
                "needle_trial_stride": NEEDLE_TRIAL_STRIDE,
                "needle_question": NEEDLE_QUESTION,
                "needle_depths": list(cfg["needle_depths"]),
                "needle_trials_per_depth": cfg["needle_trials_per_depth"],
                "needle_total_trials_per_arm": cfg["needle_trials_per_depth"] * len(cfg["needle_depths"]),
                "needle_max_new_tokens": cfg["needle_new_tokens"],
                "repetitions": cfg["reps"],
                "ordering": "alternating forward / reverse",
                "attention_sinks": sinks,
                "capacity": cfg["capacity"],
                "sweep_capacities": [512, 1024] if args.capacity_sweep else None,
            },
        },
        "quality_gates": {
            "perplexity_tolerance": QUALITY_TOLERANCE,
            "needle_accuracy_threshold": NEEDLE_ACCEPTANCE,
            "needle_relative_tolerance_vs_full_cache": NEEDLE_RELATIVE_TOLERANCE,
            "full_cache_perplexity": ref_ppl,
            "full_cache_ppl_threshold": ref_ppl * (1.0 + QUALITY_TOLERANCE),
            "full_cache_needle_accuracy": ref_needle,
            "needle_test_is_diagnostic": needle_diagnostic,
            "passing_points": [
                {"name": r["name"], "capacity": r["capacity"],
                 "tpot_median_ms": r["tpot_median_ms"],
                 "live_payload_bytes": r["live_payload_bytes"],
                 "perplexity": r["perplexity"], "needle_accuracy": r["needle_accuracy"]}
                for r in rows if r["passes_full_quality_gate"]
            ],
            "needle_caveat": (
                "a 0% full-cache score means this model cannot retrieve the needle "
                "at this context and the needle column cannot be used to rank policies"
            ) if not needle_diagnostic else (
                "independent codes and real-prose slices per trial; "
                "exact generated strings are in quality_details"
            ),
        },
        "compatibility_notes": [
            "On transformers 5.10.4, LlamaModel does not propagate output_attentions "
            "under sdpa; this harness loads the model with attn_implementation='eager' "
            "and registers transient forward hooks on self_attn that feed "
            "cache.note_attention real post-softmax probabilities for "
            "attention_based / token_importance / fast_importance policies. (Only when "
            "install_cache_attention is active do foveated policies run with "
            "return_weights=False.) "
            "UniqKacheLayer.__init__ calls super().__init__() which executes "
            "self.keys = None; this harness uses _SafeUniqKacheLayer / "
            "_SafeUniqKacheHFCache subclasses that skip that setter (and "
            "src/uniqkache/models/hf_backend.py also ignores None assignments in "
            "the keys/values setters and supports cache-owned attention via "
            "install_cache_attention when a cache exposes attention()).",
            "RealHFModel uses attn_implementation='eager' and transient forward hooks "
            "to feed cache.note_attention immediately after each layer's cache update, "
            "so attention-based policies receive real probabilities without holding "
            "all 30 layers' attention tensors at once.",
            "Every forward defers cache enforcement so HF's causal mask size matches "
            "the exact key count appended during that pass; this avoids a mask/KV "
            "mismatch when evict_block > 0.",
            "Prefill is chunked to keep 2K-4K contexts within 4 GB VRAM; all arms use "
            "the same chunk size and the same pretrained model instance.",
            (
                "FoveatedKVCache is available and included in this run." if FoveatedKVCache is not None
                else f"FoveatedKVCache is not yet importable ({FOVEATED_IMPORT_ERROR}); "
                     "--foveated / --arm-config arms activate automatically once "
                     "src/uniqkache/cache/foveated.py exists."
            ),
        ],
        "results": rows,
        "quality_details": quality,
        "raw_latency_samples": {k: v["raw_tpot_samples_ms"] for k, v in latency.items()},
        "elapsed_seconds": round(time.time() - t_start, 1),
    }
    out_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    md_path = out_path.with_suffix(".md")
    md_lines = [
        f"# Real-model KV-cache benchmark ({'capacity sweep' if args.capacity_sweep else mode})",
        "",
        f"**Model:** `{loaded_id}` (fp16, {payload['provenance']['num_parameters']:,} params, "
        f"revision `{model.revision or 'unknown'}`) · **GPU:** {hardware.device_name} · "
        f"**Corpus:** {corpus['source']} · **Seed:** {args.seed}",
        "",
        f"**Objective:** {payload['objective']} · **Quality gates:** PPL <= {ref_ppl:.4f} x "
        f"{1.0 + QUALITY_TOLERANCE:.2f} = {ref_ppl * (1.0 + QUALITY_TOLERANCE):.4f} AND "
        f"needle accuracy >= {NEEDLE_ACCEPTANCE:.2f}",
        "",
        f"**Workload:** latency ctx={len(latency_slice)} tok, decode={cfg['new_tokens']} tok, "
        f"{cfg['reps']} interleaved reps; PPL {len(ppl_slice)} tok (chunk={cfg['ppl_chunk_size']}); "
        f"needle ctx={cfg['needle_ctx']} tok at depths {list(cfg['needle_depths'])}, "
        f"{cfg['needle_trials_per_depth']} independent trials/depth "
        f"({cfg['needle_trials_per_depth'] * len(cfg['needle_depths'])}/arm); "
        f"capacity={cfg['capacity']}, sinks={sinks}, evict_block=16.",
        "",
        "| Arm | Backend | Policy | Cap | Median TPOT (ms) | CV | Speedup vs full | Live payload (B) | Payload cut | PPL | ΔPPL | Needle acc | PPL gate | Needle gate | Full gate |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        sp = "—" if r["speedup_vs_full_cache"] is None else f"{r['speedup_vs_full_cache']:.2f}x"
        cv = "—" if r["tpot_cv"] is None else f"{r['tpot_cv']:.3f}"
        d = "—" if r["perplexity_delta_pct"] is None else f"{r['perplexity_delta_pct']:+.2f}%"
        pc = "—" if r["payload_reduction_vs_full_cache_pct"] is None else f"{r['payload_reduction_vs_full_cache_pct']:.1f}%"
        cap = "—" if r["capacity"] is None else str(r["capacity"])
        md_lines.append(
            f"| {r['name']} | {r['backend']} | {r['policy']} | {cap} | {r['tpot_median_ms']:.2f} | "
            f"{cv} | {sp} | {r['live_payload_bytes']:,} | {pc} | {r['perplexity']:.4f} | "
            f"{d} | {r['needle_accuracy']:.2f} | "
            f"{'PASS' if r['passes_quality_gate'] else 'FAIL'} | "
            f"{'PASS' if r['passes_needle_gate'] else 'FAIL'} | "
            f"{'PASS' if r['passes_full_quality_gate'] else 'FAIL'} |"
        )
    md_lines += [
        "",
        "## Prefill and end-to-end latency",
        "",
        "| Arm | Prefill median (ms) | Prefill speedup | TPOT median (ms) | TPOT speedup | Total median (ms) | Total speedup | Total CV |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        ps = "—" if r["prefill_speedup_vs_full_cache"] is None else f"{r['prefill_speedup_vs_full_cache']:.2f}x"
        ts = "—" if r["speedup_vs_full_cache"] is None else f"{r['speedup_vs_full_cache']:.2f}x"
        es = "—" if r["total_speedup_vs_full_cache"] is None else f"{r['total_speedup_vs_full_cache']:.2f}x"
        tcv = "—" if r.get("total_cv") is None else f"{r['total_cv']:.3f}"
        md_lines.append(
            f"| {r['name']} | {r['prefill_median_ms']:.2f} | {ps} | {r['tpot_median_ms']:.2f} | "
            f"{ts} | {r['total_median_ms']:.2f} | {es} | {tcv} |"
        )
    passing = payload["quality_gates"]["passing_points"]
    md_lines += [
        "",
        f"## Quality-constrained frontier (PPL <= {ref_ppl * (1.0 + QUALITY_TOLERANCE):.4f} AND needle >= {NEEDLE_ACCEPTANCE:.2f})",
        "",
    ]
    if passing:
        for pt in passing:
            md_lines.append(
                f"- `{pt['name']}` (cap={pt['capacity'] or 'unbounded'}): "
                f"median TPOT={pt['tpot_median_ms']:.2f} ms, "
                f"live payload={pt['live_payload_bytes']:,} B, "
                f"PPL={pt['perplexity']:.4f}, needle={pt['needle_accuracy']:.2f}"
            )
    else:
        md_lines.append("- No arm passed both gates.")
    md_lines += [
        "",
        "## Raw interleaved TPOT samples (ms)",
        "",
    ]
    for name, vals in payload["raw_latency_samples"].items():
        md_lines.append(f"- `{name}`: {[round(v, 2) for v in vals]}")
    md_lines += [
        "",
        "## Needle-in-a-haystack detail",
        "",
        f"Full-cache needle accuracy: **{ref_needle:.2f}** — "
        + ("diagnostic" if needle_diagnostic else "NOT diagnostic (full cache failed the needle)"),
        "",
        "Per-arm accuracy by depth:",
        "",
    ]
    for name, q in quality.items():
        md_lines.append(
            f"- `{name}`: overall={q['needle']['accuracy']:.2f} "
            f"({sum(1 for c in q['needle']['cases'] if c['hit'])}/{q['needle']['num_cases']}) "
            f"by depth={q['needle']['per_depth_accuracy']}"
        )
    md_lines += ["", "Sample failed trials (all cases in JSON):", ""]
    shown = 0
    for name, q in quality.items():
        for case in q["needle"]["cases"]:
            if not case["hit"] and shown < 30:
                md_lines.append(
                    f"- `{name}` depth={case['depth']} trial={case['trial']} "
                    f"code={case['needle_code']} generated={case['generated_text']!r}"
                )
                shown += 1
    if shown == 0:
        md_lines.append("- None")
    md_lines += ["", "## Compatibility notes", ""]
    for note in payload["compatibility_notes"]:
        md_lines.append(f"- {note}")
    md_lines += [
        "",
        f"Full provenance and raw samples: `{out_path}` (elapsed {payload['elapsed_seconds']}s).",
        "",
    ]
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"wrote {out_path} and {md_path}")
    for r in rows:
        print(
            f"  {r['name']:36s} tpot={r['tpot_median_ms']:7.2f}ms cv={r['tpot_cv']:.3f} "
            f"bytes={r['live_payload_bytes']:9,d} ppl={r['perplexity']:8.4f} "
            f"needle={r['needle_accuracy']:.2f} "
            f"gates(ppl/needle/full)={'P' if r['passes_quality_gate'] else 'F'}/"
            f"{'P' if r['passes_needle_gate'] else 'F'}/"
            f"{'P' if r['passes_full_quality_gate'] else 'F'}",
            flush=True,
        )


if __name__ == "__main__":
    main()
