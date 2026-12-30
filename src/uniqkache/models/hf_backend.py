"""Hugging Face backend.

STATUS: **Experimental.** Supports full-cache and bounded evicting cache policies.

What works
----------
Any ``AutoModelForCausalLM`` can be run through UniqKache's runtime and measured
with UniqKache's harness: TTFT, TPOT, throughput, peak device memory and
perplexity, all recorded in the standard
:class:`~uniqkache.metrics.record.BenchmarkRecord` schema.

Both full-cache and evicting policies (such as ``sliding_window``,
``attention_based`` / H2O, ``lru``, etc.) are supported end-to-end. In
``transformers`` 5.x, custom cache layers subclassing ``CacheLayerMixin``
(:class:`UniqKacheLayer`) and :class:`UniqKacheHFCache` route append and eviction
operations directly through :class:`~uniqkache.cache.kv_cache.KVCache`, eliminating
duplicate memory overhead.
"""

from __future__ import annotations

import inspect
import weakref
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Iterator

import torch

from uniqkache.cache.kv_cache import KVCache
from uniqkache.cache.types import CacheConfig
from uniqkache.utils.device import resolve_device
from uniqkache.utils.errors import BackendError
from uniqkache.utils.logging import get_logger

_log = get_logger(__name__)

_CACHE_ADAPTERS: weakref.WeakKeyDictionary[KVCache, UniqKacheHFCache] = weakref.WeakKeyDictionary()


def _require_transformers() -> Any:
    """Import transformers, or explain how to install it."""
    try:
        import transformers
    except ImportError as exc:
        raise BackendError(
            "the Hugging Face backend requires the 'hf' extra. Install with:\n"
            '    pip install -e ".[hf]"'
        ) from exc
    return transformers


def _extract_layer_kv(
    hf_cache: Any, layer_idx: int
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Extract (keys, values) tensors for ``layer_idx`` from an HF cache structure.

    Supports:
    - Transformers >= 4.49 / 5.x ``DynamicCache`` with ``layers`` attribute
      containing per-layer cache objects exposing ``keys`` and ``values``.
    - Transformers 4.40 - 4.48 ``DynamicCache`` with ``key_cache`` and ``value_cache``
      lists of layer tensors.
    - Legacy ``past_key_values`` tuples or lists of ``(key, value)`` pairs.
    - Any cache structure subscriptable by layer index returning a ``(key, value)`` pair.
    """
    if hf_cache is None:
        return None, None

    # Transformers 5.x / layers-based Cache API
    if hasattr(hf_cache, "layers"):
        layers = hf_cache.layers
        try:
            if layer_idx < len(layers):
                layer = layers[layer_idx]
                keys = getattr(layer, "keys", None)
                values = getattr(layer, "values", None)
                if keys is not None and values is not None:
                    return keys, values
                if isinstance(layer, (tuple, list)) and len(layer) >= 2:
                    return layer[0], layer[1]
        except (TypeError, IndexError, KeyError):
            pass
        return None, None

    # Transformers 4.40 - 4.48 DynamicCache (.key_cache, .value_cache)
    if hasattr(hf_cache, "key_cache") and hasattr(hf_cache, "value_cache"):
        key_cache = hf_cache.key_cache
        value_cache = hf_cache.value_cache
        try:
            keys = key_cache[layer_idx] if layer_idx < len(key_cache) else None
            values = value_cache[layer_idx] if layer_idx < len(value_cache) else None
            return keys, values
        except (TypeError, IndexError, KeyError):
            return None, None

    # Legacy past_key_values tuple/list or custom subscriptable Cache
    try:
        pair = hf_cache[layer_idx]
        if isinstance(pair, (tuple, list)) and len(pair) >= 2:
            return pair[0], pair[1]
        if hasattr(pair, "keys") and hasattr(pair, "values"):
            return pair.keys, pair.values
    except (TypeError, IndexError, KeyError):
        pass

    return None, None


if TYPE_CHECKING:
    import transformers.cache_utils as _hf_cache_utils

    _CacheBase = _hf_cache_utils.Cache
    _DynamicLayerBase = _hf_cache_utils.DynamicLayer
else:
    try:
        import transformers.cache_utils as _hf_cache_utils

        _CacheBase = getattr(_hf_cache_utils, "Cache", object)
        _DynamicLayerBase = getattr(
            _hf_cache_utils, "DynamicLayer", getattr(_hf_cache_utils, "CacheLayerMixin", object)
        )
    except ImportError:
        _CacheBase = object
        _DynamicLayerBase = object


class UniqKacheLayer(_DynamicLayerBase):  # type: ignore[misc,valid-type]
    """Delegate storage and eviction without extending the owner's KVCache lifetime."""

    def __init__(self, kv_cache: KVCache, layer_idx: int) -> None:
        self._kv_cache_ref = weakref.ref(kv_cache)
        self.layer_idx = layer_idx
        if _DynamicLayerBase is not object:
            super().__init__()
        if getattr(kv_cache, "shared_mask_across_layers", False):
            # HF builds one causal mask for every layer, so per-layer resident
            # lengths must stay equal; tell the cache to compact to a common
            # effective budget while it is driven through the HF adapter.
            kv_cache._hf_shared_mask = True

    @property
    def kv_cache(self) -> KVCache:
        cache = self._kv_cache_ref()
        if cache is None:
            raise ReferenceError("the KVCache backing this HF layer has been released")
        return cache

    @property
    def keys(self) -> torch.Tensor | None:
        store = self.kv_cache.store.layer(self.layer_idx)
        return store.keys if store.is_initialized else None

    @keys.setter
    def keys(self, value: torch.Tensor | None) -> None:
        # transformers 5.x CacheLayerMixin.__init__ executes ``self.keys = None``.
        # Ignoring None keeps that initialisation from wiping live storage (on
        # the reference LayerStorage ``_keys`` is a real property setter that
        # would otherwise clear ``_keys_buf`` while metadata.num_tokens stays
        # unchanged).
        if value is None:
            return
        store = self.kv_cache.store.layer(self.layer_idx)
        store._keys = value

    @property
    def values(self) -> torch.Tensor | None:
        store = self.kv_cache.store.layer(self.layer_idx)
        return store.values if store.is_initialized else None

    @values.setter
    def values(self, value: torch.Tensor | None) -> None:
        if value is None:
            return
        store = self.kv_cache.store.layer(self.layer_idx)
        store._values = value

    @property
    def is_initialized(self) -> bool:
        return self.kv_cache.store.layer(self.layer_idx).is_initialized

    @is_initialized.setter
    def is_initialized(self, value: bool) -> None:
        pass

    def get_seq_length(self) -> int:
        return self.kv_cache.num_tokens(self.layer_idx)

    def get_max_length(self) -> int | None:  # type: ignore[override]
        return self.kv_cache.config.capacity_for_layer(self.layer_idx)

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        """Mask KV length matching the keys ``update()`` will return.

        ``update()`` appends ``query_length`` rows and then (only when
        enforcement is active) trims to the post-enforcement occupancy. Under
        ``defer_enforcement`` -- which is how ``HFBackend`` and the real-model
        harness run every forward pass -- ``auto_enforce`` is False, so the
        resident keys are exactly ``cur_len + query_length``. Capping at
        ``capacity`` there made the causal mask shorter than the K/V actually
        returned whenever ``evict_block`` trims below capacity. When enforcement
        is active we predict the trimmed length instead, so the mask and keys
        agree in both modes.

        Caches that vary token budgets per layer (FoveatedKV's depth pyramid)
        share one causal mask across all HF layers, so they must publish the
        maximum resident length across layers; layers below that length are
        padded to it in :meth:`update` with masked-out keys.
        """
        cache = self.kv_cache
        cur_len = self.get_seq_length()
        query_length = int(query_length)
        if getattr(cache, "shared_mask_across_layers", False):
            cache._hf_shared_mask = True
            if cache.auto_enforce and cache.config.capacity is not None:
                predictor = getattr(cache, "expected_tokens_after_append", None)
                if callable(predictor):
                    lengths = [
                        int(predictor(i, query_length)) for i in range(cache.num_layers)
                    ]
                    kv_len = max(lengths) if lengths else cur_len + query_length
                else:
                    kv_len = max(
                        cache.num_tokens(i) for i in range(cache.num_layers)
                    ) + query_length
            else:
                kv_len = (
                    max(cache.num_tokens(i) for i in range(cache.num_layers))
                    + query_length
                )
            cache._pending_mask_len = kv_len
            return kv_len, 0

        expected = cur_len + query_length
        cap = self.get_max_length()
        if cap is not None and cap > 0 and cache.auto_enforce and expected > cap:
            predictor = getattr(cache, "expected_tokens_after_append", None)
            if callable(predictor):
                return int(predictor(self.layer_idx, query_length)), 0
            block = getattr(cache, "evict_block", 0)
            sinks = getattr(cache.config, "attention_sinks", 0)
            target = cap - block if block else cap
            target = max(target, min(sinks + 1, cap), 1)
            return target, 0
        return expected, 0

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cache = self.kv_cache
        cache.append(self.layer_idx, key_states, value_states)
        if getattr(cache, "_hf_sparse_attention", False) and callable(
            getattr(cache, "attention", None)
        ):
            # The patched attention interface reads the cache directly, so
            # avoid materialising/dequantising every resident token here.
            return key_states, value_states
        k, v = cache.get(self.layer_idx)
        return k, v

    def reset(self) -> None:
        self.kv_cache.store.layer(self.layer_idx).clear()

    def crop(self, tokens_to_remove: int) -> None:
        if tokens_to_remove == 0:
            return
        cur_len = self.get_seq_length()
        if tokens_to_remove > 0:
            if tokens_to_remove >= cur_len:
                return
            remove = cur_len - tokens_to_remove
        else:
            remove = abs(tokens_to_remove)
        if remove >= cur_len:
            self.reset()
            return
        keep = cur_len - remove
        evict_indices = torch.arange(
            keep, cur_len, device=self.kv_cache.store.layer(self.layer_idx).resident_device
        )
        self.kv_cache.evict(self.layer_idx, indices=evict_indices)


class UniqKacheHFCache(_CacheBase):  # type: ignore[misc,valid-type]
    """Borrow a KVCache; the caller must retain it while using this adapter."""

    def __init__(self, kv_cache: KVCache) -> None:
        # Registry values must not keep their WeakKeyDictionary keys alive.
        self._kv_cache_ref = weakref.ref(kv_cache)
        layers: list[Any] = [UniqKacheLayer(kv_cache, idx) for idx in range(kv_cache.num_layers)]
        if _CacheBase is not object:
            super().__init__(layers=layers)
        else:
            self.layers = layers

    @property
    def kv_cache(self) -> KVCache:
        cache = self._kv_cache_ref()
        if cache is None:
            raise ReferenceError("the KVCache backing this HF adapter has been released")
        return cache

    def __getitem__(self, layer_idx: int) -> UniqKacheLayer:
        return self.layers[layer_idx]  # type: ignore[return-value]

    def __len__(self) -> int:
        return len(self.layers)

    def get_seq_length(self, layer_idx: int | None = 0) -> int:
        idx = layer_idx if layer_idx is not None else 0
        if 0 <= idx < len(self.layers):
            return self[idx].get_seq_length()
        return 0

    def get_max_length(self, layer_idx: int | None = None) -> int | None:  # type: ignore[override]
        if layer_idx is not None:
            if 0 <= layer_idx < len(self.layers):
                return self[layer_idx].get_max_length()
            return None
        cap = self.kv_cache.capacity
        if cap is None or isinstance(cap, int):
            return cap
        return max(cap) if cap else None

    def get_mask_sizes(self, query_length: int, layer_idx: int = 0) -> tuple[int, int]:
        if 0 <= layer_idx < len(self.layers):
            return self[layer_idx].get_mask_sizes(query_length)
        cur_len = self.get_seq_length(layer_idx)
        return cur_len + query_length, 0

    def reset(self) -> None:
        for idx in range(len(self.layers)):
            self[idx].reset()


class HFBackend:
    """Adapter exposing a Hugging Face causal LM as a
    :class:`~uniqkache.models.base.LanguageModel`.

    Prefer :meth:`from_pretrained`. Constructing directly is supported for
    already-loaded models, which is how the test suite exercises this path
    without a download.
    """

    def __init__(
        self,
        model: Any,
        *,
        identifier: str,
        tokenizer: Any = None,
        revision: str | None = None,
        weights_are_random: bool = False,
        attn_implementation: str | None = None,
    ) -> None:
        self.model = model.eval()
        self.identifier = identifier
        self.tokenizer = tokenizer
        self.revision = revision
        self._weights_are_random = weights_are_random
        self.attn_implementation = attn_implementation
        if attn_implementation is not None:
            self._set_attn_implementation(attn_implementation)

        config = model.config
        self._num_layers = int(getattr(config, "num_hidden_layers", 0))
        self._num_kv_heads = int(
            getattr(config, "num_key_value_heads", getattr(config, "num_attention_heads", 0))
        )
        self._hidden_size = int(getattr(config, "hidden_size", 0))
        self._num_heads = int(getattr(config, "num_attention_heads", 1))
        self._mirrored_bytes: int = 0  # K/V mirrored into UniqKache so far
        self._hf_cache: Any = None
        if self._num_layers < 1 or self._num_kv_heads < 1:
            raise BackendError(
                f"could not determine layer/head counts from {type(config).__name__}; "
                "this architecture is not supported by the HF backend"
            )
        head_dim = getattr(config, "head_dim", None)
        self._head_dim = (
            int(head_dim) if head_dim is not None else self._hidden_size // max(1, self._num_heads)
        )
        self._vocab_size = int(getattr(config, "vocab_size", 0))
        self._device = next(model.parameters()).device
        self._dtype = next(model.parameters()).dtype
        try:
            sig = inspect.signature(self.model.forward)
            has_var_kwargs = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            self._accepts_position_ids = "position_ids" in sig.parameters or has_var_kwargs
            self._accepts_cache_position = "cache_position" in sig.parameters or has_var_kwargs
        except Exception:
            self._accepts_position_ids = True
            self._accepts_cache_position = True

    # ------------------------------------------------------------------

    @classmethod
    def from_pretrained(
        cls,
        model_id: str,
        *,
        dtype: torch.dtype = torch.float32,
        device: str = "auto",
        revision: str | None = None,
        local_files_only: bool = False,
        attn_implementation: str | None = None,
    ) -> HFBackend:
        """Load a model and tokenizer from the Hugging Face Hub or a local cache.

        Raises
        ------
        BackendError
            If the model cannot be loaded. The underlying error is chained so
            the real cause (missing weights, no disk space, gated repo) is
            visible rather than replaced by a generic message.
        """
        transformers = _require_transformers()
        resolved = resolve_device(device)

        try:
            tokenizer = transformers.AutoTokenizer.from_pretrained(
                model_id, revision=revision, local_files_only=local_files_only
            )
            load_kwargs: dict[str, Any] = {
                "revision": revision,
                "dtype": dtype,
                "local_files_only": local_files_only,
            }
            if attn_implementation is not None:
                load_kwargs["attn_implementation"] = attn_implementation
            model = transformers.AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
        except Exception as exc:
            raise BackendError(
                f"could not load Hugging Face model {model_id!r} (revision={revision!r}, "
                f"local_files_only={local_files_only}): {exc}"
            ) from exc

        model = model.to(resolved)
        return cls(
            model,
            identifier=model_id,
            tokenizer=tokenizer,
            revision=revision,
            weights_are_random=False,
            attn_implementation=attn_implementation,
        )

    # ------------------------------------------------------------------
    # Attention implementation / hooks (transformers 5.x sdpa gap)
    # ------------------------------------------------------------------

    def _set_attn_implementation(self, implementation: str) -> None:
        """Switch the model's attention backend, tolerating stub models."""
        setter = getattr(self.model, "set_attn_implementation", None)
        if callable(setter):
            try:
                setter(implementation)
            except Exception:
                pass
        config = getattr(self.model, "config", None)
        if config is not None:
            try:
                config._attn_implementation = implementation
            except Exception:
                pass

    def _attention_modules(self) -> list[Any]:
        """Attention submodules in layer order (Llama-style or generic)."""
        inner = getattr(self.model, "model", None)
        layers = getattr(inner, "layers", None)
        if layers is not None:
            modules = [getattr(layer, "self_attn", None) for layer in layers]
            if modules and all(m is not None for m in modules):
                return modules
        found: list[Any] = []
        for name, module in self.model.named_modules():
            if name.endswith("self_attn") or name.endswith(".attention") or name.endswith(".attn"):
                found.append(module)
        return found

    # ------------------------------------------------------------------

    @property
    def num_layers(self) -> int:
        return self._num_layers

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    @property
    def weights_are_random(self) -> bool:
        return self._weights_are_random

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
            "hidden_size": self._hidden_size,
            "vocab_size": self._vocab_size,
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
        """Build the matching :class:`CacheConfig` for this model."""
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

    # ------------------------------------------------------------------

    def forward(
        self,
        input_ids: torch.Tensor,
        cache: KVCache | None = None,
        *,
        start_pos: int = 0,
        return_attention: bool = False,
    ) -> tuple[torch.Tensor, list[torch.Tensor] | None]:
        if start_pos == 0:
            self.reset()
        if cache is None:
            return self._forward_impl(
                input_ids, start_pos=start_pos, return_attention=return_attention
            )
        with cache.defer_enforcement() as owner:
            needs_attention = owner and cache.policy is not None and cache.policy.uses_attention
            logits, weights = self._forward_impl(
                input_ids,
                cache,
                start_pos=start_pos,
                return_attention=return_attention or needs_attention,
            )
            if owner and weights is not None:
                mode = "all_queries" if input_ids.shape[1] > 1 else "last_query"
                for idx, attention in enumerate(weights):
                    cache.note_attention(idx, attention, mode=mode)
            return logits, weights if return_attention else None

    def _forward_impl(
        self,
        input_ids: torch.Tensor,
        cache: KVCache | None = None,
        *,
        start_pos: int = 0,
        return_attention: bool = False,
    ) -> tuple[torch.Tensor, list[torch.Tensor] | None]:
        """Run the model, routing cache operations through UniqKache's KVCache."""
        seq = int(input_ids.shape[1])
        cache_position = torch.arange(start_pos, start_pos + seq, device=input_ids.device)

        if cache is not None:
            hf_cache = _CACHE_ADAPTERS.get(cache)
            if hf_cache is None:
                hf_cache = UniqKacheHFCache(cache)
                _CACHE_ADAPTERS[cache] = hf_cache
            past_key_values = hf_cache
        else:
            if self._hf_cache is None:
                transformers = _require_transformers()
                self._hf_cache = transformers.DynamicCache()
            past_key_values = self._hf_cache

        kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "past_key_values": past_key_values,
            "use_cache": True,
            "output_attentions": return_attention,
        }
        if self._accepts_cache_position:
            kwargs["cache_position"] = cache_position
        if self._accepts_position_ids:
            kwargs["position_ids"] = cache_position.unsqueeze(0)

        # transformers 5.x sdpa ignores output_attentions and LlamaModel no
        # longer collects all_attentions. When attention weights are requested,
        # switch to eager (if the backend allows it) and capture per-layer
        # weights from transient forward hooks on the attention modules.
        wants_attention = bool(
            return_attention
            or (
                cache is not None
                and cache.policy is not None
                and getattr(cache.policy, "uses_attention", False)
            )
        )
        handles: list[Any] = []
        hooked: dict[int, torch.Tensor] = {}
        if wants_attention:
            current_impl = getattr(getattr(self.model, "config", None), "_attn_implementation", None)
            if current_impl not in (None, "eager"):
                self._set_attn_implementation("eager")
            for idx, module in enumerate(self._attention_modules()):
                def _hook(
                    _mod: Any, _args: Any, output: Any, layer_idx: int = idx
                ) -> None:
                    weights = output[1] if isinstance(output, (tuple, list)) and len(output) > 1 else None
                    if weights is not None:
                        hooked[layer_idx] = weights

                try:
                    handles.append(module.register_forward_hook(_hook))
                except Exception:
                    continue

        attention_context = (
            install_cache_attention(self.model, cache)
            if cache is not None and callable(getattr(cache, "attention", None))
            else None
        )
        try:
            if attention_context is not None:
                attention_context.__enter__()
            try:
                with torch.no_grad():
                    output = self.model(**kwargs)
            finally:
                if attention_context is not None:
                    attention_context.__exit__(None, None, None)
        finally:
            for handle in handles:
                try:
                    handle.remove()
                except Exception:
                    pass

        output_cache = getattr(output, "past_key_values", past_key_values)
        if cache is not None:
            if output_cache is not past_key_values and not isinstance(
                output_cache, UniqKacheHFCache
            ):
                self._hf_cache = output_cache
                self._mirror_into_cache(cache, start_pos, seq)
        else:
            self._hf_cache = output_cache

        logits = output.logits if hasattr(output, "logits") else output[0]
        attentions = getattr(output, "attentions", None)
        if attentions is not None:
            weights = list(attentions)
        elif hooked:
            weights = [hooked.get(idx) for idx in range(len(hooked))]
        else:
            weights = None
        return logits, weights

    def _mirror_into_cache(self, cache: KVCache, start_pos: int, seq: int) -> None:
        """Copy newly produced K/V into the UniqKache cache for bookkeeping.

        Only the rows for this call's positions are copied, so repeated calls do
        not double-append. Every mirrored byte is also recorded in
        ``self._mirrored_bytes``: the mirror duplicates the model-native cache
        one-for-one, so that counter is exactly the record's
        ``mirror_overhead_bytes``. See the module docstring for the caveat.
        """
        from uniqkache.utils.device import tensor_bytes

        for layer_idx in range(self._num_layers):
            keys, values = _extract_layer_kv(self._hf_cache, layer_idx)
            if keys is None or values is None:
                raise BackendError(
                    f"could not extract K/V tensors for layer {layer_idx} from "
                    f"{type(self._hf_cache).__name__}; unsupported cache layout"
                )
            new_keys = keys[:, :, start_pos : start_pos + seq, :]
            new_values = values[:, :, start_pos : start_pos + seq, :]
            if new_keys.numel():
                self._mirrored_bytes += tensor_bytes(new_keys) + tensor_bytes(new_values)
            cache.append(layer_idx, new_keys, new_values)

    @property
    def mirrored_bytes(self) -> int:
        """K/V bytes mirrored into UniqKache caches so far.

        The mirror duplicates the model-native cache one-for-one, so this is
        exactly the run's ``mirror_overhead_bytes``. Zero when nothing has been
        mirrored yet — which, given the mirror copies every forward pass's rows,
        also means no forward pass with a cache ran.
        """
        return self._mirrored_bytes

    def reset(self) -> None:
        """Drop the model's internal cache, starting a fresh sequence.

        The mirror-byte counter is **not** reset: it is a lifetime total for
        this backend instance, matching "how much extra was held over the whole
        run" as reported on the record.
        """
        self._hf_cache = None


def _find_attention_modules(model: Any) -> list[Any]:
    """Attention submodules in layer order (Llama-style or generic)."""
    inner = getattr(model, "model", model)
    layers = getattr(inner, "layers", None)
    if layers is not None:
        modules = [getattr(layer, "self_attn", None) for layer in layers]
        if modules and all(m is not None for m in modules):
            return modules
    found: list[Any] = []
    for name, module in model.named_modules():
        if name.endswith("self_attn") or name.endswith(".attention") or name.endswith(".attn"):
            found.append(module)
    return found


@contextmanager
def install_cache_attention(model: Any, cache: Any) -> Iterator[None]:
    """Route HF attention through ``cache.attention`` for the duration of a forward.

    On transformers 5.x ``LlamaAttention`` calls
    ``ALL_ATTENTION_FUNCTIONS.get_interface(impl, eager_attention_forward)``.
    With ``attn_implementation='eager'`` this resolves to the module-global
    ``eager_attention_forward``; we replace it (and the registry entries for
    ``eager``/``sdpa`` when present) so a cache exposing ``attention()`` runs
    its own fused/sparse attention instead of dense eager attention. The
    original functions and the cache flag are restored on exit.
    """
    try:
        import transformers.models.llama.modeling_llama as llama_mod
    except ImportError:
        llama_mod = None  # type: ignore[assignment]

    modules = _find_attention_modules(model)
    attached: list[Any] = []
    for idx, module in enumerate(modules):
        if getattr(module, "_uniqkache_cache", None) is not cache:
            try:
                module._uniqkache_cache = cache
                attached.append(module)
            except Exception:
                pass
        if getattr(module, "layer_idx", None) is None:
            try:
                module.layer_idx = idx
            except Exception:
                pass

    originals: dict[str, Any] = {}
    if llama_mod is not None:
        original_eager = getattr(llama_mod, "eager_attention_forward", None)

        def _patched(
            module: Any,
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            attention_mask: torch.Tensor | None,
            scaling: float,
            dropout: float = 0.0,
            **kwargs: Any,
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            target = getattr(module, "_uniqkache_cache", None)
            if target is None or not callable(getattr(target, "attention", None)):
                return original_eager(
                    module, query, key, value, attention_mask, scaling, dropout=dropout, **kwargs
                )
            layer_idx = int(getattr(module, "layer_idx", 0))
            tq = int(query.shape[2])
            mask = attention_mask if tq > 1 else None
            out, weights = target.attention(
                layer_idx,
                query,
                attn_mask=mask,
                scale=float(scaling),
                return_weights=False,
            )
            return out.transpose(1, 2).contiguous(), weights

        originals["eager"] = original_eager
        llama_mod.eager_attention_forward = _patched
        registry = getattr(llama_mod, "ALL_ATTENTION_FUNCTIONS", None)
        if registry is not None:
            for impl in ("eager", "sdpa"):
                if impl in registry:
                    originals[f"registry:{impl}"] = registry[impl]
                    registry[impl] = _patched

    previous_flag = getattr(cache, "_hf_sparse_attention", False)
    cache._hf_sparse_attention = True
    try:
        yield
    finally:
        cache._hf_sparse_attention = previous_flag
        if llama_mod is not None:
            if "eager" in originals:
                llama_mod.eager_attention_forward = originals["eager"]
            registry = getattr(llama_mod, "ALL_ATTENTION_FUNCTIONS", None)
            if registry is not None:
                for key, fn in originals.items():
                    if key.startswith("registry:"):
                        registry[key.split(":", 1)[1]] = fn
        for module in attached:
            try:
                delattr(module, "_uniqkache_cache")
            except Exception:
                pass


def build_hf_model(spec: Any, *, dtype: torch.dtype, device: str) -> Any:
    """Build an :class:`HFBackend` for a benchmark spec.

    Returns a :class:`~uniqkache.bench.runner._BuiltModel`-compatible object so
    the runner can treat backends uniformly.
    """
    from uniqkache.bench.runner import _BuiltModel  # local import avoids a cycle

    backend = HFBackend.from_pretrained(
        spec.model,
        dtype=dtype,
        device=device,
        revision=spec.model_revision,
        local_files_only=spec.offline,
    )

    def cache_config_factory(
        capacity: int | None, sinks: int, cache_dtype: torch.dtype, cache_device: str
    ) -> CacheConfig:
        return backend.cache_config(
            capacity=capacity,
            attention_sinks=sinks,
            dtype=cache_dtype,
            device=cache_device,
            batch_size=spec.batch_size,
        )

    return _BuiltModel(
        model=backend,
        identifier=backend.identifier,
        revision=backend.revision,
        num_parameters=backend.num_parameters,
        weights_are_random=backend.weights_are_random,
        vocab_size=backend.vocab_size,
        tokenizer=backend.identifier if backend.tokenizer is not None else None,
        config=backend.config,
        cache_config_factory=cache_config_factory,
        is_hf_backend=True,
        mirror_overhead_bytes_fn=lambda: backend.mirrored_bytes,
    )


__all__ = ["HFBackend", "UniqKacheHFCache", "UniqKacheLayer", "_extract_layer_kv", "build_hf_model"]
