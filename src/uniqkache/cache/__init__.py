"""KV cache storage, metadata and the cache facade."""

from __future__ import annotations

from uniqkache.cache.fast_cache import FastKVCache, FastKVStore, FastLayerMetadata, FastLayerStorage
from uniqkache.cache.block_cache import BlockActionKVCache
from uniqkache.cache.foveated import (
    FoveatedKVCache,
    FoveatedKVStore,
    FoveatedLayerMetadata,
    FoveatedLayerStorage,
)
from uniqkache.cache.kv_cache import KVCache
from uniqkache.cache.metadata import LayerMetadata, reduce_attention
from uniqkache.cache.store import KVStore, LayerStorage
from uniqkache.cache.stream_quant import StreamingQuantKVCache
from uniqkache.cache.types import CacheConfig, CacheStats, PolicyState

__all__ = [
    "BlockActionKVCache",
    "CacheConfig",
    "CacheStats",
    "FastKVCache",
    "FastKVStore",
    "FastLayerMetadata",
    "FastLayerStorage",
    "FoveatedKVCache",
    "FoveatedKVStore",
    "FoveatedLayerMetadata",
    "FoveatedLayerStorage",
    "KVCache",
    "KVStore",
    "LayerMetadata",
    "LayerStorage",
    "PolicyState",
    "StreamingQuantKVCache",
    "reduce_attention",
]
