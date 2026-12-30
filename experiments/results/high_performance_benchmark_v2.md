# High-performance KV-cache benchmark (interleaved)

**Objective:** quality-constrained: perplexity <= full_cache * 1.01, minimise median TPOT and cache payload bytes
**Device:** NVIDIA GeForce RTX 3050 Laptop GPU · torch 2.14.1+cu126 · ctx=512 · gen=32 · capacity=256 · reps=5 (alternating)

> Quality is measured on a randomly-initialised synthetic transformer: it is a diagnostic of cache information loss, not a language-modelling result.

| Configuration | Median TPOT (ms) | CV | Speedup vs best reference bounded | Cache payload (B) | Perplexity | ΔPPL | Quality gate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| full_cache (reference) | 31.26 | 0.080 | 1.84× | 2,224,128 | 2146.5610 | +0.000% | PASS |
| sliding_window (reference) | 42.34 | 0.092 | 1.36× | 1,048,576 | 2142.1509 | -0.205% | PASS |
| attention_based (reference) | 42.98 | 0.044 | 1.34× | 1,048,576 | 2147.3462 | +0.037% | PASS |
| token_importance (reference) | 57.50 | 0.054 | 1.00× | 1,048,576 | 2147.3462 | +0.037% | PASS |
| token_importance + fast storage | 30.49 | 0.088 | 1.89× | 1,040,384 | 2147.7844 | +0.057% | PASS |
| fast_importance (block=0) | 51.96 | 0.030 | 1.11× | 1,048,576 | 2147.3462 | +0.037% | PASS |
| fast_importance (block=8) | 33.92 | 0.083 | 1.70× | 1,032,192 | 2147.6104 | +0.049% | PASS |
| fast_importance (block=16) | 31.36 | 0.049 | 1.83× | 1,040,384 | 2147.7844 | +0.057% | PASS |
| streaming_int8 (full cache) | 40.64 | 0.120 | 1.41× | 811,008 | 2146.5774 | +0.001% | PASS |
| streaming_int8 + fast (block=16) | 39.71 | 0.174 | 1.45× | 475,136 | 2147.7915 | +0.057% | PASS |

## Correctness gate

- `FastKVCache` (evict_block=0) reproduces reference `KVCache` bit-for-bit: **True**
- `StreamingQuantKVCache` (lossy int8) reproduces reference tokens: **True** (int8 compression is lossy by design)

## Raw per-step TPOT samples (ms)

- full_cache (reference): [36.75, 32.32, 31.26, 29.96, 29.69]
- sliding_window (reference): [51.91, 40.49, 42.34, 43.61, 41.99]
- attention_based (reference): [46.97, 41.28, 43.09, 42.48, 42.98]
- token_importance (reference): [60.55, 57.5, 52.53, 60.66, 55.44]
- token_importance + fast storage: [36.16, 29.22, 30.49, 33.22, 28.65]
- fast_importance (block=0): [51.52, 52.49, 49.16, 53.93, 51.96]
- fast_importance (block=8): [33.92, 30.92, 31.43, 36.7, 38.13]
- fast_importance (block=16): [31.52, 31.05, 31.36, 35.14, 31.08]
- streaming_int8 (full cache): [44.81, 40.64, 45.73, 32.02, 39.35]
- streaming_int8 + fast (block=16): [41.79, 39.71, 32.52, 25.08, 40.03]
