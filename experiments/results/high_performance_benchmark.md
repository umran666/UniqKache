# High-performance KV-cache benchmark (interleaved)

**Objective:** quality-constrained: perplexity <= full_cache * 1.01, minimise median TPOT and cache payload bytes
**Device:** NVIDIA GeForce RTX 3050 Laptop GPU · torch 2.14.1+cu126 · ctx=512 · gen=32 · capacity=256 · reps=5 (alternating)

> Quality is measured on a randomly-initialised synthetic transformer: it is a diagnostic of cache information loss, not a language-modelling result.

| Configuration | Median TPOT (ms) | CV | Speedup vs best reference bounded | Cache payload (B) | Perplexity | ΔPPL | Quality gate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| full_cache (reference) | 19.76 | 0.055 | 2.10× | 2,224,128 | 2146.5610 | +0.000% | PASS |
| sliding_window (reference) | 28.22 | 0.088 | 1.47× | 1,048,576 | 2142.1509 | -0.205% | PASS |
| attention_based (reference) | 27.39 | 0.071 | 1.52× | 1,048,576 | 2147.3462 | +0.037% | PASS |
| token_importance (reference) | 41.54 | 0.079 | 1.00× | 1,048,576 | 2147.3462 | +0.037% | PASS |
| token_importance + fast storage | 15.49 | 0.106 | 2.68× | 1,040,384 | 2147.7844 | +0.057% | PASS |
| fast_importance (block=0) | 38.32 | 0.026 | 1.08× | 1,048,576 | 2147.3462 | +0.037% | PASS |
| fast_importance (block=8) | 17.18 | 0.044 | 2.42× | 1,032,192 | 2147.6104 | +0.049% | PASS |
| fast_importance (block=16) | 15.53 | 0.072 | 2.67× | 1,040,384 | 2147.7844 | +0.057% | PASS |
| streaming_int8 (full cache) | 17.15 | 0.058 | 2.42× | 811,008 | 2146.5774 | +0.001% | PASS |
| streaming_int8 + fast (block=16) | 21.06 | 0.052 | 1.97× | 475,136 | 2147.7915 | +0.057% | PASS |
| streaming_int8 + fast (block=64) | 19.31 | 0.095 | 2.15× | 442,368 | 2147.1689 | +0.028% | PASS |

## Correctness gate

- `FastKVCache` (evict_block=0) reproduces reference `KVCache` bit-for-bit: **True**
- `StreamingQuantKVCache` (lossy int8) reproduces reference tokens: **True** (int8 compression is lossy by design)

## Raw per-step TPOT samples (ms)

- full_cache (reference): [19.81, 21.05, 18.99, 19.76, 17.79]
- sliding_window (reference): [23.97, 27.92, 31.56, 29.6, 28.22]
- attention_based (reference): [25.56, 28.53, 27.39, 31.08, 26.15]
- token_importance (reference): [41.54, 35.54, 44.35, 44.36, 40.3]
- token_importance + fast storage: [17.68, 16.88, 15.08, 12.88, 15.49]
- fast_importance (block=0): [37.42, 37.5, 40.17, 38.32, 38.85]
- fast_importance (block=8): [16.52, 17.18, 18.4, 16.25, 17.37]
- fast_importance (block=16): [15.53, 15.32, 17.68, 17.22, 14.69]
- streaming_int8 (full cache): [17.23, 18.72, 16.24, 17.15, 15.84]
- streaming_int8 + fast (block=16): [20.16, 21.62, 22.95, 19.88, 21.06]
- streaming_int8 + fast (block=64): [19.31, 20.76, 19.8, 18.61, 15.49]
