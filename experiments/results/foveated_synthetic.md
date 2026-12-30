# FoveatedKV synthetic benchmark (ctx=512, new=32, capacity=256)

Bit-exact non-evicting check: `True`

| Arm | TPOT median (ms) | CV | vs full_cache | vs TI+fast | Payload B | Payload Δ | ΔPPL % | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| full_cache (reference) | 12.69 | 0.088 | 1.00x | 1.00x | 2,224,128 | +0.0% | +0.000% | PASS |
| token_importance (reference) | 26.30 | 0.030 | 0.48x | 0.48x | 1,048,576 | +52.9% | +0.037% | PASS |
| token_importance + fast (B=16) | 12.74 | 0.050 | 1.00x | 1.00x | 1,040,384 | +53.2% | +0.057% | PASS |
| streaming_int8 (full) | 16.51 | 0.056 | 0.77x | 0.77x | 811,008 | +63.5% | +0.001% | PASS |
| foveated fused dense (lossless) | 11.79 | 0.034 | 1.08x | 1.08x | 2,224,128 | +0.0% | +0.000% | PASS |
| foveated fused exact_topk=128 (lossless) | 13.25 | 0.052 | 0.96x | 0.96x | 2,224,128 | +0.0% | +0.034% | PASS |
| foveated int8 dense (lossless) | 14.62 | 0.038 | 0.87x | 0.87x | 811,008 | +63.5% | +0.001% | PASS |
| foveated int8 exact_topk=128 (lossless) | 15.85 | 0.057 | 0.80x | 0.80x | 811,008 | +63.5% | +0.160% | PASS |
