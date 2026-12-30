# FoveatedKV synthetic benchmark (ctx=512, new=32, capacity=256)

Bit-exact non-evicting check: `True`

| Arm | TPOT median (ms) | CV | vs full_cache | vs TI+fast | Payload B | Payload Δ | ΔPPL % | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| full_cache (reference) | 23.17 | 0.167 | 1.00x | 0.99x | 2,224,128 | +0.0% | +0.000% | PASS |
| token_importance (reference) | 37.10 | 0.104 | 0.62x | 0.62x | 1,048,576 | +52.9% | +0.037% | PASS |
| token_importance + fast (B=16) | 23.05 | 0.092 | 1.01x | 1.00x | 1,040,384 | +53.2% | +0.057% | PASS |
| streaming_int8 (full) | 25.24 | 0.081 | 0.92x | 0.91x | 811,008 | +63.5% | +0.001% | PASS |
| foveated fused dense (lossless) | 16.93 | 0.105 | 1.37x | 1.36x | 2,224,128 | +0.0% | +0.000% | PASS |
| foveated fused exact_topk=128 (lossless) | 21.70 | 0.213 | 1.07x | 1.06x | 2,224,128 | +0.0% | +0.034% | PASS |
| foveated int8 dense (lossless) | 24.78 | 0.075 | 0.94x | 0.93x | 811,008 | +63.5% | +0.001% | PASS |
| foveated int8 exact_topk=128 (lossless) | 28.68 | 0.069 | 0.81x | 0.80x | 811,008 | +63.5% | +0.160% | PASS |
