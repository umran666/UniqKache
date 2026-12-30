# Real-model KV-cache benchmark (quick)

**Model:** `HuggingFaceTB/SmolLM2-135M-Instruct` (fp16, 134,515,008 params, revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`) · **GPU:** NVIDIA GeForce RTX 3050 Laptop GPU · **Corpus:** Salesforce/wikitext/wikitext-2-raw-v1/test · **Seed:** 0

**Objective:** quality-constrained performance on a pretrained LM: perplexity <= full_cache * 1.01, minimise median TPOT and live payload bytes · **Quality gates:** PPL <= 24.8469 x 1.01 = 25.0953 AND needle accuracy >= 0.95

**Workload:** latency ctx=2048 tok, decode=16 tok, 9 interleaved reps; PPL 1024 tok (chunk=32); needle ctx=3072 tok at depths [0.1, 0.5, 0.9], 20 independent trials/depth (60/arm); capacity=256, sinks=4, evict_block=16.

| Arm | Backend | Policy | Cap | Median TPOT (ms) | CV | Speedup vs full | Live payload (B) | Payload cut | PPL | ΔPPL | Needle acc | PPL gate | Needle gate | Full gate |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| full_cache | reference | full_cache | — | 48.57 | 0.056 | 1.00x | 380,436,480 | 0.0% | 24.8469 | +0.00% | 0.75 | PASS | PASS | PASS |
| stream_quant_full | stream_quant | full_cache | — | 66.51 | 0.011 | 0.73x | 212,060,160 | 44.3% | 24.8393 | -0.03% | 0.78 | PASS | PASS | PASS |
| fast_token_importance_cap512 | fast | token_importance | 512 | 52.24 | 0.043 | 0.93x | 94,371,840 | 75.2% | 28.1157 | +13.16% | 0.00 | FAIL | FAIL | FAIL |
| foveated_fused_dense | foveated | full_cache | — | 41.75 | 0.049 | 1.16x | 380,436,480 | 0.0% | 24.8492 | +0.01% | 0.75 | PASS | PASS | PASS |
| foveated_int8_dense | foveated | full_cache | — | 52.45 | 0.031 | 0.93x | 212,060,160 | 44.3% | 24.8476 | +0.00% | 0.78 | PASS | PASS | PASS |

## Prefill and end-to-end latency

| Arm | Prefill median (ms) | Prefill speedup | TPOT median (ms) | TPOT speedup | Total median (ms) | Total speedup | Total CV |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| full_cache | 1580.40 | 1.00x | 48.57 | 1.00x | 2362.47 | 1.00x | 0.025 |
| stream_quant_full | 1741.81 | 0.91x | 66.51 | 0.73x | 2815.52 | 0.84x | 0.005 |
| fast_token_importance_cap512 | 1456.55 | 1.09x | 52.24 | 0.93x | 2296.48 | 1.03x | 0.019 |
| foveated_fused_dense | 821.36 | 1.92x | 41.75 | 1.16x | 1489.54 | 1.59x | 0.023 |
| foveated_int8_dense | 1002.42 | 1.58x | 52.45 | 0.93x | 1853.22 | 1.27x | 0.014 |

## Quality-constrained frontier (PPL <= 25.0953 AND needle >= 0.95)

- `full_cache` (cap=unbounded): median TPOT=48.57 ms, live payload=380,436,480 B, PPL=24.8469, needle=0.75
- `stream_quant_full` (cap=unbounded): median TPOT=66.51 ms, live payload=212,060,160 B, PPL=24.8393, needle=0.78
- `foveated_fused_dense` (cap=unbounded): median TPOT=41.75 ms, live payload=380,436,480 B, PPL=24.8492, needle=0.75
- `foveated_int8_dense` (cap=unbounded): median TPOT=52.45 ms, live payload=212,060,160 B, PPL=24.8476, needle=0.78

## Raw interleaved TPOT samples (ms)

- `full_cache`: [51.29, 51.18, 52.92, 46.63, 46.56, 44.06, 46.8, 48.57, 49.83]
- `stream_quant_full`: [66.51, 66.03, 66.41, 68.37, 67.08, 66.42, 66.49, 67.55, 67.74]
- `fast_token_importance_cap512`: [54.06, 52.24, 49.89, 50.31, 54.53, 50.16, 50.39, 56.63, 52.65]
- `foveated_fused_dense`: [40.16, 39.15, 39.48, 44.45, 44.23, 41.76, 39.41, 43.85, 41.75]
- `foveated_int8_dense`: [52.41, 49.7, 53.76, 52.09, 54.53, 55.95, 52.05, 52.45, 53.18]

## Needle-in-a-haystack detail

Full-cache needle accuracy: **0.75** — diagnostic

Per-arm accuracy by depth:

- `full_cache`: overall=0.75 (45/60) by depth={'0.1': 0.35, '0.5': 0.9, '0.9': 1.0}
- `stream_quant_full`: overall=0.78 (47/60) by depth={'0.1': 0.45, '0.5': 0.9, '0.9': 1.0}
- `fast_token_importance_cap512`: overall=0.00 (0/60) by depth={'0.1': 0.0, '0.5': 0.0, '0.9': 0.0}
- `foveated_fused_dense`: overall=0.75 (45/60) by depth={'0.1': 0.35, '0.5': 0.9, '0.9': 1.0}
- `foveated_int8_dense`: overall=0.78 (47/60) by depth={'0.1': 0.45, '0.5': 0.9, '0.9': 1.0}

Sample failed trials (all cases in JSON):

- `full_cache` depth=0.1 trial=0 code=4-8-2-9 generated=' access code for Vault 7 is 123456789'
- `full_cache` depth=0.1 trial=2 code=2-6-9-4 generated=' access code for Vault 7 is 123456789'
- `full_cache` depth=0.1 trial=4 code=5-9-1-6 generated=' access code for Vault 7 is 123456789'
- `full_cache` depth=0.1 trial=5 code=3-4-7-2 generated=' access code for Vault 7 is 123456789'
- `full_cache` depth=0.1 trial=7 code=1-7-4-0 generated=' access code for Vault 7 is 123456789'
- `full_cache` depth=0.1 trial=8 code=6-0-3-5 generated=' access code for Vault 7 is 123456789'
- `full_cache` depth=0.1 trial=10 code=7-4-9-6 generated=' access code for Vault 7 is 123456789'
- `full_cache` depth=0.1 trial=11 code=0-5-2-8 generated=' access code for Vault 7 is 123456789'
- `full_cache` depth=0.1 trial=12 code=4-1-8-3 generated=' access code for Vault 7 is 123456789'
- `full_cache` depth=0.1 trial=13 code=8-6-0-2 generated=' access code for Vault 7 is 123456789'
- `full_cache` depth=0.1 trial=14 code=3-9-5-7 generated=' access code for Vault 7 is 123456789'
- `full_cache` depth=0.1 trial=16 code=6-8-1-4 generated=' access code for Vault 7 is 123456789'
- `full_cache` depth=0.1 trial=19 code=0-6-9-3 generated=' access code for Vault 7 is 123456789'
- `full_cache` depth=0.5 trial=28 code=5-8-3-0 generated=' access code for Vault 7 is 123456789'
- `full_cache` depth=0.5 trial=29 code=0-1-7-4 generated=' access code for Vault 7 is 000000000'
- `stream_quant_full` depth=0.1 trial=0 code=4-8-2-9 generated=' access code for Vault 7 is 123456789'
- `stream_quant_full` depth=0.1 trial=5 code=3-4-7-2 generated=' access code for Vault 7 is 123456789'
- `stream_quant_full` depth=0.1 trial=7 code=1-7-4-0 generated=' access code for Vault 7 is 123456789'
- `stream_quant_full` depth=0.1 trial=8 code=6-0-3-5 generated=' access code for Vault 7 is 123456789'
- `stream_quant_full` depth=0.1 trial=10 code=7-4-9-6 generated=' access code for Vault 7 is 123456789'
- `stream_quant_full` depth=0.1 trial=11 code=0-5-2-8 generated=' access code for Vault 7 is 123456789'
- `stream_quant_full` depth=0.1 trial=12 code=4-1-8-3 generated=' access code for Vault 7 is 123456789'
- `stream_quant_full` depth=0.1 trial=13 code=8-6-0-2 generated=' access code for Vault 7 is 123456789'
- `stream_quant_full` depth=0.1 trial=16 code=6-8-1-4 generated=' access code for Vault 7 is 123456789'
- `stream_quant_full` depth=0.1 trial=18 code=5-2-4-8 generated=' access code for Vault 7 is 123456789'
- `stream_quant_full` depth=0.1 trial=19 code=0-6-9-3 generated=' access code for Vault 7 is 123456789'
- `stream_quant_full` depth=0.5 trial=28 code=5-8-3-0 generated=' access code for Vault 7 is 123456789'
- `stream_quant_full` depth=0.5 trial=29 code=0-1-7-4 generated=' access code for Vault 7 is 000000000'
- `fast_token_importance_cap512` depth=0.1 trial=0 code=4-8-2-9 generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'
- `fast_token_importance_cap512` depth=0.1 trial=1 code=7-1-5-3 generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'

## Compatibility notes

- On transformers 5.10.4, LlamaModel does not propagate output_attentions under sdpa; this harness loads the model with attn_implementation='eager' and registers transient forward hooks on self_attn that feed cache.note_attention real post-softmax probabilities for attention_based / token_importance / fast_importance policies. (Only when install_cache_attention is active do foveated policies run with return_weights=False.)UniqKacheLayer.__init__ calls super().__init__() which executes self.keys = None; this harness uses _SafeUniqKacheLayer / _SafeUniqKacheHFCache subclasses that skip that setter (and src/uniqkache/models/hf_backend.py also ignores None assignments in the keys/values setters and supports cache-owned attention via install_cache_attention when a cache exposes attention()).
- RealHFModel uses attn_implementation='eager' and transient forward hooks to feed cache.note_attention immediately after each layer's cache update, so attention-based policies receive real probabilities without holding all 30 layers' attention tensors at once.
- Every forward defers cache enforcement so HF's causal mask size matches the exact key count appended during that pass; this avoids a mask/KV mismatch when evict_block > 0.
- Prefill is chunked to keep 2K-4K contexts within 4 GB VRAM; all arms use the same chunk size and the same pretrained model instance.
- FoveatedKVCache is available and included in this run.

Full provenance and raw samples: `C:\Users\shaik\UniqKache\experiments\results\real_model_definitive_v2.json` (elapsed 889.5s).
