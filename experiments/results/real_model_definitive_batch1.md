# Real-model KV-cache benchmark (quick)

**Model:** `HuggingFaceTB/SmolLM2-135M-Instruct` (fp16, 134,515,008 params, revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`) · **GPU:** NVIDIA GeForce RTX 3050 Laptop GPU · **Corpus:** Salesforce/wikitext/wikitext-2-raw-v1/test · **Seed:** 0

**Objective:** quality-constrained performance on a pretrained LM: perplexity <= full_cache * 1.01, minimise median TPOT and live payload bytes · **Quality gates:** PPL <= 24.8469 x 1.01 = 25.0953 AND needle accuracy >= 0.95

**Workload:** latency ctx=2048 tok, decode=16 tok, 7 interleaved reps; PPL 1024 tok (chunk=32); needle ctx=3072 tok at depths [0.1, 0.5, 0.9], 7 independent trials/depth (21/arm); capacity=256, sinks=4, evict_block=16.

| Arm | Backend | Policy | Cap | Median TPOT (ms) | CV | Speedup vs full | Live payload (B) | Payload cut | PPL | ΔPPL | Needle acc | PPL gate | Needle gate | Full gate |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| full_cache | reference | full_cache | — | 51.26 | 0.060 | 1.00x | 47,554,560 | 0.0% | 24.8469 | +0.00% | 0.81 | PASS | PASS | PASS |
| stream_quant_full | stream_quant | full_cache | — | 64.17 | 0.034 | 0.80x | 26,507,520 | 44.3% | 24.8393 | -0.03% | 0.90 | PASS | PASS | PASS |
| fast_token_importance_cap512 | fast | token_importance | 512 | 53.47 | 0.048 | 0.96x | 11,796,480 | 75.2% | 28.1157 | +13.16% | 0.00 | FAIL | FAIL | FAIL |
| foveated_fused_dense | foveated | full_cache | — | 48.98 | 0.052 | 1.05x | 47,554,560 | 0.0% | 24.8492 | +0.01% | 0.86 | PASS | PASS | PASS |
| foveated_int8_dense | foveated | full_cache | — | 57.20 | 0.043 | 0.90x | 26,507,520 | 44.3% | 24.8476 | +0.00% | 0.90 | PASS | PASS | PASS |

## Prefill and end-to-end latency

| Arm | Prefill median (ms) | Prefill speedup | TPOT median (ms) | TPOT speedup | Total median (ms) | Total speedup | Total CV |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| full_cache | 410.14 | 1.00x | 51.26 | 1.00x | 1248.99 | 1.00x | 0.048 |
| stream_quant_full | 678.37 | 0.60x | 64.17 | 0.80x | 1744.04 | 0.72x | 0.036 |
| fast_token_importance_cap512 | 744.85 | 0.55x | 53.47 | 0.96x | 1623.63 | 0.77x | 0.043 |
| foveated_fused_dense | 800.71 | 0.51x | 48.98 | 1.05x | 1567.92 | 0.80x | 0.040 |
| foveated_int8_dense | 697.39 | 0.59x | 57.20 | 0.90x | 1613.72 | 0.77x | 0.048 |

## Quality-constrained frontier (PPL <= 25.0953 AND needle >= 0.95)

- `full_cache` (cap=unbounded): median TPOT=51.26 ms, live payload=47,554,560 B, PPL=24.8469, needle=0.81
- `stream_quant_full` (cap=unbounded): median TPOT=64.17 ms, live payload=26,507,520 B, PPL=24.8393, needle=0.90
- `foveated_fused_dense` (cap=unbounded): median TPOT=48.98 ms, live payload=47,554,560 B, PPL=24.8492, needle=0.86
- `foveated_int8_dense` (cap=unbounded): median TPOT=57.20 ms, live payload=26,507,520 B, PPL=24.8476, needle=0.90

## Raw interleaved TPOT samples (ms)

- `full_cache`: [53.61, 49.23, 51.98, 49.55, 49.31, 58.68, 51.26]
- `stream_quant_full`: [62.24, 63.5, 61.62, 64.17, 64.24, 68.85, 64.89]
- `fast_token_importance_cap512`: [49.69, 50.15, 51.65, 55.29, 55.17, 56.81, 53.47]
- `foveated_fused_dense`: [43.97, 45.77, 51.87, 47.17, 49.28, 49.95, 48.98]
- `foveated_int8_dense`: [52.91, 53.79, 59.51, 56.11, 58.29, 59.39, 57.2]

## Needle-in-a-haystack detail

Full-cache needle accuracy: **0.81** — diagnostic

Per-arm accuracy by depth:

- `full_cache`: overall=0.81 (17/21) by depth={'0.1': 0.42857142857142855, '0.5': 1.0, '0.9': 1.0}
- `stream_quant_full`: overall=0.90 (19/21) by depth={'0.1': 0.7142857142857143, '0.5': 1.0, '0.9': 1.0}
- `fast_token_importance_cap512`: overall=0.00 (0/21) by depth={'0.1': 0.0, '0.5': 0.0, '0.9': 0.0}
- `foveated_fused_dense`: overall=0.86 (18/21) by depth={'0.1': 0.5714285714285714, '0.5': 1.0, '0.9': 1.0}
- `foveated_int8_dense`: overall=0.90 (19/21) by depth={'0.1': 0.7142857142857143, '0.5': 1.0, '0.9': 1.0}

Sample failed trials (all cases in JSON):

- `full_cache` depth=0.1 trial=0 code=4-8-2-9 generated=' access code for Vault 7 is 123456789'
- `full_cache` depth=0.1 trial=2 code=2-6-9-4 generated=' access code for Vault 7 is 123456789'
- `full_cache` depth=0.1 trial=4 code=5-9-1-6 generated=' access code for Vault 7 is 123456789'
- `full_cache` depth=0.1 trial=5 code=3-4-7-2 generated=' access code for Vault 7 is 123456789'
- `stream_quant_full` depth=0.1 trial=0 code=4-8-2-9 generated=' access code for Vault 7 is 123456789'
- `stream_quant_full` depth=0.1 trial=5 code=3-4-7-2 generated=' access code for Vault 7 is 123456789'
- `fast_token_importance_cap512` depth=0.1 trial=0 code=4-8-2-9 generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'
- `fast_token_importance_cap512` depth=0.1 trial=1 code=7-1-5-3 generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'
- `fast_token_importance_cap512` depth=0.1 trial=2 code=2-6-9-4 generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'
- `fast_token_importance_cap512` depth=0.1 trial=3 code=8-3-0-7 generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'
- `fast_token_importance_cap512` depth=0.1 trial=4 code=5-9-1-6 generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'
- `fast_token_importance_cap512` depth=0.1 trial=5 code=3-4-7-2 generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'
- `fast_token_importance_cap512` depth=0.1 trial=6 code=9-2-6-8 generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'
- `fast_token_importance_cap512` depth=0.5 trial=7 code=1-7-4-0 generated='AccessAccessAccessAccessAccessAccessAccessAccessAccessAccessAccessAccessAccessAccessAccessAccessAccessAccess'
- `fast_token_importance_cap512` depth=0.5 trial=8 code=6-0-3-5 generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'
- `fast_token_importance_cap512` depth=0.5 trial=9 code=2-8-5-1 generated='ory of the Universe, 1999.\n\nThe theory of the universe'
- `fast_token_importance_cap512` depth=0.5 trial=10 code=7-4-9-6 generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'
- `fast_token_importance_cap512` depth=0.5 trial=11 code=0-5-2-8 generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'
- `fast_token_importance_cap512` depth=0.5 trial=12 code=4-1-8-3 generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'
- `fast_token_importance_cap512` depth=0.5 trial=13 code=8-6-0-2 generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'
- `fast_token_importance_cap512` depth=0.9 trial=14 code=3-9-5-7 generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'
- `fast_token_importance_cap512` depth=0.9 trial=15 code=1-3-6-9 generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'
- `fast_token_importance_cap512` depth=0.9 trial=16 code=6-8-1-4 generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'
- `fast_token_importance_cap512` depth=0.9 trial=17 code=9-7-2-0 generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'
- `fast_token_importance_cap512` depth=0.9 trial=18 code=5-2-4-8 generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'
- `fast_token_importance_cap512` depth=0.9 trial=19 code=0-6-9-3 generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'
- `fast_token_importance_cap512` depth=0.9 trial=20 code=4-5-0-7 generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'
- `foveated_fused_dense` depth=0.1 trial=0 code=4-8-2-9 generated=' access code for Vault 7 is 123456789'
- `foveated_fused_dense` depth=0.1 trial=2 code=2-6-9-4 generated=' access code for Vault 7 is 123456789'
- `foveated_fused_dense` depth=0.1 trial=5 code=3-4-7-2 generated=' access code for Vault 7 is 123456789'

## Compatibility notes

- On transformers 5.10.4, LlamaModel does not propagate output_attentions under sdpa; this harness loads the model with attn_implementation='eager' and registers transient forward hooks on self_attn that feed cache.note_attention real post-softmax probabilities for attention_based / token_importance / fast_importance policies. (Only when install_cache_attention is active do foveated policies run with return_weights=False.)UniqKacheLayer.__init__ calls super().__init__() which executes self.keys = None; this harness uses _SafeUniqKacheLayer / _SafeUniqKacheHFCache subclasses that skip that setter (and src/uniqkache/models/hf_backend.py also ignores None assignments in the keys/values setters and supports cache-owned attention via install_cache_attention when a cache exposes attention()).
- RealHFModel uses attn_implementation='eager' and transient forward hooks to feed cache.note_attention immediately after each layer's cache update, so attention-based policies receive real probabilities without holding all 30 layers' attention tensors at once.
- Every forward defers cache enforcement so HF's causal mask size matches the exact key count appended during that pass; this avoids a mask/KV mismatch when evict_block > 0.
- Prefill is chunked to keep 2K-4K contexts within 4 GB VRAM; all arms use the same chunk size and the same pretrained model instance.
- FoveatedKVCache is available and included in this run.

Full provenance and raw samples: `C:\Users\shaik\UniqKache\experiments\results\real_model_definitive_batch1.json` (elapsed 275.6s).
