# Real-model KV-cache benchmark (quick)

**Model:** `HuggingFaceTB/SmolLM2-135M-Instruct` (fp16, 134,515,008 params, revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`) · **GPU:** NVIDIA GeForce RTX 3050 Laptop GPU · **Corpus:** Salesforce/wikitext/wikitext-2-raw-v1/test · **Seed:** 0

**Objective:** quality-constrained performance on a pretrained LM: perplexity <= full_cache * 1.01, minimise median TPOT and live payload bytes · **Quality gates:** PPL <= 24.8469 x 1.01 = 25.0953 AND needle accuracy >= 0.95

**Workload:** latency ctx=2048 tok, decode=16 tok, 9 interleaved reps; PPL 1024 tok (chunk=32); needle ctx=3072 tok at depths [0.1, 0.5, 0.9], 20 independent trials/depth (60/arm); capacity=256, sinks=4, evict_block=16.

| Arm | Backend | Policy | Cap | Median TPOT (ms) | CV | Speedup vs full | Live payload (B) | Payload cut | PPL | ΔPPL | Needle acc | PPL gate | Needle gate | Full gate |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| full_cache | reference | full_cache | — | 45.91 | 0.062 | 1.00x | 380,436,480 | 0.0% | 24.8469 | +0.00% | 0.75 | PASS | FAIL | FAIL |
| stream_quant_full | stream_quant | full_cache | — | 66.13 | 0.004 | 0.69x | 212,060,160 | 44.3% | 24.8393 | -0.03% | 0.78 | PASS | FAIL | FAIL |
| fast_token_importance_cap512 | fast | token_importance | 512 | 52.13 | 0.054 | 0.88x | 94,371,840 | 75.2% | 28.1157 | +13.16% | 0.00 | FAIL | FAIL | FAIL |
| foveated_fused_dense | foveated | full_cache | — | 46.71 | 0.064 | 0.98x | 380,436,480 | 0.0% | 24.8492 | +0.01% | 0.75 | PASS | FAIL | FAIL |
| foveated_int8_dense | foveated | full_cache | — | 51.98 | 0.052 | 0.88x | 212,060,160 | 44.3% | 24.8476 | +0.00% | 0.78 | PASS | FAIL | FAIL |

## Prefill and end-to-end latency

| Arm | Prefill median (ms) | Prefill speedup | TPOT median (ms) | TPOT speedup | Total median (ms) | Total speedup | Total CV |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| full_cache | 1579.32 | 1.00x | 45.91 | 1.00x | 2316.19 | 1.00x | 0.021 |
| stream_quant_full | 1743.43 | 0.91x | 66.13 | 0.69x | 2803.99 | 0.83x | 0.004 |
| fast_token_importance_cap512 | 1469.32 | 1.07x | 52.13 | 0.88x | 2336.32 | 0.99x | 0.022 |
| foveated_fused_dense | 994.73 | 1.59x | 46.71 | 0.98x | 1740.93 | 1.33x | 0.033 |
| foveated_int8_dense | 1001.28 | 1.58x | 51.98 | 0.88x | 1830.60 | 1.27x | 0.023 |

## Quality-constrained frontier (PPL <= 25.0953 AND needle >= 0.95)

- No arm passed both gates.

## Raw interleaved TPOT samples (ms)

- `full_cache`: [50.02, 45.71, 52.13, 43.6, 42.83, 48.1, 44.15, 46.57, 45.91]
- `stream_quant_full`: [66.26, 66.13, 66.05, 66.4, 66.47, 66.91, 66.04, 66.06, 66.12]
- `fast_token_importance_cap512`: [59.36, 51.85, 51.61, 58.15, 51.03, 51.41, 53.03, 52.13, 55.01]
- `foveated_fused_dense`: [55.46, 48.1, 45.16, 44.69, 45.62, 48.78, 46.71, 46.24, 47.67]
- `foveated_int8_dense`: [54.73, 54.18, 50.34, 51.37, 50.52, 52.21, 50.75, 51.98, 59.33]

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

Full provenance and raw samples: `C:\Users\shaik\UniqKache\experiments\results\real_model_definitive.json` (elapsed 714.5s).
