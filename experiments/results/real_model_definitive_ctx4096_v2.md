# Real-model KV-cache benchmark (quick)

**Model:** `HuggingFaceTB/SmolLM2-135M-Instruct` (fp16, 134,515,008 params, revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`) · **GPU:** NVIDIA GeForce RTX 3050 Laptop GPU · **Corpus:** Salesforce/wikitext/wikitext-2-raw-v1/test · **Seed:** 0

**Objective:** quality-constrained performance on a pretrained LM: perplexity <= full_cache * 1.01, minimise median TPOT and live payload bytes · **Quality gates:** PPL <= 24.8469 x 1.01 = 25.0953 AND needle accuracy >= 0.95

**Workload:** latency ctx=4096 tok, decode=16 tok, 7 interleaved reps; PPL 1024 tok (chunk=32); needle ctx=3072 tok at depths [0.1, 0.5, 0.9], 10 independent trials/depth (30/arm); capacity=256, sinks=4, evict_block=16.

| Arm | Backend | Policy | Cap | Median TPOT (ms) | CV | Speedup vs full | Live payload (B) | Payload cut | PPL | ΔPPL | Needle acc | PPL gate | Needle gate | Full gate |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| full_cache | reference | full_cache | — | 75.84 | 0.350 | 1.00x | 757,923,840 | 0.0% | 24.8469 | +0.00% | 0.77 | PASS | PASS | PASS |
| stream_quant_full | stream_quant | full_cache | — | 118.57 | 0.025 | 0.64x | 418,498,560 | 44.8% | 24.8393 | -0.03% | 0.83 | PASS | PASS | PASS |
| fast_token_importance_cap512 | fast | token_importance | 512 | 93.23 | 0.241 | 0.81x | 94,371,840 | 87.5% | 28.1157 | +13.16% | 0.00 | FAIL | FAIL | FAIL |
| foveated_fused_dense | foveated | full_cache | — | 68.18 | 0.285 | 1.11x | 757,923,840 | 0.0% | 24.8492 | +0.01% | 0.80 | PASS | PASS | PASS |
| foveated_int8_dense | foveated | full_cache | — | 82.80 | 0.150 | 0.92x | 418,498,560 | 44.8% | 24.8476 | +0.00% | 0.83 | PASS | PASS | PASS |

## Prefill and end-to-end latency

| Arm | Prefill median (ms) | Prefill speedup | TPOT median (ms) | TPOT speedup | Total median (ms) | Total speedup | Total CV |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| full_cache | 5090.42 | 1.00x | 75.84 | 1.00x | 6347.49 | 1.00x | 0.098 |
| stream_quant_full | 5682.31 | 0.90x | 118.57 | 0.64x | 7673.15 | 0.83x | 0.010 |
| fast_token_importance_cap512 | 3517.07 | 1.45x | 93.23 | 0.81x | 4892.19 | 1.30x | 0.112 |
| foveated_fused_dense | 1963.44 | 2.59x | 68.18 | 1.11x | 3048.56 | 2.08x | 0.107 |
| foveated_int8_dense | 2565.30 | 1.98x | 82.80 | 0.92x | 3834.07 | 1.66x | 0.068 |

## Quality-constrained frontier (PPL <= 25.0953 AND needle >= 0.95)

- `full_cache` (cap=unbounded): median TPOT=75.84 ms, live payload=757,923,840 B, PPL=24.8469, needle=0.77
- `stream_quant_full` (cap=unbounded): median TPOT=118.57 ms, live payload=418,498,560 B, PPL=24.8393, needle=0.83
- `foveated_fused_dense` (cap=unbounded): median TPOT=68.18 ms, live payload=757,923,840 B, PPL=24.8492, needle=0.80
- `foveated_int8_dense` (cap=unbounded): median TPOT=82.80 ms, live payload=418,498,560 B, PPL=24.8476, needle=0.83

## Raw interleaved TPOT samples (ms)

- `full_cache`: [73.85, 75.84, 86.0, 132.75, 140.34, 55.12, 61.78]
- `stream_quant_full`: [121.02, 120.07, 117.08, 126.71, 118.54, 118.57, 117.48]
- `fast_token_importance_cap512`: [113.04, 95.34, 93.23, 84.54, 97.73, 58.04, 52.08]
- `foveated_fused_dense`: [94.83, 60.87, 69.47, 86.9, 68.18, 44.41, 39.2]
- `foveated_int8_dense`: [82.95, 102.66, 79.3, 82.8, 66.02, 86.39, 63.98]

## Needle-in-a-haystack detail

Full-cache needle accuracy: **0.77** — diagnostic

Per-arm accuracy by depth:

- `full_cache`: overall=0.77 (23/30) by depth={'0.1': 0.4, '0.5': 1.0, '0.9': 0.9}
- `stream_quant_full`: overall=0.83 (25/30) by depth={'0.1': 0.6, '0.5': 1.0, '0.9': 0.9}
- `fast_token_importance_cap512`: overall=0.00 (0/30) by depth={'0.1': 0.0, '0.5': 0.0, '0.9': 0.0}
- `foveated_fused_dense`: overall=0.80 (24/30) by depth={'0.1': 0.5, '0.5': 1.0, '0.9': 0.9}
- `foveated_int8_dense`: overall=0.83 (25/30) by depth={'0.1': 0.6, '0.5': 1.0, '0.9': 0.9}

Sample failed trials (all cases in JSON):

- `full_cache` depth=0.1 trial=0 code=4-8-2-9 generated=' access code for Vault 7 is 123456789'
- `full_cache` depth=0.1 trial=2 code=2-6-9-4 generated=' access code for Vault 7 is 123456789'
- `full_cache` depth=0.1 trial=4 code=5-9-1-6 generated=' access code for Vault 7 is 123456789'
- `full_cache` depth=0.1 trial=5 code=3-4-7-2 generated=' access code for Vault 7 is 123456789'
- `full_cache` depth=0.1 trial=7 code=1-7-4-0 generated=' access code for Vault 7 is 123456789'
- `full_cache` depth=0.1 trial=8 code=6-0-3-5 generated=' access code for Vault 7 is 123456789'
- `full_cache` depth=0.9 trial=29 code=0-1-7-4 generated=' access code for Vault 7 is: 00000000'
- `stream_quant_full` depth=0.1 trial=0 code=4-8-2-9 generated=' access code for Vault 7 is 123456789'
- `stream_quant_full` depth=0.1 trial=5 code=3-4-7-2 generated=' access code for Vault 7 is 123456789'
- `stream_quant_full` depth=0.1 trial=7 code=1-7-4-0 generated=' access code for Vault 7 is 123456789'
- `stream_quant_full` depth=0.1 trial=8 code=6-0-3-5 generated=' access code for Vault 7 is 123456789'
- `stream_quant_full` depth=0.9 trial=29 code=0-1-7-4 generated=' access code for Vault 7 is: 00000000'
- `fast_token_importance_cap512` depth=0.1 trial=0 code=4-8-2-9 generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'
- `fast_token_importance_cap512` depth=0.1 trial=1 code=7-1-5-3 generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'
- `fast_token_importance_cap512` depth=0.1 trial=2 code=2-6-9-4 generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'
- `fast_token_importance_cap512` depth=0.1 trial=3 code=8-3-0-7 generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'
- `fast_token_importance_cap512` depth=0.1 trial=4 code=5-9-1-6 generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'
- `fast_token_importance_cap512` depth=0.1 trial=5 code=3-4-7-2 generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'
- `fast_token_importance_cap512` depth=0.1 trial=6 code=9-2-6-8 generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'
- `fast_token_importance_cap512` depth=0.1 trial=7 code=1-7-4-0 generated='AccessAccessAccessAccessAccessAccessAccessAccessAccessAccessAccessAccessAccessAccessAccessAccessAccessAccess'
- `fast_token_importance_cap512` depth=0.1 trial=8 code=6-0-3-5 generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'
- `fast_token_importance_cap512` depth=0.1 trial=9 code=2-8-5-1 generated='ory of the Universe, I have been studying the theory of relativity for many years now.'
- `fast_token_importance_cap512` depth=0.5 trial=10 code=7-4-9-6 generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'
- `fast_token_importance_cap512` depth=0.5 trial=11 code=0-5-2-8 generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'
- `fast_token_importance_cap512` depth=0.5 trial=12 code=4-1-8-3 generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'
- `fast_token_importance_cap512` depth=0.5 trial=13 code=8-6-0-2 generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'
- `fast_token_importance_cap512` depth=0.5 trial=14 code=3-9-5-7 generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'
- `fast_token_importance_cap512` depth=0.5 trial=15 code=1-3-6-9 generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'
- `fast_token_importance_cap512` depth=0.5 trial=16 code=6-8-1-4 generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'
- `fast_token_importance_cap512` depth=0.5 trial=17 code=9-7-2-0 generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'

## Compatibility notes

- On transformers 5.10.4, LlamaModel does not propagate output_attentions under sdpa; this harness loads the model with attn_implementation='eager' and registers transient forward hooks on self_attn that feed cache.note_attention real post-softmax probabilities for attention_based / token_importance / fast_importance policies. (Only when install_cache_attention is active do foveated policies run with return_weights=False.)UniqKacheLayer.__init__ calls super().__init__() which executes self.keys = None; this harness uses _SafeUniqKacheLayer / _SafeUniqKacheHFCache subclasses that skip that setter (and src/uniqkache/models/hf_backend.py also ignores None assignments in the keys/values setters and supports cache-owned attention via install_cache_attention when a cache exposes attention()).
- RealHFModel uses attn_implementation='eager' and transient forward hooks to feed cache.note_attention immediately after each layer's cache update, so attention-based policies receive real probabilities without holding all 30 layers' attention tensors at once.
- Every forward defers cache enforcement so HF's causal mask size matches the exact key count appended during that pass; this avoids a mask/KV mismatch when evict_block > 0.
- Prefill is chunked to keep 2K-4K contexts within 4 GB VRAM; all arms use the same chunk size and the same pretrained model instance.
- FoveatedKVCache is available and included in this run.

Full provenance and raw samples: `C:\Users\shaik\UniqKache\experiments\results\real_model_definitive_ctx4096_v2.json` (elapsed 561.5s).
