# Real-model KV-cache benchmark (quick)

**Model:** `HuggingFaceTB/SmolLM2-135M-Instruct` (fp16, 134,515,008 params, revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`) · **GPU:** NVIDIA GeForce RTX 3050 Laptop GPU · **Corpus:** Salesforce/wikitext/wikitext-2-raw-v1/test · **Seed:** 0

**Objective:** quality-constrained performance on a pretrained LM: perplexity <= full_cache * 1.01, minimise median TPOT and live payload bytes · **Quality gates:** PPL <= 24.8469 x 1.01 = 25.0953 AND needle accuracy >= 0.95

**Workload:** latency ctx=4096 tok, decode=16 tok, 7 interleaved reps; PPL 1024 tok (chunk=32); needle ctx=3072 tok at depths [0.1, 0.5, 0.9], 10 independent trials/depth (30/arm); capacity=256, sinks=4, evict_block=16.

| Arm | Backend | Policy | Cap | Median TPOT (ms) | CV | Speedup vs full | Live payload (B) | Payload cut | PPL | ΔPPL | Needle acc | PPL gate | Needle gate | Full gate |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| full_cache | reference | full_cache | — | 55.44 | 0.020 | 1.00x | 757,923,840 | 0.0% | 24.8469 | +0.00% | 0.77 | PASS | PASS | PASS |
| stream_quant_full | stream_quant | full_cache | — | 116.84 | 0.001 | 0.47x | 418,498,560 | 44.8% | 24.8393 | -0.03% | 0.83 | PASS | PASS | PASS |
| fast_token_importance_cap512 | fast | token_importance | 512 | 49.04 | 0.052 | 1.13x | 94,371,840 | 87.5% | 28.1157 | +13.16% | 0.00 | FAIL | FAIL | FAIL |
| foveated_fused_dense | foveated | full_cache | — | 41.58 | 0.030 | 1.33x | 757,923,840 | 0.0% | 24.8492 | +0.01% | 0.80 | PASS | PASS | PASS |
| foveated_int8_dense | foveated | full_cache | — | 63.49 | 0.011 | 0.87x | 418,498,560 | 44.8% | 24.8476 | +0.00% | 0.83 | PASS | PASS | PASS |

## Prefill and end-to-end latency

| Arm | Prefill median (ms) | Prefill speedup | TPOT median (ms) | TPOT speedup | Total median (ms) | Total speedup | Total CV |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| full_cache | 5064.39 | 1.00x | 55.44 | 1.00x | 5956.39 | 1.00x | 0.004 |
| stream_quant_full | 5638.76 | 0.90x | 116.84 | 0.47x | 7508.13 | 0.79x | 0.001 |
| fast_token_importance_cap512 | 3058.38 | 1.66x | 49.04 | 1.13x | 3842.91 | 1.55x | 0.019 |
| foveated_fused_dense | 2294.96 | 2.21x | 41.58 | 1.33x | 2969.31 | 2.01x | 0.009 |
| foveated_int8_dense | 2397.67 | 2.11x | 63.49 | 0.87x | 3418.46 | 1.74x | 0.005 |

## Quality-constrained frontier (PPL <= 25.0953 AND needle >= 0.95)

- `full_cache` (cap=unbounded): median TPOT=55.44 ms, live payload=757,923,840 B, PPL=24.8469, needle=0.77
- `stream_quant_full` (cap=unbounded): median TPOT=116.84 ms, live payload=418,498,560 B, PPL=24.8393, needle=0.83
- `foveated_fused_dense` (cap=unbounded): median TPOT=41.58 ms, live payload=757,923,840 B, PPL=24.8492, needle=0.80
- `foveated_int8_dense` (cap=unbounded): median TPOT=63.49 ms, live payload=418,498,560 B, PPL=24.8476, needle=0.83

## Raw interleaved TPOT samples (ms)

- `full_cache`: [55.44, 53.79, 55.84, 54.9, 55.91, 55.23, 57.71]
- `stream_quant_full`: [116.97, 116.89, 116.9, 116.78, 116.84, 116.72, 116.66]
- `fast_token_importance_cap512`: [51.69, 50.11, 48.55, 49.04, 56.23, 48.71, 48.55]
- `foveated_fused_dense`: [42.77, 44.51, 41.99, 40.93, 41.13, 40.59, 41.58]
- `foveated_int8_dense`: [63.31, 63.49, 63.73, 63.98, 65.42, 63.39, 63.46]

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

Full provenance and raw samples: `C:\Users\shaik\UniqKache\experiments\results\real_model_definitive_ctx4096.json` (elapsed 478.3s).
