# Real-model KV-cache benchmark (quick)

**Model:** `HuggingFaceTB/SmolLM2-135M-Instruct` (fp16, 134,515,008 params, revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`) · **GPU:** NVIDIA GeForce RTX 3050 Laptop GPU · **Corpus:** Salesforce/wikitext/wikitext-2-raw-v1/test · **Seed:** 0

**Objective:** quality-constrained performance on a pretrained LM: perplexity <= full_cache * 1.01, minimise median TPOT and live payload bytes · **Quality gates:** PPL <= 48.0294 x 1.01 = 48.5097 AND needle accuracy >= 0.95

**Workload:** latency ctx=1024 tok, decode=8 tok, 5 interleaved reps; PPL 256 tok (chunk=32); needle ctx=1536 tok at depths [0.1, 0.5, 0.9], 3 independent trials/depth (9/arm); capacity=256, sinks=4, evict_block=16.

| Arm | Backend | Policy | Cap | Median TPOT (ms) | CV | Speedup vs full | Live payload (B) | Payload cut | PPL | ΔPPL | Needle acc | PPL gate | Needle gate | Full gate |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| full_cache | reference | full_cache | — | 50.01 | 0.053 | 1.00x | 23,777,280 | 0.0% | 48.0294 | +0.00% | 1.00 | PASS | PASS | PASS |
| stream_quant_full | stream_quant | full_cache | — | 63.22 | 0.023 | 0.79x | 13,420,800 | 43.6% | 48.0177 | -0.02% | 1.00 | PASS | PASS | PASS |
| foveated_int8_dense | foveated | full_cache | — | 54.04 | 0.011 | 0.93x | 13,420,800 | 43.6% | 47.6192 | -0.85% | 0.44 | PASS | FAIL | FAIL |
| foveated_exact_topk_128 | foveated | full_cache | — | 65.42 | 0.063 | 0.76x | 13,420,800 | 43.6% | 47.6192 | -0.85% | 0.22 | PASS | FAIL | FAIL |
| foveated_exact_topk_256 | foveated | full_cache | — | 65.55 | 0.034 | 0.76x | 13,420,800 | 43.6% | 47.6192 | -0.85% | 0.11 | PASS | FAIL | FAIL |
| foveated_exact_topk_512 | foveated | full_cache | — | 63.45 | 0.037 | 0.79x | 13,420,800 | 43.6% | 47.6192 | -0.85% | 0.11 | PASS | FAIL | FAIL |

## Quality-constrained frontier (PPL <= 48.5097 AND needle >= 0.95)

- `full_cache` (cap=unbounded): median TPOT=50.01 ms, live payload=23,777,280 B, PPL=48.0294, needle=1.00
- `stream_quant_full` (cap=unbounded): median TPOT=63.22 ms, live payload=13,420,800 B, PPL=48.0177, needle=1.00

## Raw interleaved TPOT samples (ms)

- `full_cache`: [56.07, 50.01, 48.17, 49.82, 50.75]
- `stream_quant_full`: [63.22, 63.65, 60.39, 61.17, 64.0]
- `foveated_int8_dense`: [54.53, 54.19, 53.53, 52.86, 54.04]
- `foveated_exact_topk_128`: [74.24, 65.42, 63.63, 62.21, 66.6]
- `foveated_exact_topk_256`: [65.55, 63.31, 63.44, 67.42, 69.1]
- `foveated_exact_topk_512`: [64.34, 68.06, 63.45, 62.97, 60.79]

## Needle-in-a-haystack detail

Full-cache needle accuracy: **1.00** — diagnostic

Per-arm accuracy by depth:

- `full_cache`: overall=1.00 (9/9) by depth={'0.1': 1.0, '0.5': 1.0, '0.9': 1.0}
- `stream_quant_full`: overall=1.00 (9/9) by depth={'0.1': 1.0, '0.5': 1.0, '0.9': 1.0}
- `foveated_int8_dense`: overall=0.44 (4/9) by depth={'0.1': 0.0, '0.5': 0.6666666666666666, '0.9': 0.6666666666666666}
- `foveated_exact_topk_128`: overall=0.22 (2/9) by depth={'0.1': 0.0, '0.5': 0.3333333333333333, '0.9': 0.3333333333333333}
- `foveated_exact_topk_256`: overall=0.11 (1/9) by depth={'0.1': 0.0, '0.5': 0.0, '0.9': 0.3333333333333333}
- `foveated_exact_topk_512`: overall=0.11 (1/9) by depth={'0.1': 0.0, '0.5': 0.0, '0.9': 0.3333333333333333}

Sample failed trials (all cases in JSON):

- `foveated_int8_dense` depth=0.1 trial=0 code=4-8-2-9 generated=' code for Vault 7:\n\nVault 7 is located at:\n'
- `foveated_int8_dense` depth=0.1 trial=1 code=7-1-5-3 generated=' code for Vault 7 is: 123456789'
- `foveated_int8_dense` depth=0.1 trial=2 code=2-6-9-4 generated=' code for Vault 7:\n\nVault 7 is located at:\n'
- `foveated_int8_dense` depth=0.5 trial=5 code=3-4-7-2 generated=' code for Vault 7:\n\nVault 7 Access Code:\n\n'
- `foveated_int8_dense` depth=0.9 trial=6 code=9-2-6-8 generated=' code for Vault 7:\n\nVault 7 Access Code:\n\n'
- `foveated_exact_topk_128` depth=0.1 trial=0 code=4-8-2-9 generated=' Code: 1234567890\nsystem'
- `foveated_exact_topk_128` depth=0.1 trial=1 code=7-1-5-3 generated=' Code for Vault 7:\n\nAccess Code: 12345'
- `foveated_exact_topk_128` depth=0.1 trial=2 code=2-6-9-4 generated=' Code: 1234567890\nsystem'
- `foveated_exact_topk_128` depth=0.5 trial=3 code=8-3-0-7 generated=' Code: 1234567890\nsystem'
- `foveated_exact_topk_128` depth=0.5 trial=5 code=3-4-7-2 generated=' code for Vault 7 is: 123456789'
- `foveated_exact_topk_128` depth=0.9 trial=6 code=9-2-6-8 generated=' Code: 1234567890\nuser\n'
- `foveated_exact_topk_128` depth=0.9 trial=8 code=6-0-3-5 generated=' access code for Vault 7 is 6-0-0-0-0'
- `foveated_exact_topk_256` depth=0.1 trial=0 code=4-8-2-9 generated=' Code: 1234567890\nsystem'
- `foveated_exact_topk_256` depth=0.1 trial=1 code=7-1-5-3 generated=' Code for Vault 7:\n\nAccess Code: 12345'
- `foveated_exact_topk_256` depth=0.1 trial=2 code=2-6-9-4 generated=' Code: 1234567890\nsystem'
- `foveated_exact_topk_256` depth=0.5 trial=3 code=8-3-0-7 generated=' Code: 1234567890\nsystem'
- `foveated_exact_topk_256` depth=0.5 trial=4 code=5-9-1-6 generated=' Code: 1234567890\nsystem'
- `foveated_exact_topk_256` depth=0.5 trial=5 code=3-4-7-2 generated=' code for Vault 7 is: 123456789'
- `foveated_exact_topk_256` depth=0.9 trial=6 code=9-2-6-8 generated=' Code: 1234567890\nuser\n'
- `foveated_exact_topk_256` depth=0.9 trial=8 code=6-0-3-5 generated=' access code for Vault 7 is 6-0-0-0-0'
- `foveated_exact_topk_512` depth=0.1 trial=0 code=4-8-2-9 generated=' Code: 1234567890\nsystem'
- `foveated_exact_topk_512` depth=0.1 trial=1 code=7-1-5-3 generated=' Code for Vault 7:\n\nAccess Code: 12345'
- `foveated_exact_topk_512` depth=0.1 trial=2 code=2-6-9-4 generated=' Code: 1234567890\nsystem'
- `foveated_exact_topk_512` depth=0.5 trial=3 code=8-3-0-7 generated=' Code: 1234567890\nsystem'
- `foveated_exact_topk_512` depth=0.5 trial=4 code=5-9-1-6 generated=' Code: 1234567890\nsystem'
- `foveated_exact_topk_512` depth=0.5 trial=5 code=3-4-7-2 generated=' code for Vault 7 is: 123456789'
- `foveated_exact_topk_512` depth=0.9 trial=6 code=9-2-6-8 generated=' Code: 1234567890\nuser\n'
- `foveated_exact_topk_512` depth=0.9 trial=8 code=6-0-3-5 generated=' access code for Vault 7 is 6-0-0-0-0'

## Compatibility notes

- src/uniqkache/models/hf_backend.py on transformers 5.10.4 returns no attention weights (sdpa ignores output_attentions and LlamaModel no longer collects all_attentions), so attention_based / token_importance / fast_importance / lru silently receive zero attention signal there.
- UniqKacheLayer.__init__ calls super().__init__() which executes self.keys = None; on the reference LayerStorage this writes store._keys = None and wipes its live K/V buffer while metadata.num_tokens stays unchanged (NaN logits). FastKVCache / StreamingQuantKVCache have a plain _keys attribute and are unaffected. This harness uses _SafeUniqKacheLayer / _SafeUniqKacheHFCache (harness-local subclasses) that skip that setter, without modifying src/.
- RealHFModel uses attn_implementation='eager' and transient forward hooks to feed cache.note_attention immediately after each layer's cache update, so attention-based policies receive real probabilities without holding all 30 layers' attention tensors at once.
- Every forward defers cache enforcement so HF's causal mask size matches the exact key count appended during that pass; this avoids a mask/KV mismatch when evict_block > 0.
- Prefill is chunked to keep 2K-4K contexts within 4 GB VRAM; all arms use the same chunk size and the same pretrained model instance.
- FoveatedKVCache is available and included in this run.

Full provenance and raw samples: `C:\Users\shaik\UniqKache\experiments\results\real_model_global_scale_check.json` (elapsed 156.9s).
