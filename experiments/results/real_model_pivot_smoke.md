# Real-model KV-cache benchmark (quick)

**Model:** `HuggingFaceTB/SmolLM2-135M-Instruct` (fp16, 134,515,008 params, revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`) · **GPU:** NVIDIA GeForce RTX 3050 Laptop GPU · **Corpus:** Salesforce/wikitext/wikitext-2-raw-v1/test · **Seed:** 0

**Objective:** quality-constrained performance on a pretrained LM: perplexity <= full_cache * 1.01, minimise median TPOT and live payload bytes · **Quality gates:** PPL <= 56.5396 x 1.01 = 57.1050 AND needle accuracy >= 0.95

**Workload:** latency ctx=256 tok, decode=3 tok, 5 interleaved reps; PPL 128 tok (chunk=32); needle ctx=640 tok at depths [0.1, 0.5, 0.9], 1 independent trials/depth (3/arm); capacity=256, sinks=4, evict_block=16.

| Arm | Backend | Policy | Cap | Median TPOT (ms) | CV | Speedup vs full | Live payload (B) | Payload cut | PPL | ΔPPL | Needle acc | PPL gate | Needle gate | Full gate |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| full_cache | reference | full_cache | — | 48.92 | 0.057 | 1.00x | 5,967,360 | 0.0% | 56.5396 | +0.00% | 1.00 | PASS | PASS | PASS |
| stream_quant_full | stream_quant | full_cache | — | 66.67 | 0.023 | 0.73x | 3,628,800 | 39.2% | 56.5396 | +0.00% | 1.00 | PASS | PASS | PASS |
| foveated_sparse_int8 | foveated | full_cache | — | 70.95 | 0.138 | 0.69x | 3,628,800 | 39.2% | 56.5674 | +0.05% | 0.33 | PASS | FAIL | FAIL |
| foveated_sparse_int8_dense | foveated | full_cache | — | 61.78 | 0.067 | 0.79x | 3,628,800 | 39.2% | 56.5674 | +0.05% | 1.00 | PASS | PASS | PASS |
| foveated_sparse_int8_k2 | foveated | full_cache | — | 72.49 | 0.057 | 0.67x | 3,628,800 | 39.2% | 56.5674 | +0.05% | 0.00 | PASS | FAIL | FAIL |
| foveated_sparse_int8_k8 | foveated | full_cache | — | 74.95 | 0.058 | 0.65x | 3,628,800 | 39.2% | 56.5674 | +0.05% | 0.33 | PASS | FAIL | FAIL |

## Quality-constrained frontier (PPL <= 57.1050 AND needle >= 0.95)

- `full_cache` (cap=unbounded): median TPOT=48.92 ms, live payload=5,967,360 B, PPL=56.5396, needle=1.00
- `stream_quant_full` (cap=unbounded): median TPOT=66.67 ms, live payload=3,628,800 B, PPL=56.5396, needle=1.00
- `foveated_sparse_int8_dense` (cap=unbounded): median TPOT=61.78 ms, live payload=3,628,800 B, PPL=56.5674, needle=1.00

## Raw interleaved TPOT samples (ms)

- `full_cache`: [54.18, 48.9, 45.58, 48.92, 51.05]
- `stream_quant_full`: [69.58, 66.67, 66.47, 64.89, 66.71]
- `foveated_sparse_int8`: [95.78, 68.14, 68.3, 70.95, 80.79]
- `foveated_sparse_int8_dense`: [61.7, 61.83, 52.53, 61.78, 64.35]
- `foveated_sparse_int8_k2`: [69.86, 69.19, 72.49, 77.71, 79.72]
- `foveated_sparse_int8_k8`: [76.31, 69.24, 72.46, 74.95, 82.26]

## Needle-in-a-haystack detail

Full-cache needle accuracy: **1.00** — diagnostic

Per-arm accuracy by depth:

- `full_cache`: overall=1.00 (3/3) by depth={'0.1': 1.0, '0.5': 1.0, '0.9': 1.0}
- `stream_quant_full`: overall=1.00 (3/3) by depth={'0.1': 1.0, '0.5': 1.0, '0.9': 1.0}
- `foveated_sparse_int8`: overall=0.33 (1/3) by depth={'0.1': 0.0, '0.5': 0.0, '0.9': 1.0}
- `foveated_sparse_int8_dense`: overall=1.00 (3/3) by depth={'0.1': 1.0, '0.5': 1.0, '0.9': 1.0}
- `foveated_sparse_int8_k2`: overall=0.00 (0/3) by depth={'0.1': 0.0, '0.5': 0.0, '0.9': 0.0}
- `foveated_sparse_int8_k8`: overall=0.33 (1/3) by depth={'0.1': 0.0, '0.5': 0.0, '0.9': 1.0}

Sample failed trials (all cases in JSON):

- `foveated_sparse_int8` depth=0.1 trial=0 code=4-8-2-9 generated=' access code for Vault 7 is: 12345678'
- `foveated_sparse_int8` depth=0.5 trial=1 code=7-1-5-3 generated=' access code for Vault 7 is 7-1-2-3-4'
- `foveated_sparse_int8_k2` depth=0.1 trial=0 code=4-8-2-9 generated=' access code for Vault 7 is: 12345678'
- `foveated_sparse_int8_k2` depth=0.5 trial=1 code=7-1-5-3 generated=' access code for Vault 7 is: 7-12-13-'
- `foveated_sparse_int8_k2` depth=0.9 trial=2 code=2-6-9-4 generated=' access code for Vault 7 is 1-2-3-4-5'
- `foveated_sparse_int8_k8` depth=0.1 trial=0 code=4-8-2-9 generated=' access code for Vault 7 is 123456789'
- `foveated_sparse_int8_k8` depth=0.5 trial=1 code=7-1-5-3 generated=' access code for Vault 7 is 7-1-1-2-3'

## Compatibility notes

- src/uniqkache/models/hf_backend.py on transformers 5.10.4 returns no attention weights (sdpa ignores output_attentions and LlamaModel no longer collects all_attentions), so attention_based / token_importance / fast_importance / lru silently receive zero attention signal there.
- UniqKacheLayer.__init__ calls super().__init__() which executes self.keys = None; on the reference LayerStorage this writes store._keys = None and wipes its live K/V buffer while metadata.num_tokens stays unchanged (NaN logits). FastKVCache / StreamingQuantKVCache have a plain _keys attribute and are unaffected. This harness uses _SafeUniqKacheLayer / _SafeUniqKacheHFCache (harness-local subclasses) that skip that setter, without modifying src/.
- RealHFModel uses attn_implementation='eager' and transient forward hooks to feed cache.note_attention immediately after each layer's cache update, so attention-based policies receive real probabilities without holding all 30 layers' attention tensors at once.
- Every forward defers cache enforcement so HF's causal mask size matches the exact key count appended during that pass; this avoids a mask/KV mismatch when evict_block > 0.
- Prefill is chunked to keep 2K-4K contexts within 4 GB VRAM; all arms use the same chunk size and the same pretrained model instance.
- FoveatedKVCache is available and included in this run.

Full provenance and raw samples: `C:\Users\shaik\UniqKache\experiments\results\real_model_pivot_smoke.json` (elapsed 41.8s).
