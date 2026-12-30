# Real-model KV-cache benchmark (quick)

**Model:** `HuggingFaceTB/SmolLM2-135M-Instruct` (fp16, 134,515,008 params, revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`) · **GPU:** NVIDIA GeForce RTX 3050 Laptop GPU · **Corpus:** Salesforce/wikitext/wikitext-2-raw-v1/test · **Seed:** 0

**Objective:** quality-constrained performance on a pretrained LM: perplexity <= full_cache * 1.01, minimise median TPOT and live payload bytes · **Quality gates:** PPL <= 56.5396 x 1.01 = 57.1050 AND needle accuracy >= 0.95

**Workload:** latency ctx=2048 tok, decode=6 tok, 5 interleaved reps; PPL 128 tok (chunk=32); needle ctx=1536 tok at depths [0.1, 0.5, 0.9], 2 independent trials/depth (6/arm); capacity=256, sinks=4, evict_block=16.

| Arm | Backend | Policy | Cap | Median TPOT (ms) | CV | Speedup vs full | Live payload (B) | Payload cut | PPL | ΔPPL | Needle acc | PPL gate | Needle gate | Full gate |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| full_cache | reference | full_cache | — | 50.74 | 0.035 | 1.00x | 378,593,280 | 0.0% | 56.5396 | +0.00% | 1.00 | PASS | PASS | PASS |
| stream_quant_full | stream_quant | full_cache | — | 66.21 | 0.006 | 0.77x | 26,277,120 | 93.1% | 56.5396 | +0.00% | 1.00 | PASS | PASS | PASS |
| foveated_int8_dense | foveated | full_cache | — | 51.35 | 0.037 | 0.99x | 26,277,120 | 93.1% | 57.7488 | +2.14% | 0.67 | FAIL | FAIL | FAIL |
| foveated_exact_topk_128 | foveated | full_cache | — | 64.21 | 0.053 | 0.79x | 26,277,120 | 93.1% | 57.7488 | +2.14% | 0.83 | FAIL | FAIL | FAIL |
| foveated_exact_topk_256 | foveated | full_cache | — | 62.06 | 0.026 | 0.82x | 26,277,120 | 93.1% | 57.7488 | +2.14% | 0.83 | FAIL | FAIL | FAIL |
| foveated_exact_topk_512 | foveated | full_cache | — | 58.78 | 0.049 | 0.86x | 26,277,120 | 93.1% | 57.7488 | +2.14% | 0.83 | FAIL | FAIL | FAIL |

## Quality-constrained frontier (PPL <= 57.1050 AND needle >= 0.95)

- `full_cache` (cap=unbounded): median TPOT=50.74 ms, live payload=378,593,280 B, PPL=56.5396, needle=1.00
- `stream_quant_full` (cap=unbounded): median TPOT=66.21 ms, live payload=26,277,120 B, PPL=56.5396, needle=1.00

## Raw interleaved TPOT samples (ms)

- `full_cache`: [53.58, 50.74, 50.26, 48.09, 51.08]
- `stream_quant_full`: [65.68, 66.64, 65.55, 66.21, 66.23]
- `foveated_int8_dense`: [51.41, 54.78, 50.98, 51.35, 48.75]
- `foveated_exact_topk_128`: [69.26, 63.16, 71.53, 64.21, 63.12]
- `foveated_exact_topk_256`: [61.95, 62.06, 60.55, 64.39, 64.93]
- `foveated_exact_topk_512`: [58.78, 61.6, 58.17, 56.43, 64.79]

## Needle-in-a-haystack detail

Full-cache needle accuracy: **1.00** — diagnostic

Per-arm accuracy by depth:

- `full_cache`: overall=1.00 (6/6) by depth={'0.1': 1.0, '0.5': 1.0, '0.9': 1.0}
- `stream_quant_full`: overall=1.00 (6/6) by depth={'0.1': 1.0, '0.5': 1.0, '0.9': 1.0}
- `foveated_int8_dense`: overall=0.67 (4/6) by depth={'0.1': 0.5, '0.5': 1.0, '0.9': 0.5}
- `foveated_exact_topk_128`: overall=0.83 (5/6) by depth={'0.1': 1.0, '0.5': 1.0, '0.9': 0.5}
- `foveated_exact_topk_256`: overall=0.83 (5/6) by depth={'0.1': 1.0, '0.5': 1.0, '0.9': 0.5}
- `foveated_exact_topk_512`: overall=0.83 (5/6) by depth={'0.1': 1.0, '0.5': 1.0, '0.9': 0.5}

Sample failed trials (all cases in JSON):

- `foveated_int8_dense` depth=0.1 trial=0 code=4-8-2-9 generated='ault 7 is 1667.\nsystem\n\n'
- `foveated_int8_dense` depth=0.9 trial=5 code=3-4-7-2 generated=' access code for Vault 7 is 3-4-2.\n'
- `foveated_exact_topk_128` depth=0.9 trial=5 code=3-4-7-2 generated=' access code for Vault 7 is 3-4-2.\n'
- `foveated_exact_topk_256` depth=0.9 trial=5 code=3-4-7-2 generated=' access code for Vault 7 is 3-4-2.\n'
- `foveated_exact_topk_512` depth=0.9 trial=5 code=3-4-7-2 generated=' access code for Vault 7 is 3-4-2.\n'

## Compatibility notes

- src/uniqkache/models/hf_backend.py on transformers 5.10.4 returns no attention weights (sdpa ignores output_attentions and LlamaModel no longer collects all_attentions), so attention_based / token_importance / fast_importance / lru silently receive zero attention signal there.
- UniqKacheLayer.__init__ calls super().__init__() which executes self.keys = None; on the reference LayerStorage this writes store._keys = None and wipes its live K/V buffer while metadata.num_tokens stays unchanged (NaN logits). FastKVCache / StreamingQuantKVCache have a plain _keys attribute and are unaffected. This harness uses _SafeUniqKacheLayer / _SafeUniqKacheHFCache (harness-local subclasses) that skip that setter, without modifying src/.
- RealHFModel uses attn_implementation='eager' and transient forward hooks to feed cache.note_attention immediately after each layer's cache update, so attention-based policies receive real probabilities without holding all 30 layers' attention tensors at once.
- Every forward defers cache enforcement so HF's causal mask size matches the exact key count appended during that pass; this avoids a mask/KV mismatch when evict_block > 0.
- Prefill is chunked to keep 2K-4K contexts within 4 GB VRAM; all arms use the same chunk size and the same pretrained model instance.
- FoveatedKVCache is available and included in this run.

Full provenance and raw samples: `C:\Users\shaik\UniqKache\experiments\results\real_model_scaled_b8_ctx2048.json` (elapsed 157.5s).
