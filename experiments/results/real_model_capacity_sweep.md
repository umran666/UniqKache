# Real-model KV-cache benchmark (full)

**Model:** `HuggingFaceTB/SmolLM2-135M-Instruct` (fp16, 134,515,008 params, revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`) · **GPU:** NVIDIA GeForce RTX 3050 Laptop GPU · **Corpus:** Salesforce/wikitext/wikitext-2-raw-v1/test · **Seed:** 0

**Objective:** quality-constrained performance on a pretrained LM: perplexity <= full_cache * 1.01, minimise median TPOT and live payload bytes · **Quality gates:** PPL <= 20.9484 x 1.01 = 21.1578 AND needle accuracy >= 0.95

**Workload:** latency ctx=1024 tok, decode=12 tok, 5 interleaved reps; PPL 1536 tok (chunk=32); needle ctx=2048 tok at depths [0.1, 0.5, 0.9], 7 independent trials/depth (21/arm); capacity=None, sinks=4, evict_block=16.

| Arm | Backend | Policy | Cap | Median TPOT (ms) | CV | Speedup vs full | Live payload (B) | Payload cut | PPL | ΔPPL | Needle acc | PPL gate | Needle gate | Full gate |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| full_cache | reference | full_cache | — | 53.55 | 0.059 | 1.00x | 23,869,440 | 0.0% | 20.9484 | +0.00% | 1.00 | PASS | PASS | PASS |
| stream_quant_full | stream_quant | full_cache | — | 69.41 | 0.021 | 0.77x | 13,512,960 | 43.4% | 20.9432 | -0.02% | 1.00 | PASS | PASS | PASS |
| fast_sliding_window@cap512 | fast | sliding_window | 512 | 51.01 | 0.055 | 1.05x | 11,704,320 | 51.0% | 21.2261 | +1.33% | 0.33 | FAIL | FAIL | FAIL |
| fast_token_importance@cap512 | fast | token_importance | 512 | 59.43 | 0.052 | 0.90x | 11,704,320 | 51.0% | 27.8081 | +32.75% | 0.00 | FAIL | FAIL | FAIL |
| fast_importance@cap512 | fast | fast_importance | 512 | 58.79 | 0.034 | 0.91x | 11,704,320 | 51.0% | 28.4807 | +35.96% | 0.00 | FAIL | FAIL | FAIL |
| stream_quant_fast_importance@cap512 | stream_quant | fast_importance | 512 | 80.96 | 0.039 | 0.66x | 7,027,200 | 70.6% | 28.4540 | +35.83% | 0.00 | FAIL | FAIL | FAIL |
| fast_sliding_window@cap1024 | fast | sliding_window | 1024 | 51.27 | 0.037 | 1.04x | 23,477,760 | 1.6% | 20.8747 | -0.35% | 0.33 | PASS | FAIL | FAIL |
| fast_token_importance@cap1024 | fast | token_importance | 1024 | 64.34 | 0.040 | 0.83x | 23,477,760 | 1.6% | 22.4927 | +7.37% | 0.00 | FAIL | FAIL | FAIL |
| fast_importance@cap1024 | fast | fast_importance | 1024 | 64.56 | 0.053 | 0.83x | 23,477,760 | 1.6% | 22.6642 | +8.19% | 0.00 | FAIL | FAIL | FAIL |
| stream_quant_fast_importance@cap1024 | stream_quant | fast_importance | 1024 | 113.79 | 0.094 | 0.47x | 13,455,360 | 43.6% | 22.6716 | +8.23% | 0.00 | FAIL | FAIL | FAIL |

## Quality-constrained frontier (PPL <= 21.1578 AND needle >= 0.95)

- `full_cache` (cap=unbounded): median TPOT=53.55 ms, live payload=23,869,440 B, PPL=20.9484, needle=1.00
- `stream_quant_full` (cap=unbounded): median TPOT=69.41 ms, live payload=13,512,960 B, PPL=20.9432, needle=1.00

## Raw interleaved TPOT samples (ms)

- `full_cache`: [58.17, 58.44, 51.82, 53.55, 50.68]
- `stream_quant_full`: [69.41, 67.62, 70.47, 71.69, 68.14]
- `fast_sliding_window@cap512`: [51.01, 52.48, 49.22, 55.02, 46.77]
- `fast_token_importance@cap512`: [55.71, 60.64, 58.2, 59.43, 65.1]
- `fast_importance@cap512`: [57.56, 58.79, 56.75, 60.87, 62.03]
- `stream_quant_fast_importance@cap512`: [81.17, 75.13, 74.57, 80.98, 80.96]
- `fast_sliding_window@cap1024`: [54.04, 51.27, 50.08, 53.63, 49.26]
- `fast_token_importance@cap1024`: [67.53, 61.02, 68.07, 64.34, 63.94]
- `fast_importance@cap1024`: [69.92, 59.58, 64.56, 65.95, 62.78]
- `stream_quant_fast_importance@cap1024`: [139.86, 113.79, 113.63, 107.63, 119.85]

## Needle-in-a-haystack detail

Full-cache needle accuracy: **1.00** — diagnostic

Per-arm accuracy by depth:

- `full_cache`: overall=1.00 (21/21) by depth={'0.1': 1.0, '0.5': 1.0, '0.9': 1.0}
- `stream_quant_full`: overall=1.00 (21/21) by depth={'0.1': 1.0, '0.5': 1.0, '0.9': 1.0}
- `fast_sliding_window@cap512`: overall=0.33 (7/21) by depth={'0.1': 0.0, '0.5': 0.0, '0.9': 1.0}
- `fast_token_importance@cap512`: overall=0.00 (0/21) by depth={'0.1': 0.0, '0.5': 0.0, '0.9': 0.0}
- `fast_importance@cap512`: overall=0.00 (0/21) by depth={'0.1': 0.0, '0.5': 0.0, '0.9': 0.0}
- `stream_quant_fast_importance@cap512`: overall=0.00 (0/21) by depth={'0.1': 0.0, '0.5': 0.0, '0.9': 0.0}
- `fast_sliding_window@cap1024`: overall=0.33 (7/21) by depth={'0.1': 0.0, '0.5': 0.0, '0.9': 1.0}
- `fast_token_importance@cap1024`: overall=0.00 (0/21) by depth={'0.1': 0.0, '0.5': 0.0, '0.9': 0.0}
- `fast_importance@cap1024`: overall=0.00 (0/21) by depth={'0.1': 0.0, '0.5': 0.0, '0.9': 0.0}
- `stream_quant_fast_importance@cap1024`: overall=0.00 (0/21) by depth={'0.1': 0.0, '0.5': 0.0, '0.9': 0.0}

Sample failed trials (all cases in JSON):

- `fast_sliding_window@cap512` depth=0.1 trial=0 code=4-8-2-9 generated=' access code for Vault 7 is 12345678901'
- `fast_sliding_window@cap512` depth=0.1 trial=1 code=7-1-5-3 generated=' access code for Vault 7 is: 1234567890'
- `fast_sliding_window@cap512` depth=0.1 trial=2 code=2-6-9-4 generated=' access code for Vault 7 is 1234567890.'
- `fast_sliding_window@cap512` depth=0.1 trial=3 code=8-3-0-7 generated=' access code for Vault 7 is 12345678901'
- `fast_sliding_window@cap512` depth=0.1 trial=4 code=5-9-1-6 generated=' access code for Vault 7 is 12345678901'
- `fast_sliding_window@cap512` depth=0.1 trial=5 code=3-4-7-2 generated=' access code for Vault 7 is 1234567890.'
- `fast_sliding_window@cap512` depth=0.1 trial=6 code=9-2-6-8 generated=' access code for Vault 7 is: 1234567890'
- `fast_sliding_window@cap512` depth=0.5 trial=7 code=1-7-4-0 generated=' access code for Vault 7 is 1234567890.'
- `fast_sliding_window@cap512` depth=0.5 trial=8 code=6-0-3-5 generated=' access code for Vault 7 is 1234567890.'
- `fast_sliding_window@cap512` depth=0.5 trial=9 code=2-8-5-1 generated=' access code for Vault 7 is 1234567890.'
- `fast_sliding_window@cap512` depth=0.5 trial=10 code=7-4-9-6 generated=' access code for Vault 7 is 1234567890.'
- `fast_sliding_window@cap512` depth=0.5 trial=11 code=0-5-2-8 generated=' access code for Vault 7 is 1234567890.'
- `fast_sliding_window@cap512` depth=0.5 trial=12 code=4-1-8-3 generated=' access code for Vault 7 is 1234567890.'
- `fast_sliding_window@cap512` depth=0.5 trial=13 code=8-6-0-2 generated=' access code for Vault 7 is 1234567890.'
- `fast_token_importance@cap512` depth=0.1 trial=0 code=4-8-2-9 generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'
- `fast_token_importance@cap512` depth=0.1 trial=1 code=7-1-5-3 generated='Code = 10000000000000000'
- `fast_token_importance@cap512` depth=0.1 trial=2 code=2-6-9-4 generated='AccessAccessAccessAccessAccessAccessAccessAccessAccessAccessAccessAccessAccessAccessAccessAccessAccessAccessAccessAccess'
- `fast_token_importance@cap512` depth=0.1 trial=3 code=8-3-0-7 generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'
- `fast_token_importance@cap512` depth=0.1 trial=4 code=5-9-1-6 generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'
- `fast_token_importance@cap512` depth=0.1 trial=5 code=3-4-7-2 generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'
- `fast_token_importance@cap512` depth=0.1 trial=6 code=9-2-6-8 generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'
- `fast_token_importance@cap512` depth=0.5 trial=7 code=1-7-4-0 generated='AccessAccessAccessAccessAccessAccessAccessAccessAccessAccessAccessAccessAccessAccessAccessAccessAccessAccessAccessAccess'
- `fast_token_importance@cap512` depth=0.5 trial=8 code=6-0-3-5 generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'
- `fast_token_importance@cap512` depth=0.5 trial=9 code=2-8-5-1 generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'
- `fast_token_importance@cap512` depth=0.5 trial=10 code=7-4-9-6 generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'
- `fast_token_importance@cap512` depth=0.5 trial=11 code=0-5-2-8 generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'
- `fast_token_importance@cap512` depth=0.5 trial=12 code=4-1-8-3 generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'
- `fast_token_importance@cap512` depth=0.5 trial=13 code=8-6-0-2 generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'
- `fast_token_importance@cap512` depth=0.9 trial=14 code=3-9-5-7 generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'
- `fast_token_importance@cap512` depth=0.9 trial=15 code=1-3-6-9 generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'

## Compatibility notes

- src/uniqkache/models/hf_backend.py on transformers 5.10.4 returns no attention weights (sdpa ignores output_attentions and LlamaModel no longer collects all_attentions), so attention_based / token_importance / fast_importance / lru silently receive zero attention signal there.
- UniqKacheLayer.__init__ calls super().__init__() which executes self.keys = None; on the reference LayerStorage this writes store._keys = None and wipes its live K/V buffer while metadata.num_tokens stays unchanged (NaN logits). FastKVCache / StreamingQuantKVCache have a plain _keys attribute and are unaffected. This harness uses _SafeUniqKacheLayer / _SafeUniqKacheHFCache (harness-local subclasses) that skip that setter, without modifying src/.
- RealHFModel uses attn_implementation='eager' and transient forward hooks to feed cache.note_attention immediately after each layer's cache update, so attention-based policies receive real probabilities without holding all 30 layers' attention tensors at once.
- Every forward defers cache enforcement so HF's causal mask size matches the exact key count appended during that pass; this avoids a mask/KV mismatch when evict_block > 0.
- Prefill is chunked to keep 2K-4K contexts within 4 GB VRAM; all arms use the same chunk size and the same pretrained model instance.
- FoveatedKVCache is not yet importable (uniqkache.cache.foveated not found); --foveated / --arm-config arms activate automatically once src/uniqkache/cache/foveated.py exists.

Full provenance and raw samples: `C:\Users\shaik\UniqKache\experiments\results\real_model_capacity_sweep.json` (elapsed 655.3s).
