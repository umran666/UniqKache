# Real-model KV-cache benchmark (capacity sweep)

**Model:** `HuggingFaceTB/SmolLM2-135M-Instruct` (fp16, 134,515,008 params, revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`) · **GPU:** NVIDIA GeForce RTX 3050 Laptop GPU · **Corpus:** Salesforce/wikitext/wikitext-2-raw-v1/test · **Seed:** 0

**Objective:** quality-constrained performance on a pretrained LM: perplexity <= full_cache * 1.01, minimise median TPOT and live payload bytes · **Quality gates:** PPL <= 20.9484 x 1.01 = 21.1578 AND needle accuracy >= 0.95

**Workload:** latency ctx=2048 tok, decode=12 tok, 5 interleaved reps; PPL 1536 tok (chunk=32); needle ctx=2048 tok at depths [0.1, 0.5, 0.9], 1 independent trials/depth (3/arm); capacity=None, sinks=4, evict_block=16.

| Arm | Backend | Policy | Cap | Median TPOT (ms) | CV | Speedup vs full | Live payload (B) | Payload cut | PPL | ΔPPL | Needle acc | PPL gate | Needle gate | Full gate |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| full_cache | reference | full_cache | — | 54.18 | 0.086 | 1.00x | 47,462,400 | 0.0% | 20.9484 | +0.00% | 1.00 | PASS | PASS | PASS |
| stream_quant_full | stream_quant | full_cache | — | 65.53 | 0.020 | 0.83x | 26,415,360 | 44.3% | 20.9432 | -0.02% | 1.00 | PASS | PASS | PASS |
| fast_sliding_window@cap512 | fast | sliding_window | 512 | 47.27 | 0.063 | 1.15x | 11,704,320 | 75.3% | 21.2261 | +1.33% | 0.33 | FAIL | FAIL | FAIL |
| fast_token_importance@cap512 | fast | token_importance | 512 | 56.33 | 0.093 | 0.96x | 11,704,320 | 75.3% | 27.8081 | +32.75% | 0.00 | FAIL | FAIL | FAIL |
| fast_importance@cap512 | fast | fast_importance | 512 | 58.04 | 0.050 | 0.93x | 11,704,320 | 75.3% | 28.4807 | +35.96% | 0.00 | FAIL | FAIL | FAIL |
| stream_quant_fast_importance@cap512 | stream_quant | fast_importance | 512 | 75.25 | 0.141 | 0.72x | 7,027,200 | 85.2% | 28.4540 | +35.83% | 0.00 | FAIL | FAIL | FAIL |
| fast_sliding_window@cap1024 | fast | sliding_window | 1024 | 43.82 | 0.093 | 1.24x | 23,500,800 | 50.5% | 20.8747 | -0.35% | 0.33 | PASS | FAIL | FAIL |
| fast_token_importance@cap1024 | fast | token_importance | 1024 | 55.66 | 0.105 | 0.97x | 23,500,800 | 50.5% | 22.4927 | +7.37% | 0.00 | FAIL | FAIL | FAIL |
| fast_importance@cap1024 | fast | fast_importance | 1024 | 55.11 | 0.120 | 0.98x | 23,500,800 | 50.5% | 22.6642 | +8.19% | 0.00 | FAIL | FAIL | FAIL |
| stream_quant_fast_importance@cap1024 | stream_quant | fast_importance | 1024 | 74.06 | 0.095 | 0.73x | 13,478,400 | 71.6% | 22.6716 | +8.23% | 0.00 | FAIL | FAIL | FAIL |

## Quality-constrained frontier (PPL <= 21.1578 AND needle >= 0.95)

- `full_cache` (cap=unbounded): median TPOT=54.18 ms, live payload=47,462,400 B, PPL=20.9484, needle=1.00
- `stream_quant_full` (cap=unbounded): median TPOT=65.53 ms, live payload=26,415,360 B, PPL=20.9432, needle=1.00

## Raw interleaved TPOT samples (ms)

- `full_cache`: [59.29, 58.9, 48.45, 54.18, 48.99]
- `stream_quant_full`: [68.34, 65.02, 66.65, 64.87, 65.53]
- `fast_sliding_window@cap512`: [47.99, 47.19, 47.27, 50.92, 41.72]
- `fast_token_importance@cap512`: [55.19, 56.33, 56.64, 67.24, 51.24]
- `fast_importance@cap512`: [62.46, 54.85, 59.4, 58.04, 54.79]
- `stream_quant_fast_importance@cap512`: [62.66, 74.9, 78.06, 96.69, 75.25]
- `fast_sliding_window@cap1024`: [38.37, 47.41, 43.82, 42.39, 50.32]
- `fast_token_importance@cap1024`: [45.94, 55.66, 53.05, 58.09, 63.52]
- `fast_importance@cap1024`: [43.34, 57.85, 55.11, 44.99, 56.8]
- `stream_quant_fast_importance@cap1024`: [74.22, 74.06, 62.71, 64.14, 80.53]

## Needle-in-a-haystack detail

Full-cache needle accuracy: **1.00** — diagnostic

Per-arm accuracy by depth:

- `full_cache`: overall=1.00 (3/3) by depth={'0.1': 1.0, '0.5': 1.0, '0.9': 1.0}
- `stream_quant_full`: overall=1.00 (3/3) by depth={'0.1': 1.0, '0.5': 1.0, '0.9': 1.0}
- `fast_sliding_window@cap512`: overall=0.33 (1/3) by depth={'0.1': 0.0, '0.5': 0.0, '0.9': 1.0}
- `fast_token_importance@cap512`: overall=0.00 (0/3) by depth={'0.1': 0.0, '0.5': 0.0, '0.9': 0.0}
- `fast_importance@cap512`: overall=0.00 (0/3) by depth={'0.1': 0.0, '0.5': 0.0, '0.9': 0.0}
- `stream_quant_fast_importance@cap512`: overall=0.00 (0/3) by depth={'0.1': 0.0, '0.5': 0.0, '0.9': 0.0}
- `fast_sliding_window@cap1024`: overall=0.33 (1/3) by depth={'0.1': 0.0, '0.5': 0.0, '0.9': 1.0}
- `fast_token_importance@cap1024`: overall=0.00 (0/3) by depth={'0.1': 0.0, '0.5': 0.0, '0.9': 0.0}
- `fast_importance@cap1024`: overall=0.00 (0/3) by depth={'0.1': 0.0, '0.5': 0.0, '0.9': 0.0}
- `stream_quant_fast_importance@cap1024`: overall=0.00 (0/3) by depth={'0.1': 0.0, '0.5': 0.0, '0.9': 0.0}

Sample failed trials (all cases in JSON):

- `fast_sliding_window@cap512` depth=0.1 trial=0 code=4-8-2-9 generated=' access code for Vault 7 is 12345678901'
- `fast_sliding_window@cap512` depth=0.5 trial=1 code=7-1-5-3 generated=' access code for Vault 7 is: 1234567890'
- `fast_token_importance@cap512` depth=0.1 trial=0 code=4-8-2-9 generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'
- `fast_token_importance@cap512` depth=0.5 trial=1 code=7-1-5-3 generated='Access\n\nassistant\n"The new employee, John, is very nervous on his'
- `fast_token_importance@cap512` depth=0.9 trial=2 code=2-6-9-4 generated='AccessAccessAccessAccessAccessAccessAccessAccessAccessAccessAccessAccessAccessAccessAccessAccessAccessAccessAccessAccess'
- `fast_importance@cap512` depth=0.1 trial=0 code=4-8-2-9 generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'
- `fast_importance@cap512` depth=0.5 trial=1 code=7-1-5-3 generated='Access\n\nassistant\n"I am a professional photographer and videographer. I have'
- `fast_importance@cap512` depth=0.9 trial=2 code=2-6-9-4 generated='Access\n\nassistant\n"The ancient civilization of the Sumerians, who flourished'
- `stream_quant_fast_importance@cap512` depth=0.1 trial=0 code=4-8-2-9 generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'
- `stream_quant_fast_importance@cap512` depth=0.5 trial=1 code=7-1-5-3 generated='Access\n\nassistant\n"I am a professional photographer and videographer. I have'
- `stream_quant_fast_importance@cap512` depth=0.9 trial=2 code=2-6-9-4 generated='Access\n\nassistant\n"The ancient civilization of the Sumerians, who flourished'
- `fast_sliding_window@cap1024` depth=0.1 trial=0 code=4-8-2-9 generated=' access code for Vault 7 is 1234567890.'
- `fast_sliding_window@cap1024` depth=0.5 trial=1 code=7-1-5-3 generated=' access code for Vault 7 is: 1234567890'
- `fast_token_importance@cap1024` depth=0.1 trial=0 code=4-8-2-9 generated="AccessCodeForThisItemIs:\n\nI'm looking for a code that can be used to"
- `fast_token_importance@cap1024` depth=0.5 trial=1 code=7-1-5-3 generated='Code\nsystem\n\nuser\nI am writing a story about a young woman'
- `fast_token_importance@cap1024` depth=0.9 trial=2 code=2-6-9-4 generated='Code\nsystem\n\nuser\nI am writing a story about a young woman'
- `fast_importance@cap1024` depth=0.1 trial=0 code=4-8-2-9 generated="AccessCodeForThisItemIs:\n\nI'm trying to find the access code for a specific"
- `fast_importance@cap1024` depth=0.5 trial=1 code=7-1-5-3 generated='Code\nsystem\n\nuser\nI am writing a story about a young woman'
- `fast_importance@cap1024` depth=0.9 trial=2 code=2-6-9-4 generated='Code:\nassistant\nThe access code for the vault is:\n\nAccess Code'
- `stream_quant_fast_importance@cap1024` depth=0.1 trial=0 code=4-8-2-9 generated="AccessCodeForThisItemIs:\n\nI'm sorry for the inconvenience, but as an AI"
- `stream_quant_fast_importance@cap1024` depth=0.5 trial=1 code=7-1-5-3 generated='Code\nsystem\n\nuser\nI am writing a story about a young woman'
- `stream_quant_fast_importance@cap1024` depth=0.9 trial=2 code=2-6-9-4 generated='Code:\nassistant\nThe access code for the vault is:\n\nAccess Code'

## Compatibility notes

- src/uniqkache/models/hf_backend.py on transformers 5.10.4 returns no attention weights (sdpa ignores output_attentions and LlamaModel no longer collects all_attentions), so attention_based / token_importance / fast_importance / lru silently receive zero attention signal there.
- UniqKacheLayer.__init__ calls super().__init__() which executes self.keys = None; on the reference LayerStorage this writes store._keys = None and wipes its live K/V buffer while metadata.num_tokens stays unchanged (NaN logits). FastKVCache / StreamingQuantKVCache have a plain _keys attribute and are unaffected. This harness uses _SafeUniqKacheLayer / _SafeUniqKacheHFCache (harness-local subclasses) that skip that setter, without modifying src/.
- RealHFModel uses attn_implementation='eager' and transient forward hooks to feed cache.note_attention immediately after each layer's cache update, so attention-based policies receive real probabilities without holding all 30 layers' attention tensors at once.
- Every forward defers cache enforcement so HF's causal mask size matches the exact key count appended during that pass; this avoids a mask/KV mismatch when evict_block > 0.
- Prefill is chunked to keep 2K-4K contexts within 4 GB VRAM; all arms use the same chunk size and the same pretrained model instance.
- FoveatedKVCache is available and included in this run.

Full provenance and raw samples: `C:\Users\shaik\UniqKache\experiments\results\real_model_capacity_sweep_ctx2048.json` (elapsed 225.5s).
