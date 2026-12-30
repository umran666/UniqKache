# Real-model KV-cache benchmark (quick)

**Model:** `HuggingFaceTB/SmolLM2-135M-Instruct` (fp16, 134,515,008 params, revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`) · **GPU:** NVIDIA GeForce RTX 3050 Laptop GPU · **Corpus:** Salesforce/wikitext/wikitext-2-raw-v1/test · **Seed:** 0

**Objective:** quality-constrained performance on a pretrained LM: perplexity <= full_cache * 1.01, minimise median TPOT and live payload bytes · **Quality gates:** PPL <= 48.0294 x 1.01 = 48.5097 AND needle accuracy >= 0.95

**Workload:** latency ctx=1024 tok, decode=8 tok, 5 interleaved reps; PPL 256 tok (chunk=32); needle ctx=1536 tok at depths [0.1, 0.5, 0.9], 3 independent trials/depth (9/arm); capacity=256, sinks=4, evict_block=16.

| Arm | Backend | Policy | Cap | Median TPOT (ms) | CV | Speedup vs full | Live payload (B) | Payload cut | PPL | ΔPPL | Needle acc | PPL gate | Needle gate | Full gate |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| full_cache | reference | full_cache | — | 50.15 | 0.075 | 1.00x | 23,777,280 | 0.0% | 48.0294 | +0.00% | 1.00 | PASS | PASS | PASS |
| stream_quant_full | stream_quant | full_cache | — | 65.63 | 0.048 | 0.76x | 13,420,800 | 43.6% | 48.0177 | -0.02% | 1.00 | PASS | PASS | PASS |
| foveated_int8_dense | foveated | full_cache | — | 57.76 | 0.064 | 0.87x | 13,420,800 | 43.6% | 48.0177 | -0.02% | 1.00 | PASS | PASS | PASS |
| foveated_exact_topk_128 | foveated | full_cache | — | 76.72 | 0.066 | 0.65x | 13,420,800 | 43.6% | 48.0177 | -0.02% | 1.00 | PASS | PASS | PASS |
| foveated_exact_topk_256 | foveated | full_cache | — | 75.54 | 0.063 | 0.66x | 13,420,800 | 43.6% | 48.0177 | -0.02% | 1.00 | PASS | PASS | PASS |
| foveated_exact_topk_512 | foveated | full_cache | — | 74.03 | 0.044 | 0.68x | 13,420,800 | 43.6% | 48.0177 | -0.02% | 1.00 | PASS | PASS | PASS |

## Quality-constrained frontier (PPL <= 48.5097 AND needle >= 0.95)

- `full_cache` (cap=unbounded): median TPOT=50.15 ms, live payload=23,777,280 B, PPL=48.0294, needle=1.00
- `stream_quant_full` (cap=unbounded): median TPOT=65.63 ms, live payload=13,420,800 B, PPL=48.0177, needle=1.00
- `foveated_int8_dense` (cap=unbounded): median TPOT=57.76 ms, live payload=13,420,800 B, PPL=48.0177, needle=1.00
- `foveated_exact_topk_128` (cap=unbounded): median TPOT=76.72 ms, live payload=13,420,800 B, PPL=48.0177, needle=1.00
- `foveated_exact_topk_256` (cap=unbounded): median TPOT=75.54 ms, live payload=13,420,800 B, PPL=48.0177, needle=1.00
- `foveated_exact_topk_512` (cap=unbounded): median TPOT=74.03 ms, live payload=13,420,800 B, PPL=48.0177, needle=1.00

## Raw interleaved TPOT samples (ms)

- `full_cache`: [57.77, 53.12, 48.76, 50.15, 46.7]
- `stream_quant_full`: [70.96, 65.63, 62.65, 62.39, 67.39]
- `foveated_int8_dense`: [66.65, 56.93, 56.11, 57.76, 59.7]
- `foveated_exact_topk_128`: [81.36, 85.9, 71.23, 76.72, 74.68]
- `foveated_exact_topk_256`: [69.52, 81.63, 69.16, 76.45, 75.54]
- `foveated_exact_topk_512`: [74.03, 75.9, 80.79, 70.93, 73.47]

## Needle-in-a-haystack detail

Full-cache needle accuracy: **1.00** — diagnostic

Per-arm accuracy by depth:

- `full_cache`: overall=1.00 (9/9) by depth={'0.1': 1.0, '0.5': 1.0, '0.9': 1.0}
- `stream_quant_full`: overall=1.00 (9/9) by depth={'0.1': 1.0, '0.5': 1.0, '0.9': 1.0}
- `foveated_int8_dense`: overall=1.00 (9/9) by depth={'0.1': 1.0, '0.5': 1.0, '0.9': 1.0}
- `foveated_exact_topk_128`: overall=1.00 (9/9) by depth={'0.1': 1.0, '0.5': 1.0, '0.9': 1.0}
- `foveated_exact_topk_256`: overall=1.00 (9/9) by depth={'0.1': 1.0, '0.5': 1.0, '0.9': 1.0}
- `foveated_exact_topk_512`: overall=1.00 (9/9) by depth={'0.1': 1.0, '0.5': 1.0, '0.9': 1.0}

Sample failed trials (all cases in JSON):

- None

## Compatibility notes

- src/uniqkache/models/hf_backend.py on transformers 5.10.4 returns no attention weights (sdpa ignores output_attentions and LlamaModel no longer collects all_attentions), so attention_based / token_importance / fast_importance / lru silently receive zero attention signal there.
- UniqKacheLayer.__init__ calls super().__init__() which executes self.keys = None; on the reference LayerStorage this writes store._keys = None and wipes its live K/V buffer while metadata.num_tokens stays unchanged (NaN logits). FastKVCache / StreamingQuantKVCache have a plain _keys attribute and are unaffected. This harness uses _SafeUniqKacheLayer / _SafeUniqKacheHFCache (harness-local subclasses) that skip that setter, without modifying src/.
- RealHFModel uses attn_implementation='eager' and transient forward hooks to feed cache.note_attention immediately after each layer's cache update, so attention-based policies receive real probabilities without holding all 30 layers' attention tensors at once.
- Every forward defers cache enforcement so HF's causal mask size matches the exact key count appended during that pass; this avoids a mask/KV mismatch when evict_block > 0.
- Prefill is chunked to keep 2K-4K contexts within 4 GB VRAM; all arms use the same chunk size and the same pretrained model instance.
- FoveatedKVCache is available and included in this run.

Full provenance and raw samples: `C:\Users\shaik\UniqKache\experiments\results\real_model_exact_topk_smoke.json` (elapsed 155.3s).
