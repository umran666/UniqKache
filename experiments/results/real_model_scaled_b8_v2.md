# Real-model KV-cache benchmark (quick)

**Model:** `HuggingFaceTB/SmolLM2-135M-Instruct` (fp16, 134,515,008 params, revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`) · **GPU:** NVIDIA GeForce RTX 3050 Laptop GPU · **Corpus:** Salesforce/wikitext/wikitext-2-raw-v1/test · **Seed:** 0

**Objective:** quality-constrained performance on a pretrained LM: perplexity <= full_cache * 1.01, minimise median TPOT and live payload bytes · **Quality gates:** PPL <= 48.0294 x 1.01 = 48.5097 AND needle accuracy >= 0.95

**Workload:** latency ctx=2048 tok, decode=6 tok, 5 interleaved reps; PPL 256 tok (chunk=32); needle ctx=1536 tok at depths [0.1, 0.5, 0.9], 3 independent trials/depth (9/arm); capacity=256, sinks=4, evict_block=16.

| Arm | Backend | Policy | Cap | Median TPOT (ms) | CV | Speedup vs full | Live payload (B) | Payload cut | PPL | ΔPPL | Needle acc | PPL gate | Needle gate | Full gate |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| full_cache | reference | full_cache | — | 45.74 | 0.114 | 1.00x | 378,593,280 | 0.0% | 48.0294 | +0.00% | 1.00 | PASS | PASS | PASS |
| stream_quant_full | stream_quant | full_cache | — | 65.90 | 0.023 | 0.69x | 210,216,960 | 44.5% | 48.0177 | -0.02% | 1.00 | PASS | PASS | PASS |
| foveated_int8_dense | foveated | full_cache | — | 53.10 | 0.051 | 0.86x | 210,216,960 | 44.5% | 48.0177 | -0.02% | 1.00 | PASS | PASS | PASS |
| foveated_exact_topk_128 | foveated | full_cache | — | 68.06 | 0.065 | 0.67x | 210,216,960 | 44.5% | 48.0177 | -0.02% | 1.00 | PASS | PASS | PASS |
| foveated_exact_topk_256 | foveated | full_cache | — | 66.75 | 0.071 | 0.69x | 210,216,960 | 44.5% | 48.0177 | -0.02% | 1.00 | PASS | PASS | PASS |
| foveated_exact_topk_512 | foveated | full_cache | — | 64.18 | 0.039 | 0.71x | 210,216,960 | 44.5% | 48.0177 | -0.02% | 1.00 | PASS | PASS | PASS |

## Quality-constrained frontier (PPL <= 48.5097 AND needle >= 0.95)

- `full_cache` (cap=unbounded): median TPOT=45.74 ms, live payload=378,593,280 B, PPL=48.0294, needle=1.00
- `stream_quant_full` (cap=unbounded): median TPOT=65.90 ms, live payload=210,216,960 B, PPL=48.0177, needle=1.00
- `foveated_int8_dense` (cap=unbounded): median TPOT=53.10 ms, live payload=210,216,960 B, PPL=48.0177, needle=1.00
- `foveated_exact_topk_128` (cap=unbounded): median TPOT=68.06 ms, live payload=210,216,960 B, PPL=48.0177, needle=1.00
- `foveated_exact_topk_256` (cap=unbounded): median TPOT=66.75 ms, live payload=210,216,960 B, PPL=48.0177, needle=1.00
- `foveated_exact_topk_512` (cap=unbounded): median TPOT=64.18 ms, live payload=210,216,960 B, PPL=48.0177, needle=1.00

## Raw interleaved TPOT samples (ms)

- `full_cache`: [58.85, 45.45, 46.3, 45.74, 43.79]
- `stream_quant_full`: [69.53, 65.77, 65.36, 67.28, 65.9]
- `foveated_int8_dense`: [53.1, 53.76, 47.49, 53.34, 48.77]
- `foveated_exact_topk_128`: [77.23, 68.06, 64.73, 65.55, 70.24]
- `foveated_exact_topk_256`: [67.17, 61.1, 64.3, 66.75, 75.43]
- `foveated_exact_topk_512`: [66.0, 59.57, 60.98, 64.18, 64.84]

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

Full provenance and raw samples: `C:\Users\shaik\UniqKache\experiments\results\real_model_scaled_b8_v2.json` (elapsed 175.8s).
