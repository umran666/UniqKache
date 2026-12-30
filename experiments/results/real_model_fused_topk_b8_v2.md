# Real-model KV-cache benchmark (quick)

**Model:** `HuggingFaceTB/SmolLM2-135M-Instruct` (fp16, 134,515,008 params, revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`) · **GPU:** NVIDIA GeForce RTX 3050 Laptop GPU · **Corpus:** Salesforce/wikitext/wikitext-2-raw-v1/test · **Seed:** 0

**Objective:** quality-constrained performance on a pretrained LM: perplexity <= full_cache * 1.01, minimise median TPOT and live payload bytes · **Quality gates:** PPL <= 48.0294 x 1.01 = 48.5097 AND needle accuracy >= 0.95

**Workload:** latency ctx=2048 tok, decode=8 tok, 7 interleaved reps; PPL 256 tok (chunk=32); needle ctx=1536 tok at depths [0.1, 0.5, 0.9], 3 independent trials/depth (9/arm); capacity=256, sinks=4, evict_block=16.

| Arm | Backend | Policy | Cap | Median TPOT (ms) | CV | Speedup vs full | Live payload (B) | Payload cut | PPL | ΔPPL | Needle acc | PPL gate | Needle gate | Full gate |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| full_cache | reference | full_cache | — | 60.12 | 0.292 | 1.00x | 378,961,920 | 0.0% | 48.0294 | +0.00% | 1.00 | PASS | PASS | PASS |
| foveated_fused_dense | foveated | full_cache | — | 81.54 | 0.169 | 0.74x | 378,961,920 | 0.0% | 47.9941 | -0.07% | 1.00 | PASS | PASS | PASS |
| foveated_fused_topk_256 | foveated | full_cache | — | 90.92 | 0.179 | 0.66x | 378,961,920 | 0.0% | 47.9941 | -0.07% | 1.00 | PASS | PASS | PASS |
| foveated_fused_topk_512 | foveated | full_cache | — | 79.51 | 0.136 | 0.76x | 378,961,920 | 0.0% | 47.9941 | -0.07% | 1.00 | PASS | PASS | PASS |
| foveated_fused_topk_1024 | foveated | full_cache | — | 94.59 | 0.126 | 0.64x | 378,961,920 | 0.0% | 47.9941 | -0.07% | 1.00 | PASS | PASS | PASS |

## Quality-constrained frontier (PPL <= 48.5097 AND needle >= 0.95)

- `full_cache` (cap=unbounded): median TPOT=60.12 ms, live payload=378,961,920 B, PPL=48.0294, needle=1.00
- `foveated_fused_dense` (cap=unbounded): median TPOT=81.54 ms, live payload=378,961,920 B, PPL=47.9941, needle=1.00
- `foveated_fused_topk_256` (cap=unbounded): median TPOT=90.92 ms, live payload=378,961,920 B, PPL=47.9941, needle=1.00
- `foveated_fused_topk_512` (cap=unbounded): median TPOT=79.51 ms, live payload=378,961,920 B, PPL=47.9941, needle=1.00
- `foveated_fused_topk_1024` (cap=unbounded): median TPOT=94.59 ms, live payload=378,961,920 B, PPL=47.9941, needle=1.00

## Raw interleaved TPOT samples (ms)

- `full_cache`: [105.94, 63.75, 84.13, 48.06, 47.18, 60.12, 59.58]
- `foveated_fused_dense`: [83.52, 81.0, 81.88, 81.54, 45.78, 77.46, 86.92]
- `foveated_fused_topk_256`: [103.38, 87.23, 99.29, 90.92, 55.5, 73.83, 95.86]
- `foveated_fused_topk_512`: [79.51, 78.94, 84.81, 76.75, 54.29, 90.17, 83.39]
- `foveated_fused_topk_1024`: [83.05, 80.92, 75.15, 94.59, 105.69, 106.89, 98.22]

## Needle-in-a-haystack detail

Full-cache needle accuracy: **1.00** — diagnostic

Per-arm accuracy by depth:

- `full_cache`: overall=1.00 (9/9) by depth={'0.1': 1.0, '0.5': 1.0, '0.9': 1.0}
- `foveated_fused_dense`: overall=1.00 (9/9) by depth={'0.1': 1.0, '0.5': 1.0, '0.9': 1.0}
- `foveated_fused_topk_256`: overall=1.00 (9/9) by depth={'0.1': 1.0, '0.5': 1.0, '0.9': 1.0}
- `foveated_fused_topk_512`: overall=1.00 (9/9) by depth={'0.1': 1.0, '0.5': 1.0, '0.9': 1.0}
- `foveated_fused_topk_1024`: overall=1.00 (9/9) by depth={'0.1': 1.0, '0.5': 1.0, '0.9': 1.0}

Sample failed trials (all cases in JSON):

- None

## Compatibility notes

- src/uniqkache/models/hf_backend.py on transformers 5.10.4 returns no attention weights (sdpa ignores output_attentions and LlamaModel no longer collects all_attentions), so attention_based / token_importance / fast_importance / lru silently receive zero attention signal there.
- UniqKacheLayer.__init__ calls super().__init__() which executes self.keys = None; on the reference LayerStorage this writes store._keys = None and wipes its live K/V buffer while metadata.num_tokens stays unchanged (NaN logits). FastKVCache / StreamingQuantKVCache have a plain _keys attribute and are unaffected. This harness uses _SafeUniqKacheLayer / _SafeUniqKacheHFCache (harness-local subclasses) that skip that setter, without modifying src/.
- RealHFModel uses attn_implementation='eager' and transient forward hooks to feed cache.note_attention immediately after each layer's cache update, so attention-based policies receive real probabilities without holding all 30 layers' attention tensors at once.
- Every forward defers cache enforcement so HF's causal mask size matches the exact key count appended during that pass; this avoids a mask/KV mismatch when evict_block > 0.
- Prefill is chunked to keep 2K-4K contexts within 4 GB VRAM; all arms use the same chunk size and the same pretrained model instance.
- FoveatedKVCache is available and included in this run.

Full provenance and raw samples: `C:\Users\shaik\UniqKache\experiments\results\real_model_fused_topk_b8_v2.json` (elapsed 161.8s).
