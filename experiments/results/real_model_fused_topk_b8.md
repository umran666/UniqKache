# Real-model KV-cache benchmark (quick)

**Model:** `HuggingFaceTB/SmolLM2-135M-Instruct` (fp16, 134,515,008 params, revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`) · **GPU:** NVIDIA GeForce RTX 3050 Laptop GPU · **Corpus:** Salesforce/wikitext/wikitext-2-raw-v1/test · **Seed:** 0

**Objective:** quality-constrained performance on a pretrained LM: perplexity <= full_cache * 1.01, minimise median TPOT and live payload bytes · **Quality gates:** PPL <= 48.0294 x 1.01 = 48.5097 AND needle accuracy >= 0.95

**Workload:** latency ctx=2048 tok, decode=8 tok, 5 interleaved reps; PPL 256 tok (chunk=32); needle ctx=1536 tok at depths [0.1, 0.5, 0.9], 3 independent trials/depth (9/arm); capacity=256, sinks=4, evict_block=16.

| Arm | Backend | Policy | Cap | Median TPOT (ms) | CV | Speedup vs full | Live payload (B) | Payload cut | PPL | ΔPPL | Needle acc | PPL gate | Needle gate | Full gate |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| full_cache | reference | full_cache | — | 74.17 | 0.155 | 1.00x | 378,961,920 | 0.0% | 48.0294 | +0.00% | 1.00 | PASS | PASS | PASS |
| foveated_fused_dense | foveated | full_cache | — | 78.82 | 0.127 | 0.94x | 378,961,920 | 0.0% | 47.9941 | -0.07% | 1.00 | PASS | PASS | PASS |
| foveated_fused_topk_256 | foveated | full_cache | — | 91.82 | 0.122 | 0.81x | 378,961,920 | 0.0% | 47.9941 | -0.07% | 1.00 | PASS | PASS | PASS |
| foveated_fused_topk_512 | foveated | full_cache | — | 83.19 | 0.123 | 0.89x | 378,961,920 | 0.0% | 47.9941 | -0.07% | 1.00 | PASS | PASS | PASS |
| foveated_fused_topk_1024 | foveated | full_cache | — | 94.22 | 0.063 | 0.79x | 378,961,920 | 0.0% | 47.9941 | -0.07% | 1.00 | PASS | PASS | PASS |

## Quality-constrained frontier (PPL <= 48.5097 AND needle >= 0.95)

- `full_cache` (cap=unbounded): median TPOT=74.17 ms, live payload=378,961,920 B, PPL=48.0294, needle=1.00
- `foveated_fused_dense` (cap=unbounded): median TPOT=78.82 ms, live payload=378,961,920 B, PPL=47.9941, needle=1.00
- `foveated_fused_topk_256` (cap=unbounded): median TPOT=91.82 ms, live payload=378,961,920 B, PPL=47.9941, needle=1.00
- `foveated_fused_topk_512` (cap=unbounded): median TPOT=83.19 ms, live payload=378,961,920 B, PPL=47.9941, needle=1.00
- `foveated_fused_topk_1024` (cap=unbounded): median TPOT=94.22 ms, live payload=378,961,920 B, PPL=47.9941, needle=1.00

## Raw interleaved TPOT samples (ms)

- `full_cache`: [94.96, 74.17, 90.66, 61.59, 73.27]
- `foveated_fused_dense`: [75.98, 78.82, 86.4, 62.13, 91.32]
- `foveated_fused_topk_256`: [99.4, 100.8, 73.42, 91.82, 79.31]
- `foveated_fused_topk_512`: [62.14, 91.43, 80.32, 85.15, 83.19]
- `foveated_fused_topk_1024`: [91.12, 89.03, 105.55, 94.22, 99.75]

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

Full provenance and raw samples: `C:\Users\shaik\UniqKache\experiments\results\real_model_fused_topk_b8.json` (elapsed 166.9s).
