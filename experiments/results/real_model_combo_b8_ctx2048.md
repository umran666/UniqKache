# Real-model KV-cache benchmark (quick)

**Model:** `HuggingFaceTB/SmolLM2-135M-Instruct` (fp16, 134,515,008 params, revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`) · **GPU:** NVIDIA GeForce RTX 3050 Laptop GPU · **Corpus:** Salesforce/wikitext/wikitext-2-raw-v1/test · **Seed:** 0

**Objective:** quality-constrained performance on a pretrained LM: perplexity <= full_cache * 1.01, minimise median TPOT and live payload bytes · **Quality gates:** PPL <= 28.8690 x 1.01 = 29.1577 AND needle accuracy >= 0.95

**Workload:** latency ctx=2048 tok, decode=8 tok, 9 interleaved reps; PPL 512 tok (chunk=32); needle ctx=2048 tok at depths [0.1, 0.5, 0.9], 7 independent trials/depth (21/arm); capacity=256, sinks=4, evict_block=16.

| Arm | Backend | Policy | Cap | Median TPOT (ms) | CV | Speedup vs full | Live payload (B) | Payload cut | PPL | ΔPPL | Needle acc | PPL gate | Needle gate | Full gate |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| full_cache | reference | full_cache | — | 45.69 | 0.097 | 1.00x | 378,961,920 | 0.0% | 28.8690 | +0.00% | 1.00 | PASS | PASS | PASS |
| stream_quant_full | stream_quant | full_cache | — | 66.21 | 0.012 | 0.69x | 210,585,600 | 44.4% | 28.8761 | +0.02% | 1.00 | PASS | PASS | PASS |
| foveated_fused_dense | foveated | full_cache | — | 47.66 | 0.049 | 0.96x | 378,961,920 | 0.0% | 28.8567 | -0.04% | 1.00 | PASS | PASS | PASS |
| foveated_fused_topk_512 | foveated | full_cache | — | 52.52 | 0.062 | 0.87x | 378,961,920 | 0.0% | 28.8567 | -0.04% | 1.00 | PASS | PASS | PASS |
| foveated_int8_dense | foveated | full_cache | — | 52.20 | 0.046 | 0.88x | 210,585,600 | 44.4% | 28.8637 | -0.02% | 1.00 | PASS | PASS | PASS |
| foveated_int8_topk_512 | foveated | full_cache | — | 69.25 | 0.038 | 0.66x | 210,585,600 | 44.4% | 28.8637 | -0.02% | 1.00 | PASS | PASS | PASS |

## Quality-constrained frontier (PPL <= 29.1577 AND needle >= 0.95)

- `full_cache` (cap=unbounded): median TPOT=45.69 ms, live payload=378,961,920 B, PPL=28.8690, needle=1.00
- `stream_quant_full` (cap=unbounded): median TPOT=66.21 ms, live payload=210,585,600 B, PPL=28.8761, needle=1.00
- `foveated_fused_dense` (cap=unbounded): median TPOT=47.66 ms, live payload=378,961,920 B, PPL=28.8567, needle=1.00
- `foveated_fused_topk_512` (cap=unbounded): median TPOT=52.52 ms, live payload=378,961,920 B, PPL=28.8567, needle=1.00
- `foveated_int8_dense` (cap=unbounded): median TPOT=52.20 ms, live payload=210,585,600 B, PPL=28.8637, needle=1.00
- `foveated_int8_topk_512` (cap=unbounded): median TPOT=69.25 ms, live payload=210,585,600 B, PPL=28.8637, needle=1.00

## Raw interleaved TPOT samples (ms)

- `full_cache`: [58.02, 49.14, 42.26, 44.51, 45.87, 44.45, 42.55, 46.01, 45.69]
- `stream_quant_full`: [67.08, 65.66, 65.98, 66.34, 65.65, 65.28, 67.28, 66.21, 67.72]
- `foveated_fused_dense`: [47.85, 47.66, 47.2, 44.96, 42.6, 47.35, 50.56, 49.37, 49.85]
- `foveated_fused_topk_512`: [60.76, 52.17, 50.26, 50.65, 57.88, 52.16, 52.52, 56.39, 55.1]
- `foveated_int8_dense`: [52.25, 51.55, 48.32, 52.2, 47.26, 51.69, 55.78, 53.5, 52.25]
- `foveated_int8_topk_512`: [71.07, 71.33, 69.92, 67.26, 65.58, 69.25, 69.41, 66.79, 62.89]

## Needle-in-a-haystack detail

Full-cache needle accuracy: **1.00** — diagnostic

Per-arm accuracy by depth:

- `full_cache`: overall=1.00 (21/21) by depth={'0.1': 1.0, '0.5': 1.0, '0.9': 1.0}
- `stream_quant_full`: overall=1.00 (21/21) by depth={'0.1': 1.0, '0.5': 1.0, '0.9': 1.0}
- `foveated_fused_dense`: overall=1.00 (21/21) by depth={'0.1': 1.0, '0.5': 1.0, '0.9': 1.0}
- `foveated_fused_topk_512`: overall=1.00 (21/21) by depth={'0.1': 1.0, '0.5': 1.0, '0.9': 1.0}
- `foveated_int8_dense`: overall=1.00 (21/21) by depth={'0.1': 1.0, '0.5': 1.0, '0.9': 1.0}
- `foveated_int8_topk_512`: overall=1.00 (21/21) by depth={'0.1': 1.0, '0.5': 1.0, '0.9': 1.0}

Sample failed trials (all cases in JSON):

- None

## Compatibility notes

- src/uniqkache/models/hf_backend.py on transformers 5.10.4 returns no attention weights (sdpa ignores output_attentions and LlamaModel no longer collects all_attentions), so attention_based / token_importance / fast_importance / lru silently receive zero attention signal there.
- UniqKacheLayer.__init__ calls super().__init__() which executes self.keys = None; on the reference LayerStorage this writes store._keys = None and wipes its live K/V buffer while metadata.num_tokens stays unchanged (NaN logits). FastKVCache / StreamingQuantKVCache have a plain _keys attribute and are unaffected. This harness uses _SafeUniqKacheLayer / _SafeUniqKacheHFCache (harness-local subclasses) that skip that setter, without modifying src/.
- RealHFModel uses attn_implementation='eager' and transient forward hooks to feed cache.note_attention immediately after each layer's cache update, so attention-based policies receive real probabilities without holding all 30 layers' attention tensors at once.
- Every forward defers cache enforcement so HF's causal mask size matches the exact key count appended during that pass; this avoids a mask/KV mismatch when evict_block > 0.
- Prefill is chunked to keep 2K-4K contexts within 4 GB VRAM; all arms use the same chunk size and the same pretrained model instance.
- FoveatedKVCache is available and included in this run.

Full provenance and raw samples: `C:\Users\shaik\UniqKache\experiments\results\real_model_combo_b8_ctx2048.json` (elapsed 366.6s).
