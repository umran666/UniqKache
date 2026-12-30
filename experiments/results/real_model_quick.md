# Real-model KV-cache benchmark (quick)

**Model:** `HuggingFaceTB/SmolLM2-135M-Instruct` (fp16, 134,515,008 params, revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`) · **GPU:** NVIDIA GeForce RTX 3050 Laptop GPU · **Corpus:** Salesforce/wikitext/wikitext-2-raw-v1/test · **Seed:** 0

**Objective:** quality-constrained performance on a pretrained LM: perplexity <= full_cache * 1.01, minimise median TPOT and live payload bytes · **Quality gate:** PPL <= 25.9908 x 1.01 = 26.2507

**Workload:** latency ctx=1024 tok, decode=12 tok, 5 interleaved reps; PPL 768 tok (chunk=32); needle ctx=2048 tok at depths [0.1, 0.9]; capacity=256, sinks=4, evict_block=16.

| Arm | Backend | Policy | Median TPOT (ms) | CV | Speedup vs full | Live payload (B) | Payload cut | PPL | ΔPPL | Needle acc | Gate |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| full_cache | reference | full_cache | 47.60 | 0.063 | 1.00x | 23,869,440 | 0.0% | 25.9908 | +0.00% | 1.00 | PASS |
| sliding_window | reference | sliding_window | 69.24 | 0.006 | 0.69x | 5,898,240 | 75.3% | 27.8991 | +7.34% | 0.00 | FAIL |
| attention_based | reference | attention_based | 73.94 | 0.034 | 0.64x | 5,898,240 | 75.3% | 32.4781 | +24.96% | 0.00 | FAIL |
| token_importance | reference | token_importance | 97.70 | 0.025 | 0.49x | 5,898,240 | 75.3% | 32.7492 | +26.00% | 0.00 | FAIL |
| fast_sliding_window | fast | sliding_window | 41.86 | 0.020 | 1.14x | 5,806,080 | 75.7% | 28.7109 | +10.47% | 0.00 | FAIL |
| fast_token_importance | fast | token_importance | 50.85 | 0.028 | 0.94x | 5,806,080 | 75.7% | 33.8163 | +30.11% | 0.00 | FAIL |
| fast_importance | fast | fast_importance | 50.00 | 0.013 | 0.95x | 5,806,080 | 75.7% | 34.6164 | +33.19% | 0.00 | FAIL |
| stream_quant_full | stream_quant | full_cache | 58.55 | 0.016 | 0.81x | 13,512,960 | 43.4% | 25.9886 | -0.01% | 1.00 | PASS |
| stream_quant_fast_importance | stream_quant | fast_importance | 65.62 | 0.027 | 0.73x | 3,801,600 | 84.1% | 34.5742 | +33.02% | 0.00 | FAIL |

## Raw interleaved TPOT samples (ms)

- `full_cache`: [53.01, 47.63, 47.6, 45.47, 44.26]
- `sliding_window`: [69.21, 69.24, 69.3, 70.21, 68.9]
- `attention_based`: [73.64, 72.79, 79.71, 73.94, 76.83]
- `token_importance`: [97.7, 97.45, 97.35, 100.95, 103.65]
- `fast_sliding_window`: [41.18, 41.86, 42.49, 41.43, 43.47]
- `fast_token_importance`: [49.48, 48.86, 52.83, 51.71, 50.85]
- `fast_importance`: [50.25, 48.86, 48.86, 50.0, 50.23]
- `stream_quant_full`: [59.97, 58.55, 57.28, 59.19, 57.81]
- `stream_quant_fast_importance`: [69.39, 64.46, 65.62, 67.13, 65.06]

## Needle-in-a-haystack detail

Full-cache needle accuracy: **1.00** — diagnostic

- `full_cache` depth=0.1 ctx=2048 hit=True generated=' access code for Vault 7 is 4-8-2-9.'
- `full_cache` depth=0.9 ctx=2048 hit=True generated=' access code for Vault 7 is 4-8-2-9.'
- `sliding_window` depth=0.1 ctx=2048 hit=False generated=' access code for Vault 7 is 123456789'
- `sliding_window` depth=0.9 ctx=2048 hit=False generated=' access code for Vault 7 is: 12345678'
- `attention_based` depth=0.1 ctx=2048 hit=False generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'
- `attention_based` depth=0.9 ctx=2048 hit=False generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'
- `token_importance` depth=0.1 ctx=2048 hit=False generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'
- `token_importance` depth=0.9 ctx=2048 hit=False generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'
- `fast_sliding_window` depth=0.1 ctx=2048 hit=False generated=' access code for Vault 7 is 123456789'
- `fast_sliding_window` depth=0.9 ctx=2048 hit=False generated=' access code for Vault 7 is: 12345678'
- `fast_token_importance` depth=0.1 ctx=2048 hit=False generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'
- `fast_token_importance` depth=0.9 ctx=2048 hit=False generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'
- `fast_importance` depth=0.1 ctx=2048 hit=False generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'
- `fast_importance` depth=0.9 ctx=2048 hit=False generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'
- `stream_quant_full` depth=0.1 ctx=2048 hit=True generated=' access code for Vault 7 is 4-8-2-9.'
- `stream_quant_full` depth=0.9 ctx=2048 hit=True generated=' access code for Vault 7 is 4-8-2-9.'
- `stream_quant_fast_importance` depth=0.1 ctx=2048 hit=False generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'
- `stream_quant_fast_importance` depth=0.9 ctx=2048 hit=False generated='TheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheTheThe'

## Compatibility notes

- src/uniqkache/models/hf_backend.py on transformers 5.10.4 returns no attention weights (sdpa ignores output_attentions and LlamaModel no longer collects all_attentions), so attention_based / token_importance / fast_importance / lru silently receive zero attention signal there.
- UniqKacheLayer.__init__ calls super().__init__() which executes self.keys = None; on the reference LayerStorage this writes store._keys = None and wipes its live K/V buffer while metadata.num_tokens stays unchanged (NaN logits). FastKVCache / StreamingQuantKVCache have a plain _keys attribute and are unaffected. This harness uses _SafeUniqKacheLayer / _SafeUniqKacheHFCache (harness-local subclasses) that skip that setter, without modifying src/.
- RealHFModel uses attn_implementation='eager' and transient forward hooks to feed cache.note_attention immediately after each layer's cache update, so attention-based policies receive real probabilities without holding all 30 layers' attention tensors at once.
- Every forward defers cache enforcement so HF's causal mask size matches the exact key count appended during that pass; this avoids a mask/KV mismatch when evict_block > 0.
- Prefill is chunked to keep 2K-4K contexts within 4 GB VRAM; all arms use the same chunk size and the same pretrained model instance.

Full provenance and raw samples: `C:\Users\shaik\UniqKache\experiments\results\real_model_quick.json` (elapsed 110.1s).
