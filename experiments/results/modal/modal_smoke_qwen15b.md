# Modal competitive KV-cache benchmark (modal_smoke_qwen15b)

**Model:** `Qwen/Qwen2.5-1.5B-Instruct` revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` (1,543,714,304 params, torch.float16) · **GPU:** NVIDIA H100 80GB HBM3 (85.03 GB) · **Corpus:** Salesforce/wikitext/wikitext-2-raw-v1/test

**Budget target:** 256.0 MiB (9362 tok/layer fp16, 1024 B/tok/layer) · **Reps:** 2 interleaved · **Seed:** 0

| Method | ctx | B | Dec | TTFT (ms) | TPOT (ms) | p95 step | Payload (B) | Peak HBM (B) | B/tok | PPL | Needle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| full_cache_prod | 2048 | 1 | 32 | 157.23 | 34.82 | 41.14 | 59,637,760 | 15,841,879,040 | — | 14.2706 | 1.00 |
| foveated_fused_dense | 2048 | 1 | 32 | 208.92 | 33.22 | 34.40 | 59,637,760 | 8,747,948,032 | 1024.0 | 14.2718 | 1.00 |
| foveated_int8_dense | 2048 | 1 | 32 | 345.38 | 46.74 | 52.95 | 32,571,392 | 8,428,676,096 | 559.3 | 14.2730 | 1.00 |
| streamingllm | 2048 | 1 | 32 | 127.86 | 29.59 | 30.29 | 59,637,760 | 8,269,361,152 | 1024.0 | 14.2718 | 1.00 |
| h2o | 2048 | 1 | 32 | 202.97 | 30.79 | 31.78 | 59,637,760 | 7,993,550,848 | 1024.0 | 14.2718 | 1.00 |
| snapkv | 2048 | 1 | 32 | 217.54 | 31.35 | 31.82 | 59,637,760 | 7,993,550,848 | 1024.0 | 14.2718 | 1.00 |
| pyramidkv | 2048 | 1 | 32 | 221.28 | 31.52 | 32.33 | 59,637,760 | 8,108,104,192 | 1024.0 | 14.2718 | 1.00 |
| quest | 2048 | 1 | 32 | 242.46 | 35.64 | 36.93 | 59,637,760 | 8,177,003,008 | 1024.0 | 14.2718 | 1.00 |
| kivi_style_int8 | 2048 | 1 | 32 | 232.39 | 43.16 | 45.85 | 32,571,392 | 8,401,534,464 | 559.3 | 14.2730 | 1.00 |
| restkv | 2048 | 1 | 32 | 240.66 | 31.43 | 31.89 | 59,637,760 | 8,681,014,784 | 1024.0 | 14.2718 | 1.00 |
| vllm_style_fp8_kv | 2048 | 1 | 32 | 692.10 | 51.97 | 55.02 | 32,126,976 | 8,748,480,000 | 551.6 | 243.9951 | 0.00 |
| aatc_style_bits | 2048 | 1 | 32 | 3443.23 | 91.85 | 109.19 | 25,935,872 | 8,811,447,808 | 445.3 | 158.6817 | 0.00 |

## Method notes

- `full_cache_eager`: Native HF DynamicCache with attn_implementation='eager'; unbounded KV upper bound.
- `full_cache_prod`: Native HF DynamicCache with production SDPA/FlashAttention; unbounded KV upper bound.
- `foveated_fused_dense`: FoveatedKVCache compression='none', fused_dense=True, fused_attention=True, sieve_enabled=False; pyramid compaction + digest merging.
- `foveated_int8_dense`: FoveatedKVCache compression='int8', residual=32, quant_block_size=32, fused_dense=True; lossless occupancy, packed int8 cold blocks (not KIVI).
- `foveated_joint_block`: FoveatedKVCache with joint block-action allocator when available; guarded.
- `streamingllm`: StreamingLLM rule: 4 attention sinks + recent window (FastKVCache + sliding_window). No positional-shift re-indexing.
- `h2o`: H2O rule: cumulative post-softmax attention mass, top-k + sinks (FastKVCache + attention_based). Post-softmax head-averaged, no KV recompute.
- `snapkv`: SnapKV rule: at prefill end keep top-(budget-sinks) prompt KV by mean attention of last W=16 query rows plus 4 sinks; standard decode afterwards.
- `pyramidkv`: PyramidKV-style depth-weighted attention selection with equal resident count (HF shared causal mask prevents per-layer budget pyramids).
- `quest`: Quest-style decode page sieve (max(q·Kmax_b, q·Kmin_b)/sqrt(D)) via FoveatedKVCache sieve_mode='quest', merge_size=2, pyramid_gamma=0.
- `kivi_style_int8`: KIVI-style asymmetric residual int8 (StreamingQuantKVCache: per-channel key / per-token value scales, fp32 hot window). Mechanism reproduction in 8-bit, NOT published KIVI 2-bit.
- `restkv`: ReST-KV (ICLR 2026) rule-level reproduction: layer-wise output-reconstruction scoring (a_i * ||v_i - o||), EMA temporal smoothing and adaptive-window spatial smoothing, top-k + sinks.
- `vllm_style_fp8_kv`: vLLM-style FP8 E4M3FN blockwise KV quantization (per-block affine fp32 scales, fp16 residual hot window). Mechanism reproduction, not vLLM paged attention.
- `aatc_style_bits`: AATC-style attention-aware reverse-water-filling bit allocation at the published 5.82x bar (2.75 bits/element: 12.5% high-sensitivity channels at 8-bit, rest packed 2-bit + fp16 residual). Calibrated per-layer from real-text attention-output energy; omits offline KLT whitening.

Elapsed 157.1s.
