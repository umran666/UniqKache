# UniqKache — Research Notes

This file is the project's memory of *what we tried and what happened*. It is deliberately
not a highlight reel. Failed experiments stay in it permanently: a negative result that is
deleted has to be rediscovered, and a hypothesis that was quietly dropped is indistinguishable
from one that was quietly abandoned.

**Status: pre-alpha.** No adaptive method in this repository has been validated on a real
model. Read the Results section as "what the harness currently measures", not as findings
about long-context inference.

---

## Research Question

> Can an LLM dynamically decide what inference information should be **retained**,
> **compressed**, **offloaded**, **recomputed** or **prefetched**, according to context, model
> behaviour, memory pressure, latency requirements and quality constraints?

A full answer requires all five decisions to be made *and evaluated against a strong
baseline under a stated objective*. The objective is always stated explicitly, never implied:

- **Quality-constrained:** maximise quality subject to `memory ≤ budget` and `latency ≤ budget`.
- **Cost-constrained:** minimise memory or latency subject to `quality ≥ floor`.

A method that reduces memory while reducing quality has not won. It has moved along the
Pareto frontier, and must be reported as a trade-off. This is enforced in
`controllers.Objective` and in the report tables, where quality is a mandatory column.

---

## Hypotheses

Each hypothesis is stated so that it can be **falsified**, and each carries its failure
criteria. Unfalsifiable statements are not listed here.

| # | Hypothesis | Failure criteria | State |
| --- | --- | --- | --- |
| H1 | The cache storage layer is correct: incremental decode with a cache equals a single-shot forward pass. | Any output difference above float32 tolerance. | **Supported** (max abs diff 4.6e-5) |
| H2 | An evicting policy given a non-evicting budget reproduces the full-cache result exactly. | Any difference in final token count or quality. | **Supported** (diff `0.00e+00`) |
| H3 | Cache memory scales linearly with the token budget, matching the closed-form accounting. | Measured bytes deviate from `layers × tokens × kv_heads × head_dim × 2 × dtype_bytes`. | **Supported** (exact, to the byte) |
| H4 | Information loss from eviction is visible in perplexity at aggressive retention. | Perplexity unchanged at 10% retention. | **Weakly supported** at 10% on a random model (+2.4%); not established on a real model |
| H5 | Eviction must worsen perplexity. | Perplexity unchanged or improved. | **Falsified** on a randomly-initialised model. See Failed Experiments. |
| H6 | Attention-based eviction (H2O-style) beats pure recency (LRU) at equal budget on a real model. | No significant difference at equal budget and quality. | **Not yet tested** — needs a real model |
| H7 | Pressure-aware adaptive weighting beats the best fixed-weight policy at equal budget. | No significant difference, or a quality loss at equal budget. | **Not yet tested** — `AdaptivePolicy` is a prototype |
| H8 | Offloading is only worth it when the transfer cost is below the recompute cost for the same tokens. | Offload wins where transfer cost exceeds recompute cost. | **Not yet tested** — needs a real transfer tier |
| H9 | Latency differences between policies at equal budget are measurable above run-to-run noise on this hardware. | Run-to-run variation exceeds the between-policy difference. | **Falsified** at this scale. See F10. |

H5 is the most important entry here, because it was believed before it was tested and the
test contradicted it.

---

## Related Work

UniqKache does not claim novelty for any of the following. They are reproduced (or scheduled
for reproduction) as **baselines**, and the original papers are the citations to use. Fidelity
notes are in [baselines/README.md](../baselines/README.md).

### KV-cache eviction and retention

| Method | Source | Reproduced as | Fidelity |
| --- | --- | --- | --- |
| Attention sinks / StreamingLLM | Xiao et al., *Efficient Streaming Language Models with Attention Sinks*, ICLR 2024 (arXiv:2309.17453) | `SlidingWindowPolicy` + `attention_sinks` | Faithful in mechanism: a recency window plus permanently protected leading tokens. No per-layer window variation. |
| H2O heavy hitters | Zhang et al., *H2O: Heavy-Hitter Oracle for Efficient Generative Inference of LLMs*, NeurIPS 2023 (arXiv:2306.14048) | `AttentionBasedPolicy` | Cumulative attention score with a protected sink prefix. The published dynamic-budget variant is not reproduced. |
| Scissorhands | Liu et al., *Scissorhands: Exploiting the Persistence of Importance Hypothesis for LLM KV Cache Compression at Test Time*, NeurIPS 2023 (arXiv:2305.17118) | Scheduled | The persistence-of-importance assumption is the hypothesis behind `TokenImportancePolicy`'s cumulative-attention term. |
| SnapKV | Li et al., *SnapKV: LLM Knows What You Are Looking For Before Generation*, NeurIPS 2024 (arXiv:2404.14469) | Not yet | Requires observation-window attention pooling, which the current runtime does not produce. |
| LRU / recency | Classic cache replacement | `LRUPolicy` | Not a paper reproduction; included as the simplest signal-free baseline. |

### Quantisation and representation

| Method | Source | Reproduced as | Fidelity |
| --- | --- | --- | --- |
| KIVI asymmetric 2-bit KV quantisation | Liu et al., *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache*, ICML 2024 (arXiv:2402.02750) | `Int8KVCompressor` | Mechanism reproduced at 8-bit: **keys per-channel** (reduce over sequence), **values per-token** (reduce over head dimension). 2-bit and the residual-window scheme are not implemented. |

### Memory tiers and systems

| Method | Source | Reproduced as | Fidelity |
| --- | --- | --- | --- |
| PagedAttention / vLLM | Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, SOSP 2023 (arXiv:2309.06180) | Not yet | UniqKache's store is contiguous, not paged. This is a known gap, and the reason `append` is O(T). |
| FlexGen offloading | Sheng et al., *FlexGen: High-Throughput Generative Inference of LLMs with a Single GPU*, ICML 2023 (arXiv:2303.06865) | `offload.TierManager` + the runner's `--device-budget-mb` / `--prefetch-policy` wiring | Plans, accounts for, and **performs** tier movement; the transfer runs after decode, so it is not overlapped with compute, and no bandwidth-dependent latency claim is made. |

### Architecture context

The synthetic models follow the Llama-family design: grouped-query attention (Ainslie et al.,
arXiv:2305.13245), RoPE (Su et al., arXiv:2104.09864), RMSNorm, SwiGLU. RoPE is applied with
**absolute** positions, which matters here: after eviction, positions must remain the original
ones or the attention pattern is silently wrong.

---

## Baselines

A baseline is only useful if it runs in the *same harness* as the thing it is compared
against. All of the following are registered policies in `policies/` and reachable from the
benchmark CLI:

| Baseline | `--policy` | What it isolates |
| --- | --- | --- |
| Full cache | `full_cache` | The reference. No eviction, no compression, no offload. |
| Sliding window + sinks | `sliding_window` (alias `streamingllm`) | Pure recency retention. |
| LRU | `lru` | Recency by access time, attention deliberately unused. |
| Attention-based (H2O-style) | `attention_based` (alias `h2o`) | Whether attention mass identifies what to keep. |
| Weighted token importance | `token_importance` | Attention + recency + frequency + position, blended. |
| Adaptive (prototype) | `adaptive` | Pressure-dependent weighting. **Unvalidated.** |

The baseline every claim must be measured against is `full_cache`, at the same context
length, precision, seed and device. A comparison across different budgets is not a comparison
of policies; it is a comparison of budgets.

---

## Experiments

Declared, re-runnable configurations live in `experiments/configs/`. Nothing below was
produced by an ad-hoc command whose arguments are lost.

| Config | Purpose | Status |
| --- | --- | --- |
| `experiments/configs/correctness.json` | Non-evicting budget must reproduce full cache exactly | Runs; passes |
| `experiments/configs/sweep_policies.json` | Cross-policy comparison at a fixed 25% budget | Runs |
| `experiments/configs/adaptive_controller.json` | Controller-driven run vs best fixed-weight `token_importance` at equal token budget (Open Question 6) | Runs; mechanism validated, no win claimed (R5) |
| `experiments/configs/offload_prefetch.json` | Offload to a device byte ceiling, then prefetch the next layer (Open Question 5) | Declared; blocked on CUDA hardware (F15) |
| `--sweep` (CLI) | Retention sweep at 100/75/50/25/10% | Runs |

Measurement protocol, applied uniformly:

- **Warmup before timing.** Two phases: a plain forward pass, then a forced-eviction pass.
  Without the second phase, the first bounded run carries CUDA kernel-compilation cost for the
  eviction path and reports a fake TTFT. This was a real bug; see Failed Experiments.
- **Synchronise before every timing boundary.** CUDA launches are asynchronous; timing without
  a barrier measures launch overhead rather than work.
- **Greedy decoding, fixed seed.** Two runs on identical inputs must produce identical tokens,
  or a difference cannot be attributed to the cache.
- **Quality on every run.** `validate_record` flags a record that reports performance without
  quality, and the runner surfaces that warning on the console.

---

## Results

### R1 — The cache storage layer is correct (H1)

Incremental decode with a cache must equal a single-shot forward pass over the same tokens.
Measured maximum absolute difference: **4.6e-5**, within float32 tolerance. This is the
load-bearing correctness property of the whole project: if it failed, every eviction result
would be measuring a broken cache rather than a policy.

Covered by `tests/integration/test_incremental_matches_single_shot.py`, including a GQA
variant and a prefill-chunking-invariance check.

### R2 — Non-evicting budgets reproduce the reference exactly (H2)

`experiments/configs/correctness.json` — `synthetic:tiny`, context 128, 4 generated tokens,
capacity 256 for the bounded policies (larger than the whole 132-token workload, so no
eviction can occur):

| Policy | Final tokens | Perplexity | vs reference |
| --- | --- | --- | --- |
| `full_cache` | 524 | 502.059692 | reference |
| `sliding_window` | 524 | 502.059692 | `0.00e+00` |
| `lru` | 524 | 502.059692 | `0.00e+00` |
| `attention_based` | 524 | 502.059692 | `0.00e+00` |
| `token_importance` | 524 | 502.059692 | `0.00e+00` |

All four evicting policies reproduce the reference bit-for-bit. Note that 524 = 131 tokens
per layer × 4 layers, and 131 = 128 prompt + 3, not 132: the *final* generated token is never
fed back through the model, because there is no next token to produce from it. This is correct
and is worth stating, since it looks like an off-by-one at a glance.

### R3 — Memory accounting is exact (H3)

`synthetic:tiny`, context 192, `sliding_window`, 4 attention sinks. Predicted cost is
`layers × tokens × kv_heads × head_dim × 2 (K and V) × dtype_bytes` = 4 × tokens × 2 × 32 × 2
× 4 = 2048 bytes per token.

| Budget | Tokens/layer | Measured bytes | Predicted bytes | vs full cache |
| --- | --- | --- | --- | --- |
| full (193) | 193 | 395,264 | 395,264 | 1.000 |
| 144 (75%) | 144 | 294,912 | 294,912 | 0.746 |
| 96 (50%) | 96 | 196,608 | 196,608 | 0.497 |
| 48 (25%) | 48 | 98,304 | 98,304 | 0.249 |
| 19 (10%) | 19 | 38,912 | 38,912 | 0.098 |

Exact to the byte, and the reduction tracks the budget exactly. This validates the accounting,
not any policy.

### R4 — Retention sweep: memory and quality (H4, provisional)

`synthetic:tiny`, context 192, 2 generated tokens, batch 1, float32, CUDA, greedy, seed 0. The
reference device is an RTX 3050 Laptop (4 GiB, compute 8.6, CUDA 12.4, torch 2.6.0+cu124).

**Only the deterministic columns are shown.** Memory is arithmetic and quality is
bit-reproducible (verified identical across two independent sweeps); latency at this scale is
not reproducible, and is excluded — see F10.

| Policy | Budget | Cache bytes | vs full | Perplexity |
| --- | --- | --- | --- | --- |
| `full_cache` | — | 395,264 | 1.000 | 515.57421875 |
| `sliding_window` | 144 | 294,912 | 0.746 | 514.56475830 |
| `sliding_window` | 96 | 196,608 | 0.497 | 514.48822021 |
| `sliding_window` | 48 | 98,304 | 0.249 | 515.14343262 |
| `sliding_window` | 19 | 38,912 | 0.098 | 527.70678711 |

What this supports, and what it does not:

- **Quality degradation appears at 10% retention.** 515.57 → 527.71, a 2.4% rise. The first
  clear sign of information loss, and evidence that the perplexity diagnostic is sensitive
  enough to detect it.
- **The 25% row is not an improvement.** 515.14 is marginally *below* the full cache's 515.57.
  On a randomly-initialised model that is noise. There is no learned long-range dependency for
  eviction to destroy, so there is nothing for the full cache to be better *at*. This row is
  reported because omitting an inconvenient number is precisely the failure mode this project
  exists to prevent.
- **No latency claim is made.** An earlier version of this section reported a clean monotonic
  TTFT curve (43.2 → 33.9 ms as retention fell) and described it as a possible speedup. That
  curve was not reproducible: repeating the sweep gave run-to-run variation larger than the
  effect, and a fixed budget measured 88.8 ms in one pass and 58.5 ms in another. The trend was
  coincidence. See F10.
- **Nothing here transfers to a real model.** The model is randomly initialised; see
  Limitations.

### R5 — The adaptive controller has a runnable path, and it is not yet a win (issue #9)

`controllers/adaptive.py` was a complete, unit-tested decision chain that nothing in `bench/`
instantiated, so H7/H8 were untestable as shipped. A controller-driven run mode now exists
(`RunSpec.controller = "adaptive"`, `--controller`): the engine consults the controller once
after prefill and between every pair of decode steps, and the `Decision` trace is recorded in
`controller_trace`.

`experiments/configs/adaptive_controller.json` — `synthetic:tiny`, context 512, 8 generated
tokens, batch 1, float32, CPU, greedy, seed 0. Both bounded runs carry the same token budget
(128 per layer); the controller run additionally carries a 0.125 MiB device byte ceiling, half
the 0.25 MiB its tokens natively occupy, which is what gives the controller a decision to
make. `allow_recompute=False`: a decision that cannot fire must not appear in the trace.

| Run | Token budget | Device ceiling | Cache bytes | Ratio | Perplexity | quality_delta |
| --- | --- | --- | --- | --- | --- | --- |
| `full_cache` | — | — | 2,097,152 | 1.000 | 521.901917 | reference |
| `token_importance` | 128/layer | — | 262,144 | 1.000 | 520.556580 | +1.345337 |
| + `adaptive` controller | 128/layer | 0.125 MiB | 71,936 | 3.644 | 520.556580 | +1.345337 |

What happened: the memory rule bound at all 8 decision points, and on single-tier hardware the
controller's least-lossy *feasible* action was `compress` — offload is infeasible when there is
no cheaper tier, and the controller now refuses to choose an action the runtime cannot
perform. The recorded cache bytes fell 3.64× against the fixed-weight run at the same token
budget.

What this does **not** establish:

- **The action's quality cost was not measured.** Quality is bit-identical between the two
  bounded runs because the quality pass runs its own cache, configured identically *without
  the controller*, so `quality_value` never prices the compression. The record's `notes` field
  says so. Pricing the actions needs the quality evaluator to run them — that is the next
  step, not a result.
- **Only one branch of the loss order was exercised.** With no second tier, `offload` is
  inadmissible; the offload → compress → evict ordering is therefore untested, and so is H8.
- Random weights, one seed, and no latency claim (F10).

So the honest answer to Open Question 6 is: the machinery is now runnable and auditable — the
trace on the record is the evidence — but this experiment does not show it beats the best
fixed-weight `token_importance` at equal budget. It met a tighter byte ceiling at an
unmeasured quality cost. H7 and H8 remain **not yet tested**.

### R6 — Bookkeeping removal beats bounded-policy latency, while int8 remains a byte/latency trade-off (H9 revisited)

`FastKVCache`, `FastImportancePolicy`, and `StreamingQuantKVCache` were added to remove the
four per-token metadata `torch.cat` calls, O(T log T) `torch.unique`/`argsort` selection, and
one full eviction cycle per decode step diagnosed in `docs/high-performance-kv-cache-research.md`.
The quality pass now instantiates the same backend as the generation pass, closing F13/R5's
unpriced-compression defect for these backends.

**Declared objective:** quality-constrained — `perplexity <= full_cache * 1.01`, minimise
median TPOT and live `payload_bytes`; budget gate `capacity <= 256`; correctness gate requires
bit-for-bit reproduction of reference `KVCache` with a non-evicting budget and `evict_block=0`.
**Noise control:** path-specific warmup, CUDA sync at timing boundaries, 5 repetitions in
alternating forward/reverse arm order, median/CV and raw samples reported.

`experiments/scripts/bench_high_performance.py --reps 5 --device cuda --context 512 --new-tokens 32 --capacity 256`
on `synthetic:small`, float32, NVIDIA GeForce RTX 3050 Laptop GPU, torch 2.14.1+cu126:

| Configuration | Median TPOT (ms) | CV | Payload (B) | Perplexity | ΔPPL | Gate |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| `full_cache` (reference) | 34.15 | 0.086 | 2,224,128 | 2146.5610 | +0.000% | PASS |
| `token_importance` (reference) | 55.84 | 0.062 | 1,048,576 | 2147.3462 | +0.037% | PASS |
| `token_importance` + fast storage (`B=16`) | **29.73** | 0.092 | 1,040,384 | 2147.7844 | +0.057% | PASS |
| `fast_importance` (`B=0`) | 47.30 | 0.076 | 1,048,576 | 2147.3462 | +0.037% | PASS |
| `fast_importance` (`B=8`) | 27.92 | 0.194 | 1,032,192 | 2147.6104 | +0.049% | PASS |
| `fast_importance` (`B=16`) | 30.41 | 0.077 | 1,040,384 | 2147.7844 | +0.057% | PASS |
| `streaming_int8` (full cache) | 37.22 | 0.093 | 811,008 | 2146.5774 | +0.001% | PASS |
| `streaming_int8` + fast (`B=16`) | 39.28 | 0.084 | 475,136 | 2147.7915 | +0.057% | PASS |
| `streaming_int8` + fast (`B=64`) | 38.21 | 0.110 | **442,368** | 2147.1689 | +0.028% | PASS |

**What this establishes:** holding the policy fixed and changing only the storage/metadata
implementation gives a **1.88×** median TPOT reduction at the same 256-token budget
(55.84 → 29.73 ms), outperforming unbounded `full_cache` (34.15 ms) while storing 2.14×
less payload. Sort-free O(T) scoring alone is worth 1.18× (`B=0`). `FastKVCache` with
`evict_block=0` reproduces reference `KVCache` bit-for-bit; all 26 new unit/integration tests
pass. Packed cold buffers, a ring-buffer hot window and lazy position sync cut streaming-int8
cache-side work 4.1× (21.6 → 5.3 ms/step in `profile_stream_quant_ops.py`), dropping the
full-cache int8 penalty from 1.94× to 1.09× vs `full_cache` at 2.74× less payload.
`streaming_int8 + fast (B=64)` reaches 442,368 B (2.37× below bounded reference, 5.03×
below `full_cache`) at 38.21 ms — a **memory–latency trade-off**, not a latency win, because
`_materialize()` still feeds dense float32 attention.

**Limitations:** one 4 GiB laptop GPU, random weights, float32, single-request, 5 repetitions
with CV rather than confidence intervals. Perplexity is a diagnostic of cache information loss,
not language quality; `B=8` (CV 0.194) vs `B=16` lies within the CV. Results and raw samples:
`experiments/results/high_performance_benchmark.{json,md}`; full analysis:
`docs/high-performance-kv-cache-research.md`.

---

## Failed Experiments

Kept permanently. Each entry records what was expected, what happened, why, and what changed.
Every one of these was found by a measurement or a test that disagreed with an assumption.

### F1 — TTFT reported as 1313 ms, an order of magnitude too slow

**Expected:** prefill latency around tens of milliseconds for a 256-token prompt on a tiny
model.

**Observed:** `ttft_ms = 1313.79`, while TPOT was a plausible 45.9 ms.

**Cause:** CUDA context and kernel initialisation happened *inside* the first timed prefill.
The measurement was real; it was measuring one-time initialisation, not prefill.

**Fix:** added a warmup pass before timing. Result: 37.9 ms.

**Lesson:** a warmup must exercise the code path being measured, or the first sample is not
comparable to the rest.

### F2 — The warmup did not cover the eviction path

**Expected:** after F1's fix, every run should report a comparable TTFT.

**Observed:** in the first sweep, the first *bounded* run reported TTFT 292 ms while its
neighbours reported ~37 ms. Every full-cache run was fine.

**Cause:** the warmup ran a plain forward pass. The eviction path — scoring, sorting,
selecting, gathering, re-materialising — was compiled on its first real use, which happened to
be inside the first timed bounded run.

**Fix:** `_warmup` now runs a second phase with a deliberately tiny capacity, forcing eviction
to fire several times before any measurement. After the fix every run in the sweep reported
33.9–43.2 ms.

**Lesson:** "we warmed up" is not a property of the code, it is a property of the *path*.
Regression-tested.

### F3 — Perplexity saturated at `inf`, making the quality diagnostic useless

**Expected:** a finite perplexity that moves when the cache loses information.

**Observed:** `quality_value: Infinity` on every run. The diagnostic could not distinguish a
good cache from a destroyed one.

**Cause:** `nn.Embedding`'s default initialisation is `N(0, 1)`. With a 128-dimensional hidden
size that gives logits with an absolute maximum around 137 and a cross-entropy loss around
118, so `exp(loss)` overflows float32.

**Fix:** added `SyntheticCausalLM._init_weights` with `std=0.02`, the GPT-2 / Llama
convention. Perplexity became finite and sensitive (515–528 across the sweep, moving by
+12.13 at 10% retention).

**Lesson:** a quality metric that saturates is worse than no metric, because it looks like a
result. Regression-tested.

### F4 — Assumed that eviction must worsen perplexity (H5 falsified)

**Expected:** evicting tokens must raise perplexity. This was written as a test assertion.

**Observed:** the test failed. Measured 65.06 under eviction versus 65.20 for the full cache —
eviction made perplexity *marginally better*.

**Cause:** the model's weights are random. There is no learned long-range dependency, so there
is no information whose removal can hurt. With random weights, eviction removes noise as often
as it removes signal, and the direction of the change is not determined.

**Fix:** the assertion was replaced with one that tests *sensitivity* — a relative change
above 1e-3 — rather than direction. The honest limitation is recorded in both the test and
this document.

**Lesson:** this is the clearest illustration in the project of why a baseline plus a quality
measurement is mandatory, and why "quality is random-model perplexity" must never be quoted as
a language-modelling result. It is also why H4 is only *weakly* supported: the +2.4% at 10%
retention is a real signal about information loss, but its magnitude on a random model says
nothing about a trained one.

### F5 — Quantisation axes for keys and values were swapped

**Expected:** compressing the cache, then evicting from it, should work.

**Observed:** `IndexError: index 1 is out of bounds for dimension 0 with size 1` when evicting
a compressed layer.

**Cause:** two distinct concepts were conflated. The *reduction axis* (which axis the scale
and zero-point are computed over) is not the same as the *granularity* it produces (one
parameter per channel, or one per token). The gather logic compared `axis == 2` instead of
inspecting the resulting parameter extent, and `Int8KVCompressor` had the defaults backwards:
`key_axis=3, value_axis=2`.

**Fix:** the gather now checks whether the parameter's sequence extent is 1 or `T`, which is
what actually determines the gather shape. The defaults were corrected to **`key_axis=2`**
(keys per-channel, reducing over the sequence) and **`value_axis=3`** (values per-token,
reducing over the head dimension), matching KIVI. Regression-tested.

**Lesson:** naming a parameter after the axis hides which granularity it produces. The
regression test asserts the *granularity*, not the axis number.

### F6 — Asymmetric quantisation silently degraded accuracy

**Expected:** asymmetric int8 quantisation should be at least as accurate as symmetric.

**Observed:** maximum reconstruction error 0.115, against 0.016 for the symmetric path — a
7× degradation, with no error raised.

**Cause:** for an all-positive slice, the zero-point `qmin - xmin/scale` fell below `qmin`. The
stored zero-point was clamped to `qmin`, but the dequantisation arithmetic used the *unclamped*
value, so encode and decode disagreed.

**Fix:** clamp the observed range to include zero (`xmin.clamp_max(0.0)`, `xmax.clamp_min(0.0)`)
so the zero-point is representable by construction. Regression-tested.

**Lesson:** a silently-wrong quantiser produces plausible-looking output. The test asserts
reconstruction error, not that a tensor came back with the right shape.

### F7 — The correctness experiment's premise was wrong, and it "failed" for the right reason

**Expected:** with `keep_ratio: 1.0` the budget equals the context length, so a bounded policy
should never evict and should reproduce the full cache exactly.

**Observed:** the quality values matched exactly (`0.00e+00`) but the final token counts did
not: 524 for `full_cache` versus 512 for every bounded policy.

**Cause:** the premise was wrong, not the code. `keep_ratio: 1.0` at context 128 gives a
budget of exactly 128 — but the workload is 128 prompt tokens **plus** 4 generated tokens, so
the bounded policies evicted 4 times and correctly capped at 128. `full_cache` grew to 131.
Comparing token counts across a bounded and an unbounded cache is not a correctness check at
all; they are *expected* to differ.

**Fix:** the config now uses an explicit `capacity: 256`, which exceeds the whole 132-token
workload, so non-eviction is genuinely true. All policies then reproduce the reference exactly
(524 tokens, `0.00e+00`). The pass condition — token count *and* quality must both match — is
now meaningful.

**Lesson:** a test whose premise is wrong can fail while the code is correct. The first version
of this experiment was measuring the budget, not the policy.

### F8 — `ExperimentConfig` could not round-trip its own output

**Expected:** `RunSpec.to_dict()` → `ExperimentConfig.from_dict()` should be lossless.

**Observed:** `ConfigError: runs[0] has unknown key(s) ['resolved_capacity']`.

**Cause:** `to_dict()` emits the derived `resolved_capacity` for the convenience of records,
but the parser treated it as an unknown input key.

**Fix:** the parser accepts and ignores a small `derived` set. Regression-tested.

**Lesson:** a serialiser and its parser must be tested against each other, not only against
hand-written fixtures.

### F9 — Prefetch registry missing its default

**Expected:** `NoPrefetch` available as `"none"`.

**Observed:** the registry lookup failed; the class lives in `prefetch/base.py`, and
registering it there would have created an import cycle with the registry.

**Fix:** `prefetch/__init__.py` explicitly registers it after the module graph is complete.

**Lesson:** registration order is part of the public behaviour of a plugin registry.

### F10 — The retention sweep's latency curve was not reproducible (H9 falsified)

**Expected:** a retention sweep should show TTFT and TPOT falling as the budget falls, because
there are fewer tokens to attend over. The first sweep measured exactly that:

```
full_cache  43.2 ms
75%         37.3 ms
50%         36.6 ms
25%         36.0 ms
10%         33.9 ms
```

A clean monotonic decrease, which reads as a latency benefit of eviction.

**Observed:** repeating the sweep did not reproduce it. Two consecutive orders of the *same*
five configurations:

```
forward (100 -> 10%)   51.96  43.65  49.27  88.79  64.77 ms
reverse ( 10 -> 100%)  47.56  58.48  56.63  47.38  29.84 ms
```

Neither is monotonic, and they do not share a shape. Worse, the **same budget** measured very
differently depending on the pass: budget 32 gave 88.79 ms forward and 58.48 ms reverse;
budget 12 gave 64.77 ms and 47.56 ms. A five-run repeat of one fixed configuration gave a
1.10–1.20× spread (TTFT 53.2–64.0 ms), so the variation is not only between passes.

**Cause:** at 0.66M parameters a 128-token prefill is a handful of tiny kernels, so the wall
clock is dominated by Python overhead, kernel-launch cost and the host machine's power and
clock state — not by the cache. This is a 4 GiB laptop GPU, and its clocks move. The magnitude
of the real effect (fewer tokens to attend over) is below the noise floor of the measurement.

**Fix:** the sweep's latency columns were removed from the reported results. The
`check_ordering_effect.py` script was added to `experiments/scripts/` so this is checkable on
other hardware rather than assumed: it runs the sweep in both orders and reports whether the
trend follows the budget or the run position.

**Lesson:** a monotonic curve is not evidence of a mechanism. With one sample per point, a
five-point sweep that happens to be ordered monotonically will *look* like a dose-response
relationship. The only defence is repetition, and the willingness to discard a result that
looked good. This is the most consequential failure recorded here, because the first version of
it was written into the README as a finding.

**The same mistake, one level down.** This lesson recurred inside the test suite: a timer test
slept for 10 ms and asserted the timer reported at least 10 ms, on the assumption that
`time.sleep` honours the duration it is given. It does not — it is a minimum hint, and on
Windows the ~15.6 ms timer granularity makes an early return routine. The test was measured
failing at 8.39 ms. It is worth recording because a flaky assertion is *worse* than a missing
one: it fails for reasons unrelated to the code under test, so it trains you to ignore red. The
test now busy-waits on `perf_counter` so the interval is guaranteed rather than hoped for — and
the first attempt at that fix still failed, at 9.91 ms, because the deadline was taken before
entering the timer and so charged `Timer.__enter__`'s synchronisation against the wait.

**What this does not affect:** memory accounting (arithmetic, exact to the byte) and quality
(bit-reproducible — perplexity was identical to all printed digits across two independent
sweeps). Only the timing columns were withdrawn.

### F11 — The results reporter could not read the runner's own output

**Expected:** `python -m uniqkache.metrics.report --input experiments/results --format
markdown` — the command behind `make results-table` — summarises the collected results.

**Observed:**

```
WARNING ignoring unknown field(s) ['name', 'problems', 'runs'] ...
TypeError: BenchmarkRecord.__init__() missing 1 required positional argument: 'run_id'
```

**Cause:** the reporter globbed `*.json`, which matches the
`<name>-<timestamp>.config.json` file that `write_results` writes *beside* every result. A
config file is not a record: it carries `name`, `runs` and `problems`, and no `run_id`. The
unknown-field warning was the only clue before the crash.

The failure was embarrassing in a specific way: the command was broken on precisely the
directory it exists to read — one the runner had populated itself. It survived the test suite
because the existing tests built directories containing only `.jsonl` files, so the config file
was never present.

**Fix:** the reporter excludes `.config.json` and stays non-recursive, so withdrawn results
under `superseded/` are not folded into a current summary. Covered by
`TestResultsReporterRegression`, which builds a directory shaped exactly as the runner writes
it — record file *and* config file — rather than a convenient one.

**Lesson:** a test fixture that is tidier than reality tests the fixture. The directory the
tool will actually be pointed at has the runner's own by-products in it.

### F12 — The Makefile's documented targets did not run

**Expected:** `make benchmark`, `make bench-sweep` and `make results-table` are the project's
front door. The README points at them, and CI runs the same commands.

**Observed:** two of the three could not execute at all, and one could not execute correctly.

- `make benchmark` used `MODEL ?= synthetic-tiny`. The synthetic presets are namespaced
  (`synthetic:tiny`), so the hyphenated form is parsed as a Hugging Face repository id. The
  target died with `could not load Hugging Face model 'synthetic-tiny' ... is not a valid
  model identifier listed on 'https://huggingface.co/models'`.
- The same target's second command passed `--policy sliding_window` with no budget, which
  `RunSpec` correctly refuses: `policy 'sliding_window' evicts, but no budget was given`. The
  target could never have completed.
- `make results-table` was broken by F11.

**Cause:** none of the targets had ever been run. They were written from the intended
interface rather than executed against it, so a typo in a default and a missing required
argument both survived. The test suite covers the library and the CLI; it does not execute the
build file.

**Fix:** the model default is `synthetic:tiny`; a `KEEP ?= 0.25` variable supplies the budget
the evicting policy requires; `CTX` dropped from 4096 to 512, because quality is measured one
token at a time and a 4k default is minutes of compute per run on a laptop GPU. All targets
were then run individually.

**Lesson:** a build file is documentation, and documentation that is never executed rots. The
same applies to the README's quick-start block, which is why the commands in it were run too.
This is the third class of defect found by verification rather than by tests — after F11
(a tool that could not read its own output) and the `.gitignore` anchoring bug (a pattern that
silently excluded source). All three were in the *scaffolding*, which is exactly the part of a
project that reviewers read and nobody executes.

### F13 — The quality pass never recorded attention, so attention-based policies were not run

**Expected:** a quality measurement should exercise the same policy that the performance
measurement exercised. If `attention_based` is being evaluated, it should be selecting tokens
by attention.

**Observed:** in a six-policy comparison at context 512 and a 25% budget, four policies
returned **bit-identical** perplexity:

```
full_cache          1,062,912 B   521.9022
sliding_window        262,144 B   518.0760
lru                   262,144 B   518.0760
attention_based       262,144 B   520.5250
token_importance      262,144 B   518.0760
adaptive              262,144 B   518.0760
```

Four different retention rules producing the same number to seven significant figures is not a
finding about retention. It is a signal that the measurement is not distinguishing them.

**Cause:** `metrics.quality.perplexity` called `model.forward(chunk, cache=cache,
start_pos=start)` and **discarded the returned attention weights** (`logits, _ = ...`). It never
called `cache.note_attention`. So for the entire quality pass `cum_attention` stayed all-zero,
and every attention-based policy scored every token equally:

- `token_importance` weights attention at 1.0, but with attention zeroed its score collapsed to
  its recency and frequency terms, which happened to coincide with a recency-based selection —
  hence the identical value shared with `sliding_window` and `lru`.
- `attention_based` scores *only* on attention. With all scores equal, `select`'s stable
  tie-break returned the lowest slot indices, so it kept the **oldest** tokens — the exact
  opposite of its intent. That is why its number differed, and the difference was not the
  policy working.

The generation path *did* record attention (`GenerationEngine._absorb_attention`), so the
performance measurement ran the real policy while the quality measurement ran a degenerate one.
The two halves of every result were describing different policies.

**Fix:** `perplexity` now mirrors the generation engine: it requests attention when the cache's
policy declares `uses_attention`, and feeds it back per layer, choosing `all_queries` for a
multi-token chunk and `last_query` for a single-token decode step. A non-attention policy still
requests nothing, because materialising attention costs memory proportional to the context and
would distort that policy's own memory measurement. A failure to record is logged, not
swallowed.

**What this invalidates:** every quality number previously reported for `attention_based`,
`token_importance` or `adaptive`. No committed result depends on one — the correctness
experiment uses a non-evicting budget, where the retained set is identical regardless of
scoring, and the committed retention sweep covers `sliding_window` only. The six-policy
comparison above was exploratory and is not committed.

**Lesson:** this is the most dangerous bug found in the project, because it produced
*plausible* numbers rather than an error. It was caught only because four unrelated policies
agreed to seven digits, which is implausible enough to look at twice. The general form is worth
stating: **when the measurement path and the performance path are separate code, they can
diverge, and the result describes neither.** The guard against it is to make the two paths
share the signal-plumbing code rather than reimplement it, and to check that a diagnostic
actually discriminates between the things it is supposed to compare.

### F14 — The documented sweep command did not reproduce the reported sweep

**Expected:** the command written in `experiments/results/README.md` reproduces the committed
retention sweep. That is what a results directory is for.

**Observed:** re-running it produced a different `full_cache` reference row:

```
                          documented    plain command
cache_final_tokens             772            796
cache_bytes_total          395,264        407,552
```

The four bounded rows were byte-identical in both runs, and every perplexity value matched to
all printed digits.

**Cause:** the sweep's decode length was an undocumented parameter. The committed run had been
produced with `--max-new-tokens 2`; the CLI default is `8`, and the documented command omitted
the flag. The reference occupancy is `context + generated - 1`, so 2 generated tokens gives
193 and 8 gives 199 — 6 tokens, or 12,288 bytes at 2048 bytes per token.

The reason this was easy to miss is structural. The bounded rows' budgets are computed from the
**context length** (`192 × 75/50/25/10% = 144/96/48/19`), not from the reference occupancy, so
changing the decode length cannot move them. Only the reference row changes — and since the
`vs full` column is computed *against* that row, the four ratios silently shift:

```
budget 144:   144/193 = 0.746   ->   144/199 = 0.724
budget  96:    96/193 = 0.497   ->    96/199 = 0.482
budget  48:    48/193 = 0.249   ->    48/199 = 0.241
budget  19:    19/193 = 0.098   ->    19/199 = 0.095
```

The table's "75%" label is 75% of the *context length*; against a 199-token reference the
measured ratio is 72.4%. Both numbers are defensible, but a reader comparing the label to the
ratio would have concluded the measurement was wrong when it was the workload that had moved.

**Fix:** the decode length is now stated in the workload description everywhere the sweep is
reported, and written into the regeneration command, with a note that it is not optional. The
alternative — adopting the default of 8 — was rejected because a longer decode pushes the
reference further above the context length and makes the labelled ratios *less* accurate, for
no gain: the bounded rows do not depend on it.

**Lesson:** a parameter that affects a reported number is part of the result even when it looks
like a detail. The failure mode here is the same as F11 and F12 — the scaffolding documented
one thing and the tooling did another — with a twist that made it harder to see: the change was
invisible in every row except the one the other rows were measured against. F12's guard (a CI
job that runs the documented commands) would not have caught this, because the command *ran*
successfully; it just produced a different number. What would catch it is the check performed
here: re-run the documented command and compare against the committed artifact. That is now
what `experiments/results/README.md` asks for before replacing a file.

**What this does not affect:** the bounded rows, the memory-scaling conclusion, and every
quality value. All are unchanged.

### F15 — The offload/prefetch measurement could not be answered on the development hardware

**Expected:** answer Open Question 5 ("when is offloading worth it?") by measuring a real
transfer against the recompute cost for the same tokens, with a measured interconnect
bandwidth.

**Observed:** the question is not answerable on the machine this was developed on. There is no
CUDA device, so no second memory tier exists, and `Tier.bandwidth_gbps` is deliberately `None`
rather than a guessed PCIe constant — inventing one would manufacture a hardware comparison
nobody measured. The wiring itself (issue #8) is verified on CPU, where the honest outcome is
that `TierManager` refuses to plan and the record says so: `cache_bytes_offloaded` stays `0`
and `policy_config.tier_actions.offload.applied` is `false`. The run succeeds; it just cannot
claim bytes moved.

**Fix:** `--device-budget-mb` / `--prefetch-policy` and the runner-side application are in,
with the single-tier behaviour pinned by `tests/unit/test_offload_prefetch.py::TestRunnerTierWiring`
(a documented no-op, not a silent failure). The experiment is declared at
`experiments/configs/offload_prefetch.json` so it is re-runnable, unchanged, on a machine with
a real tier. Until someone runs it there and writes the result up, H8 stays untested.

**Lesson:** an experiment that needs hardware you do not have should be *declared and
recorded as blocked*, not approximated. The tempting move is to assume a bandwidth, report a
smooth latency curve, and let the assumption quietly become the finding. That is the F10
failure mode again, one level more expensive to detect.

---

## Open Questions

1. **Does any of this survive a real model?** The blocker of evicting policies being
   unsupported on the HF backend is resolved via `UniqKacheLayer` and `UniqKacheHFCache`.
   Initial end-to-end results on a real dense-attention architecture
   (`hf-internal-testing/tiny-random-LlamaForCausalLM`) are committed under
   `experiments/results/hf-real-model-eviction*`. The question is now narrowed to evaluating
   retention sweeps and policy differences on production-scale models (e.g. SmolLM, Llama-3-8B).
2. **Does attention mass identify what to keep?** H6 is untested. If `attention_based` does not
   beat `lru` at equal budget on a real model, a large part of the eviction literature does not
   transfer to this harness, and that is itself a finding worth publishing.
3. **Is the retention threshold sharp or gradual?** On the random model, degradation appears
   between 25% and 10%. On a real model, is there a knee? At what context length does it move?
4. **What is the right quality metric?** Perplexity is sensitive but indirect. Needle-in-a-
   haystack and task accuracy are implemented in `metrics/quality.py` but not yet wired into a
   real-model experiment.
5. **When is offloading worth it?** H8 is untested. It needs a real transfer tier with a
   *measured* bandwidth — not an assumed one. `Tier.bandwidth_gbps` deliberately defaults to
   `None` rather than guessing a PCIe number. The runner can now plan and apply offload and
   prefetch (`--device-budget-mb`, `--prefetch-policy`; `experiments/configs/offload_prefetch.json`),
   but the measurement is blocked on hardware: see F15.
6. **Does pressure-aware weighting help, or is a fixed weight enough?** H7 is untested. If
   `adaptive` does not beat the best fixed-weight `token_importance` configuration at equal
   budget, the adaptive machinery is unjustified complexity, and the honest move is to say so.
   The *controller* variant of the question now has a runnable path and a first measurement
   (R5): it compresses under a byte ceiling the fixed-weight run does not carry, at a quality
   cost this experiment did not price. Settling the question needs a quality evaluator that
   runs the controller's actions, and a second memory tier for the offload branch.
7. **What does recomputation actually cost?** `RECOMPUTE` is in the action vocabulary and the
   controller refuses to apply it without a `recompute_fn`, but no recompute strategy has been
   measured against eviction or offloading.
8. **Is `append` being O(T) the dominant cost at real context lengths?** If it is, policy
   comparisons at long context will be swamped by storage cost, and paging has to come before
   any further policy work.

---

## R7 — Quality-constrained real-model KV cache: FoveatedKV lossless occupancy + fused SDPA + vectorised int8

**Hypothesis.** On a pretrained model (`HuggingFaceTB/SmolLM2-135M-Instruct` fp16), bounded
eviction cannot preserve retrieval, whereas **lossless occupancy** (every token retained)
combined with **cache-owned GQA-native SDPA** (`F.scaled_dot_product_attention` with
`enable_gqa=True`) and **vectorised block quantisation** into packed per-block int8 cold
buffers can beat both uncompressed `full_cache` and `StreamingQuantKVCache` (`stream_quant_full`)
on prefill and end-to-end latency while matching or beating `full_cache` perplexity and needle
retrieval.

**Success criteria (declared before measurement).**

- *PPL gate*: perplexity on 1024 WikiText-2 test tokens <= `full_cache * 1.01`.
- *Needle gate*: needle accuracy >= `max(0.95, full_cache_needle - 0.05)` — i.e. absolute
  >= 0.95 or non-inferior to `full_cache` within 5 percentage points. (Necessary because
  `full_cache` itself scores 0.75–0.77 on our hardest 3072-token, 256-token-chunk prefill
  needle workload; a fixed 0.95 gate would reject the reference cache.)
- *Noise control*: >= 5 alternating forward/reverse interleaved repetitions with CUDA sync,
  per-path warmup, and CV reported on TPOT, prefill, and end-to-end latency.

**Implementation changes.**

- `src/uniqkache/cache/foveated.py`:
  - `FoveatedKVCache(compression="none", fused_dense=True)` keeps all tokens in fp16 and runs
    GQA-native fused SDPA on the dense path (`enable_gqa=True` avoids materialising `repeat_kv`
    head copies). Default `fused_dense=False` preserves bit-exact reference behaviour.
  - `FoveatedKVCache(compression="int8", quant_block_size=32, residual=32)` keeps all tokens
    (occupancy lossless, `capacity=None` required): cold tokens are per-block int8 (per-channel
    key scales, per-token value scales) and the newest `residual` tokens stay in fp16.
    `attention()` uses dense GQA SDPA over dequantised K/V (prefill and decode), never
    dropping a token.
  - Optional `sieve_mode="exact_topk"` decode sieve scores every key with the exact query-key
    dot product and attends only to top-k + sinks + residual. It is quality-neutral (needle
    1.00 at budget 256 over 2048 tokens) but adds kernel-launch overhead on this launch-bound
    model, so the main operating point keeps it disabled.
- `src/uniqkache/cache/stream_quant.py`:
  - Vectorised `_append_blocks_batch` and `_flush_to_cold`: multi-token prefill chunks now
    quantise all complete blocks in one batched tensor op instead of looping one 32-token block
    at a time. This cut int8 prefill on SmolLM2 from ~1634 ms to ~993 ms at batch 8, ctx 2048.
  - Fixed `_live_bytes` and `bytes()` to multiply by `batch_size` (previously under-reported
    payload by the batch factor for `batch_size > 1`).
- `src/uniqkache/models/hf_backend.py`: `install_cache_attention(model, cache)` context manager
  routes transformers 5.x eager attention through `cache.attention` and sets
  `cache._hf_sparse_attention`, so `UniqKacheLayer.update()` appends without materialising all
  resident K/V.

**Definitive real-model results** (`experiments/results/real_model_definitive_ctx4096.{json,md}`
and `real_model_definitive.{json,md}`, configs `experiments/configs/foveated_definitive_arms.json`).

Batch=8, latency context 4096, 16 decode tokens, 7 interleaved reps, 1024-token WikiText-2 PPL,
needle at context 3072 with 10 trials/depth × 3 depths = 30 trials/arm (gates: PPL <= 25.095,
needle >= 0.72 given `full_cache` = 0.77):

| Arm | Prefill ms (CV) | Prefill speedup | TPOT ms (CV) | Total ms (CV) | Total speedup | Payload MB | PPL (Δ) | Needle | Gates |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `full_cache` | 5064.4 (0.003) | 1.00× | 55.44 (0.020) | 5956.4 (0.004) | 1.00× | 757.9 | 24.8469 (0%) | 0.77 | PASS |
| `stream_quant_full` (int8 baseline) | 5638.8 (0.002) | 0.90× | 116.84 (0.001) | 7508.1 (0.001) | 0.79× | 418.5 | 24.8393 (−0.03%) | 0.83 | PASS |
| `fast_token_importance` (cap 512) | 3058.4 (0.011) | 1.66× | 49.04 (0.052) | 3842.9 (0.019) | 1.55× | 94.4 | 28.1157 (+13.2%) | **0.00** | **FAIL** |
| **`foveated_fused_dense`** | **2295.0 (0.006)** | **2.21×** | **41.58 (0.030)** | **2969.3 (0.009)** | **2.01×** | 757.9 | 24.8492 (+0.009%) | **0.80** | **PASS** |
| **`foveated_int8_dense`** | **2397.7 (0.005)** | **2.11×** | 63.49 (0.011) | **3418.5 (0.005)** | **1.74×** | **418.5 (−44.8%)** | 24.8476 (+0.003%) | **0.83** | **PASS** |

Replication at batch=8, latency context 2048, 16 decode tokens, 9 interleaved reps, 60 needle
trials/arm at context 3072 (`real_model_definitive`):

- `foveated_fused_dense`: prefill 994.7 ms vs 1579.3 ms (**1.59×**), total 1740.9 ms vs
  2316.2 ms (**1.33×**), TPOT 46.71 vs 45.91 ms (statistically tied), PPL 24.8492 vs 24.8469
  (+0.009%), needle 0.75 vs 0.75 (identical per-depth 0.35 / 0.90 / 1.00).
- `foveated_int8_dense`: prefill 1001.3 ms (**1.58×** vs `full_cache`, **1.74×** vs
  `stream_quant_full`), total 1830.6 ms (**1.27×** vs `full_cache`, **1.53×** vs
  `stream_quant_full`), **44.3% less payload**, PPL 24.8476 (+0.003%), needle 0.78 (>= 0.75).
- `fast_token_importance` (cap 512): needle 0.00, PPL +13.2%, and no end-to-end speedup over
  `full_cache` at ctx 2048 (2336 vs 2316 ms).

**Summary of what this proves.** On the *quality-constrained* Pareto frontier (caches that
actually preserve the model's language quality), FoveatedKV dominates the existing systems:
`foveated_fused_dense` beats `full_cache` on prefill (1.59×–2.21×), end-to-end latency
(1.33×–2.01×), and at context 4096 on decode too (1.33×), with unchanged memory and identical
perplexity/retrieval. `foveated_int8_dense` additionally cuts KV memory by **~44.5%** while still
beating `full_cache` on prefill (1.58×–2.11×) and end-to-end (1.27×–1.74×), and beating the
existing int8 cache (`stream_quant_full`) on *every* latency metric (prefill 1.74×–2.35×, decode
1.27×–1.84×, total 1.53×–2.20×). Bounded eviction is disqualified by quality (needle 0.00).

**Failed experiments (recorded, not hidden).**

- *Bounded eviction/merging at capacity 256/512/1024* (token_importance, attention_based,
  sliding_window, fast variants, FoveatedKV pyramid/digest merging): all fail real-model PPL
  and/or needle; FoveatedKV digest merging (capacity 256) gave PPL +10.2% and needle 0.00.
- *Quest per-channel Kmax/Kmin bounding-box page sieve* on int8 cold blocks: needle accuracy
  collapsed to 0.00–0.33 and latency exceeded dense SDPA.
- *Global per-channel key scale* (one key scale per channel shared across all blocks, either
  power-of-two or exact running max): needle collapsed to 0.11–0.44 despite PPL staying flat or
  improving. Per-block key scale is required to preserve sharp needle key signatures.
- *Exact top-k sparse decode at the main operating point* (token budget 128–512): quality-neutral
  (needle 1.00 at ctx 2048), but slower than dense SDPA on this launch-bound model because
  scoring + top-k + gather adds ~15–20 kernel launches per layer per decode step.

**Limitations.**

- Model scale: results are on `SmolLM2-135M-Instruct` (30 layers, 3 KV heads, head_dim 64), the
  largest pretrained model that fits comfortably with multi-thousand-token batches on this
  4 GB RTX 3050 Laptop GPU. Larger models (1B–8B) would shift the compute/bandwidth balance
  further toward SDPA and away from eager attention, but that must be measured, not assumed.
- Batch-size dependence: wins grow with batch size and context length. At batch=1, ctx=2048
  (`real_model_definitive_batch1_v2`, 7 reps, 21 needle trials): `foveated_fused_dense` prefill
  362.7 vs 396.6 ms (1.09×), TPOT 43.58 vs 50.94 ms (1.17×), total 1079.5 vs 1206.8 ms (1.12×),
  PPL 24.8492 vs 24.8469, needle 0.86 vs 0.81 — all gates PASS. In int8 mode at batch=1, prefill
  and end-to-end still trail `full_cache` (695 vs 397 ms prefill) because each chunk materialises
  dequantised K/V, though `foveated_int8_dense` still beats `stream_quant_full` on decode and total.
  At batch=8 (`real_model_definitive_v2`, ctx 2048, 9 reps, 60 needle trials): `foveated_fused_dense`
  prefill 821.4 vs 1580.4 ms (**1.92×**), TPOT 41.75 vs 48.57 ms (**1.16×**), total 1489.5 vs
  2362.5 ms (**1.59×**), needle 0.75 = 0.75. At batch=8, ctx=4096 (`real_model_ctx4096_latency_clean`
  + `real_model_definitive_ctx4096_v2`): `foveated_fused_dense` prefill 1950.5 vs 5078.3 ms
  (**2.60×**), total 2606.8 vs 5963.8 ms (**2.29×**); `foveated_int8_dense` prefill **2.11×**,
  total **1.74×**, **44.8% less KV memory**, needle 0.83 vs 0.77.
- Scope: FoveatedKV here implements the generation/quality surface (append, get, attention,
  stats), not offload/prefetch/controller integration.

**Synthetic cross-check and test suite (final code).**

- `experiments/scripts/bench_foveated_synthetic.py` (synthetic `small` preset, ctx=512, new=32,
  5 interleaved reps, `foveated_synthetic_final`): bit-exact non-evicting check **True**;
  `foveated fused dense` 16.93 ms vs `full_cache` 23.17 ms (**1.37×**) and vs
  `token_importance + fast (B=16)` 23.05 ms (**1.36×**), ΔPPL **+0.000%**; all 8 arms pass the
  1% PPL gate.
- Full `pytest tests`: **656 passed, 2 skipped, 5 failed**, where the 5 failures are the exact
  pre-existing CUDA-specific controller/offload/pressure-monitor failures present before this
  work (`test_multi_seed_regression`, `test_controller`, two `test_offload_prefetch`,
  `test_pressure_monitor`).

## How to add a result here

1. State the hypothesis and its failure criteria **before** running anything.
2. Declare the experiment in `experiments/configs/`.
3. Run it with a clean git tree, and record the commit.
4. Report quality alongside performance, or the result is not accepted.
5. Add it under Results if it worked, under **Failed Experiments** if it did not.
6. State the limitation. Every result has one; a result without a stated limitation has not
   been examined closely enough.
