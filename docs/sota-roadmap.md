# UniqKache SOTA roadmap — honest gap analysis and decision gates

**Date:** 2026-12-31 · **Status:** M0 published on branch `research/foveatedkv-2026-12-30`; M1–M5 in progress.
**Scope:** review of the December 30 FoveatedKV implementation against the verified 2026 KV-cache landscape,
and the concrete plan required to reach a defensible SOTA-level memory–quality–latency frontier.

---

## 1. Verdict on the December 30 result

**Not SOTA.** It is a reproducible, quality-gated engineering win over the baselines implemented in this
harness, on one small model (SmolLM2-135M-Instruct, RTX 3050 4GB):

| Arm (b8, ctx 2048) | Prefill | TPOT | End-to-end | KV payload | PPL | Needle |
|---|---:|---:|---:|---:|---:|---:|
| `full_cache` (HF eager) | 1580.4 ms | 48.57 ms | 2362.5 ms | 380.4 MB | 24.8469 | 0.75 |
| `foveated_fused_dense` | **821.4 ms (1.92×)** | **41.75 ms (1.16×)** | **1489.5 ms (1.59×)** | 380.4 MB | 24.8492 | 0.75 |
| `foveated_int8_dense` | 1002.4 ms (1.58×) | 52.45 ms | 1853.2 ms (1.27×) | **212.1 MB (−44.3%)** | 24.8476 | 0.78 |

Eight defects block a SOTA claim (from the read-only architecture audit):

1. **Unmatched attention baselines.** Non-Foveated arms ran HF `eager`; FoveatedKV ran cache-owned
   GQA-native SDPA (`enable_gqa=True`). Most of the prefill gain is a kernel-backend mismatch, not a
   cache-management advance. A matched `sdpa`/FlashAttention-2 comparison is mandatory.
2. **Zero memory saving in the fastest arm.** `foveated_fused_dense` = `full_cache` bytes exactly; int8
   saves 44.3–44.8% (1.8×), below vLLM FP8 KV (2×) and far below AATC (5.82×).
3. **Occupancy reduction abandoned.** Every bounded arm fails quality (needle 0.00; token importance
   cap512 PPL +13.2%). Simultaneous HBM reduction and retrieval preservation is unsolved.
4. **Weakened quality gates.** The absolute 0.95 needle bar was replaced by a reference-relative bar
   because `full_cache` itself scores 0.75–0.81 at 3072 tokens; PPL uses only 1024 WikiText-2 tokens.
5. **Measurement integrity.** Context-4096 TPOT CVs exceeded 0.15 (0.16–0.35) and two runs disagreed
   by 18% on prefill medians. #102/#103/#119 address the underlying quality-evaluation and accounting
   divergence.
6. **Scale below the SOTA regime.** 135M params, 4 GB VRAM, max ctx 4096, no FA2/FlashInfer/vLLM.
7. **No joint online allocation.** No physical HBM/host budget, no residency planning, no recomputation,
   no calibrated quality upper bound — the central research hypothesis is not yet implemented.
8. **Fragile HF integration.** `_SafeUniqKacheLayer` workarounds live in the harness; `install_cache_attention`
   patches llama-specific globals; `shared_mask_across_layers` collapses per-layer pyramid budgets.

---

## 2. Verified 2026 SOTA landscape (37 papers in `memory/RESEARCH_LOG.md`)

| System | Verified mechanism | Reported numbers | Model / hardware |
|---|---|---|---|
| **AATC** ([2608.14191](https://arxiv.org/abs/2608.14191)) | Attention-output distortion + whitened SVD / reverse water-filling bit allocation; 4 FP16 sinks + 128 recent | **5.82×** compress, RULER-32k Llama .778 (FP16 .775), Qwen .715 (FP16 .720), statistically indistinguishable in 18/18 cells | Llama-3.1-8B, Qwen2.5-7B; no CUDA kernel |
| **ReST-KV** ([2605.08840](https://arxiv.org/abs/2605.08840)) | Exact leave-one-out discrepancy $I_t[n]$ + EMA | RULER-32k 81.87 vs FP16 94.89; **10.61× decode latency @128K** | Llama-3.1-8B, A800, FA2 |
| **RocketKV** ([2502.14051](https://arxiv.org/abs/2502.14051)) | SnapKV + 2-D head-dim/page sparse attention | LongBench −1.1% @256; 100% NIAH @256; **3.7× A100 / 3.3× H100** decode | Llama-3.1-8B, A100/H100 |
| **LaProx** ([2605.07234](https://arxiv.org/abs/2605.07234)) | $\|A[:,i]\|_2\|(VW_O)[i,:]\|_2$ global top-K | RULER @20% cache 85.21 vs Full 90.82; **2.3× decode @128K** | Llama-3.1-8B, H100, FA2 |
| **MetaKV** ([2609.07966](https://arxiv.org/abs/2609.07966)) | 3 LightGBM predictors select among 10 static configs | CSR +~0.07 vs best static; 10.96 ms/prompt selection | Llama-3.1-8B, RTX PRO 6000 |
| **KVC-Q** ([doi](https://doi.org/10.1016/j.sysarc.2026.103699)) | Recency + importance + head-aware precision | ~70% memory reduction, >94% LongBench; exact models/bits/hardware **unverified** | — |
| **KVTC** ([2511.01815](https://arxiv.org/abs/2511.01815)) | Offline PCA + DP bit allocation + entropy coding | up to 20× compression | Llama-3, Mistral NeMo, R1-Qwen2.5 |
| **FlashInfer** ([2501.01005](https://arxiv.org/abs/2501.01005)) | JIT block-sparse / paged / FP8 / NVFP4 kernels | 29–69% ITL reduction; 28–30% long-context latency reduction | SGLang / vLLM |
| **vLLM quantized KV** ([docs](https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache.html)) | FP8 E4M3 KV; NVFP4 dense MLA | FP8 2×; NVFP4 MLA 352 vs 576 B/tok/layer FP8 (3.27× vs BF16) | CUDA 11.8+; NVFP4 SM100 Blackwell |

**Key strategic insight:** AATC achieves near-lossless 5.82× compression *without a custom CUDA kernel*;
ReST-KV/RocketKV/LaProx get large decode speedups through *sparse token eviction + FA2 kernels*.
A credible SOTA contribution must combine (i) AATC-grade attention-aware distortion / retrieval-risk
sensitivity, (ii) a **calibrated quality upper confidence bound** (conformal prediction), (iii) **joint
online allocation** across retention, precision, residency and recovery, and (iv) a **fused low-bit
attention path** under matched FA2/FlashInfer baselines. That is precisely the user's proposed direction.

---

## 3. Pre-registered SOTA gates (do not move these after measuring)

Hardware confirmed available via Modal.com (`umranshaik777`): **H100 80GB, A100-80GB, L40S 48GB,
A100-40GB, L4 24GB, A10G 24GB, T4 15.7GB**. Target: H100 80GB with FlashAttention-2 / SDPA-flash
matched across all arms. Models: `Qwen/Qwen2.5-1.5B-Instruct`, `Qwen/Qwen2.5-7B-Instruct`,
`meta-llama/Llama-3.1-8B-Instruct` (pinned revisions; report gating explicitly).

| Gate | Target |
|---|---|
| Compression | ≥ **5.8×** physical fp16 KV reduction at equal or better quality (beat AATC 5.82×) |
| PPL | ≤ `full_cache × 1.005` on 8K–32K WikiText-2 |
| Long-context retrieval | RULER / NIAH @32K ≥ **95% of full_cache**, ≥ 90% multi-key/multi-value NIAH |
| LongBench / task quality | ≤ **0.2 pp** average drop vs full_cache |
| Decode latency | ≥ **1.5× faster** than FA2 full_cache; ≥ **1.2× faster** than vLLM FP8 KV |
| Allocator overhead | ≤ **0.5 ms/step**; UCB calibration coverage ≥ **95%**; constraint violations ≤ **1%** |
| Noise control | ≥ **9 alternating CUDA-synced reps**, CV ≤ **0.15**, clean-tree provenance, matched attention backend |
| Ablation | Joint allocator beats tuned fixed policies and MetaKV-style config selection at equal physical budgets |

---

## 4. Joint Block-Action Allocator (primary research contribution)

Unit = `(layer l, block b)` of W=16 contiguous tokens. Action $a_b=(r_b,q_b,m_b,c_b)$ with
$r\in\{\text{KEEP},\text{MERGE},\text{EVICT}\}$, $q\in\{\text{FP16},\text{INT8},\text{INT4}\}$,
$m\in\{\text{GPU},\text{HOST}\}$, $c\in\{\text{DIRECT},\text{RECOMPUTE}\}$. Sinks and hot tail forced to
`(KEEP, FP16, GPU, DIRECT)`. `EVICT ⇒ (FP16, GPU)`; `HOST ⇒ RECOMPUTE`.

Objective:
$$\min_{\mathbf a}\ \widehat T_{e2e}(\mathbf a) \quad \text{s.t.}\quad
M_{\rm HBM}(\mathbf a)\le B_{\rm HBM},\ M_{\rm host}(\mathbf a)\le B_{\rm host},\
U_{1-\alpha}(\Delta Q(\mathbf a))\le \epsilon$$

Four stages (`src/uniqkache/allocator/`):
1. **`sensitivity.py`** — AATC attention-output distortion + LaProx/KVzip retrieval-risk features → online
   ridge regression to $(\mu_b(a),\sigma_b(a))$, split conformal calibration on held-out prompts to 95% coverage.
2. **`cost_model.py`** — device-calibrated bandwidth, TOPS and kernel-launch cost; refuses uncalibrated actions.
3. **`optimizer.py`** — multiple-choice knapsack via Lagrangian relaxation on $(\lambda_M,\lambda_Q,\lambda_L)$,
   deterministic tie-break, `explain(plan)` reporting binding constraints. O(N_blocks·|A|·log(1/ε)).
4. **`executor.py`** — `validate` (hard constraint check before mutation), `apply` (async host copies,
   batched quantisation, digest merge, recomputation registration), `observe` (EWMA + conformal residual
   feedback every B steps).

Ablation matrix A–D: action-space subsets, estimator variants (heuristic / AATC / conformal UCB / MetaKV
oracle), cost-model variants (measured / HBM-only / uniform int8 / FA2+FlashInfer+vLLM-FP8 baselines),
and scale/stress (1.5B→7B→8B, 8K→32K, LongBench+RULER, tight budget sweep).

---

## 5. Ranked milestones and blocking dependencies

| Milestone | Contents | Blocks |
|---|---|---|
| **M0** (done, branch pushed) | Publish FoveatedKV + raw artifacts + honest caveats | — |
| **M1** (in progress, `senior-dev-method`) | #102 execution trace & actual-path quality eval; #103 physical byte accounting; #119 pressure interpolation; matched-attention baseline consistency; CV ≤0.15 | M2–M6 |
| **M2** (in progress, `senior-dev-eval`) | H100 competitive harness; matched FA2/SDPA baselines; Qwen2.5-7B & Llama-3.1-8B @8K/16K/32K Pareto | M4, M5 |
| **M3** (next) | Implement Joint Block-Action Allocator (`src/uniqkache/allocator/`, `BlockActionKVCache`, `JointAllocatorController`) + ablation matrix A–D | M4 |
| **M4** | Low-bit fused attention path (INT4 packed reads, FlashInfer/Triton) and ≥5.8× compression on H100 | SOTA claim |
| **M5** | Cross-model validation, SOTA paper/release, PRs #137–142 stabilization, #104–#112 | — |

**Immediate decision:** publish the M0 PR (form awaiting user submission), then land M1 + M2 evidence
before making any algorithm-level novelty or SOTA claim. Architecture co-design (issues #125–#136) stays
a separate experimental track and does not block core KV management.
