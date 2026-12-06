# Multipole Attention (MPA) for Inkling 2 Mini (H100, 2026-12-04)

A new training-free sparse attention for Inkling's 8 full-attention visits. It is not top-k and it does not sample.
Far keys are never dropped. Each cluster of keys is summarized by its moments, which answer every query in closed
form. A cluster is computed exactly only when its share of the softmax times its spread says the summary cannot be
trusted for this query. That is Barnes–Hut's opening criterion, applied to the softmax.

**Headline (same protocol, harness and GPU as SSA):**

| | dense | SSA 2% (v6) | **MPA τ=0.01** |
|---|---:|---:|---:|
| LongBench v2 accuracy (150 paired questions) | 44.7% | 40.7% | **43.3%** |
| same answer as dense | — | 81.3% | **94.7%** |
| mean KL(dense ‖ row) over the 4 answer letters | — | 0.243 | **0.034** |
| attention output error, in place, all 8 visits (layer rel. L2) | — | 0.180 | **0.033** |
| decode tok/s, H100, 131k context | 183.6 | 220.8 | **235.6** |
| decode tok/s, 524k | 103.5 | 206.5 | **219.2** |
| decode tok/s, 1M | 65.7 | 187.7 | **202.7** |

MPA has about 5.5× lower attention error and 7× lower answer KL than SSA. Its decode step is 6–8% faster than SSA's,
and 1.3× / 2.1× / 3.1× faster than dense at 131k / 524k / 1M. None of the accuracy differences is significant at
n=150 (McNemar vs dense: SSA p=0.26, MPA p=0.69). Agreement and KL are the sensitive measures.

Code: `mpa.py` (PyTorch reference), `mpa_kernels.py` (fused Triton decode kernels), `mpa_rows.py` (LongBench rows),
`mpa_lab.py` (offline evaluator), `mpa_modal.py` (all Modal drivers), `sm90_image.py` (shared H100 image).
Raw results are on the Modal volume `inkling-workspace:/results/mpa/`.

## 1. The algorithm

Inkling has no RoPE, and its learned position bias is exactly zero beyond distance 1024. For a query at position p,
attention over every key older than p−1023 therefore depends only on the set of (key, value) pairs, not on their
order. That part is the normalized Laplace transform of a point cloud:

    Z_far(q) = Σ_k exp(q·k),    N_far(q) = Σ_k exp(q·k) v

MPA treats it like an N-body far field:

**Build (once per visit, after prefill).**
1. Cluster the far keys [128, L0−1023) by k-means in the query metric ‖k−k′‖²_E[qqᵀ]. E[qqᵀ] is the second moment
   of the context's own queries, collected during prefill.
2. Average cluster size n̄ = 64. Clusters larger than 128 are split along the principal direction.
3. Per cluster keep n_C, μ_C = E[k], ν_C = E[v], and s_C, the diagonal of Σ_C in a basis B shared by all clusters
   (the eigenbasis of the pooled within-cluster key covariance).
4. Per KV head keep one regression of values on keys, v ≈ M k. Keys and values are both projections of the same
   hidden state, so Cov_C(v, k) ≈ M Σ_C.
5. The far region of the KV cache is rewritten in cluster order. This is exact, because order does not matter there.

**Per query (Gaussian moment expansion of each cluster).**

    log Z_C(q) ≈ log n_C + q·μ_C + ½ κ_C(q),   κ_C(q) = Σ_j s_Cj (Bᵀq)_j²          (log-partition, 2nd order)
    E_C[v | q] ≈ ν_C + M B (s_C ⊙ Bᵀq)                                              (exponentially tilted mean)

**Opening rule.** Cluster C is opened, meaning computed exactly with its approximation swapped out, when

    max_g  (Ẑ_C,g / Ẑ_g) · κ_C,g(q)  >  τ

Here Ẑ_g is the estimated total normalizer of query head g, and κ is the cluster's logit variance under that query.
This is a bound-free error criterion: share × second cumulant ≈ the first neglected term.

**Exact everywhere position matters:** the 128 sink tokens and [L0−1023, p], with the bias table.

The moments are a monoid: they merge exactly when clusters are merged or keys are appended.

Why it beats sampling and top-k: SSA's error is dominated by its proposal. The PQ softmax's total variation from
the true softmax is about 0.5, which makes its 1/π weights heavy-tailed. Top-k must drop the long tail of mass. MPA
keeps all of the mass to second order, and spends exact work only where the expansion is provably poor for this query.

## 2. Quality

### 2a. LongBench v2, paired (`mpa_modal.py::lb2`, `::lb2sum`)

Protocol (same as SSA's main result):
- Direct answer, effort "low", 120k-token truncation.
- Stratified order (seed 42), first 150 questions, excluding the 2 documents used to fit τ.
- One dense context prefill per question. The rows [dense, SSA 2%, MPA τ=0.01, MPA τ=0.03] then differ from the
  first question token on, at all 8 full visits.
- MPA rows use the PyTorch reference.

| subset | n | ctx | dense | SSA 2% acc / agree | MPA .01 acc / agree / opened | MPA .03 acc / agree / opened |
|---|---:|---:|---:|---|---|---|
| all | 150 | 83k | 44.7 | 40.7 / 81.3 | **43.3 / 94.7 / 3.1%** | 42.0 / 92.7 / 1.6% |
| short | 54 | 35k | 46.3 | 42.6 / 83.3 | 48.1 / 94.4 / 4.3% | 44.4 / 92.6 / 2.8% |
| medium | 63 | 105k | 46.0 | 39.7 / 81.0 | 41.3 / 93.7 / 2.6% | 41.3 / 92.1 / 1.0% |
| long | 33 | 120k | 39.4 | 39.4 / 78.8 | 39.4 / **97.0** / 2.3% | 39.4 / 93.9 / 0.8% |
| hard | 92 | 79k | 46.7 | 42.4 / 79.3 | 42.4 / 93.5 | 41.3 / 89.1 |
| easy | 58 | 89k | 41.4 | 37.9 / 84.5 | 44.8 / 96.6 | 43.1 / 98.3 |

The disagreements are qualitatively different:
- All 8 of MPA τ=0.01's flips are on near-ties. Dense's own top-1 vs top-2 log-prob margin there is 0.0–0.89 nats.
- SSA flips 28 answers, including decisive ones, with dense margins up to 11.1 nats.
- About 16% of questions have a dense margin below 0.5 nats.

In-place operator error, measured on every question token of every document:

| visit | 5 | 11 | 17 | 23 | 29 | 35 | 41 | 47 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SSA 2% | 0.149 | 0.191 | 0.175 | 0.271 | 0.167 | 0.174 | 0.161 | 0.152 |
| MPA τ=0.01 | 0.038 | 0.033 | 0.032 | 0.042 | 0.029 | 0.032 | 0.028 | 0.029 |

Each sparse row's output is compared with dense attention of that row's own queries over its own cache.

### 2b. Operator error on captured queries (`mpa_lab.py`, round-3 sweep, 2 docs × 8 visits × 128 queries)

Relative L2 error of each head's attention output (sink included). "Layer" means the whole 24-head output.

| method | mean | median | layer | HBM bytes / far key / KV head |
|---|---:|---:|---:|---:|
| SSA 1% | 0.320 | 0.160 | 0.241 | 18.4 |
| SSA 2% | 0.234 | 0.111 | 0.185 | 32.8 |
| SSA 4% | 0.159 | 0.070 | 0.130 | 61.1 |
| exact top-k 2% (oracle selection) | 0.098 | 0.059 | 0.089 | — |
| **MPA τ=0.03** (0.85% opened) | 0.067 | 0.041 | 0.057 | 16.4 |
| **MPA τ=0.01** (2.6% opened) | **0.039** | **0.023** | **0.032** | 25.5 |
| MPA τ=0.003 | 0.018 | — | — | 50 |
| MPA τ=0.001 (16% opened) | 0.0076 | — | — | 94 |

MPA beats even an oracle top-k at a similar exact budget (2.6% opened vs 2% kept). Ablations that shaped the design:
- **Value tilt.** The tilt term Cov(v,k)q carries most of the gain: full-covariance mass without the tilt gives
  0.053, with it 0.022.
- **Metric and cluster size.** The query metric beats Euclidean k-means, and n̄=64 beats 16 and 32 per byte.
- **Threshold rules beat fixed budgets.** A diagonal Σ in the shared basis plus one global M per head is within
  noise of a full per-cluster covariance.
- **Two-level tree.** It reaches 0.062 at 10.9 B/key; this is the knob if summaries ever dominate.

### 2c. Kernels vs reference vs dense (`mpa_modal.py::kc`)

One real question token at a time (L = pos+1), doc 672864b4… (n = 108,837):

| visit | τ | kernel vs dense (mean / layer) | reference vs dense | kernel vs reference | opened (kernel = ref) |
|---|---|---|---|---|---|
| 5 | 0.01 | 0.023 / 0.029 | 0.023 / 0.029 | 0.0018 | 1.9% |
| 11 | 0.01 | 0.018 / 0.020 | 0.018 / 0.020 | 0.0021 | 2.4% |
| 23 | 0.01 | 0.121 / 0.042 | 0.120 / 0.042 | 0.0041 | 2.7% |
| 29 | 0.01 | 0.026 / 0.028 | 0.026 / 0.027 | 0.0021 | 2.7% |
| 41 | 0.01 | 0.027 / 0.027 | 0.027 / 0.026 | 0.0021 | 2.5% |
| 23 | 0.03 | 0.188 / 0.071 | 0.188 / 0.071 | 0.0050 | 0.8% |

The kernel differs from the fp32 reference only by bf16 rounding, about 0.2%. Visit 23 is the hardest visit for
every method; SSA's mean error there is 0.83.

## 3. Speed

### 3a. Full decode step (`mpa_modal.py::db`)

The harness is the same one used for SSA's blog numbers and the certified-head run:
- pd/inkling fast path: NVFP4/MXFP8 experts and the SM90 kernels.
- Pinned H100 80GB (`gpu="H100!"`), fake cache at length L, a CUDA graph of one full step, 40 replays, greedy.

MPA uses synthetic summaries of the right size (n̄=64) with forced opening patterns:
- **real-like:** per-head strides taken from a real visit, where heads open 0.1%–4.1% and 2.0% on average. This
  pattern is uneven across heads, which is what makes it realistic.
- **uniform:** 1.6% or 3.1% of clusters in every head.

| context | dense | SSA 2% | MPA real-like (2.0%) | MPA uniform 1.6% | MPA uniform 3.1% | MPA vs SSA | MPA vs dense |
|---|---:|---:|---:|---:|---:|---:|---:|
| 131,072 | 183.6 | 220.8 | **235.6** | 236.8 | 235.3 | +6.7% | 1.28× |
| 524,288 | 103.5 | 206.5 | **219.2** | 223.3 | 218.3 | +6.2% | 2.12× |
| 1,048,576 | 65.7 | 187.7 | **202.7** | 206.9 | 198.5 | +8.0% | 3.09× |

All figures are tok/s. Dense and SSA reproduce the earlier measurements (183.8 / 103.0 / 65.6 and 221.3 / 207.3 /
188.7).

At batch 1, about 3.9 ms of the step is not attention: MoE, sliding layers and the lm_head. Subtracting it gives
the attention cost of the 8 full visits:

| context | dense | SSA 2% | MPA | MPA vs SSA (attention only) |
|---|---:|---:|---:|---:|
| 131k | ~1.5 ms | ~0.59 ms | ~0.31 ms | 1.9× |
| 524k | ~5.7 ms | ~0.90 ms | ~0.62 ms | 1.45× |
| 1M | ~11.3 ms | ~1.39 ms | ~1.0 ms | 1.4× |

### 3b. The kernels

There are three Triton launches per visit, all CUDA-graph safe:
1. **scan:** grid (KV heads, splits + 8). It streams the bf16 summaries (768 B per cluster) and computes ℓ_C and κ_C
   for all 3 query heads of a KV head at once on tensor cores. Extra programs do the exact sink and band.
2. **open:** reduces the scan partials to Ẑ, applies the opening test, compacts the opened clusters, and attends their
   (now contiguous) keys exactly. It subtracts their far-field terms, all in one shared scale, so the merge is a
   plain sum.
3. **merge:** sum, value tilt (M B (Σ w s ⊙ Bᵀq)), sink gate.

Things that mattered while tuning:
- bf16 tensor-core Bᵀq instead of an fp32 product. The fp32 product cost more than the data it served.
- A finer open split at short context, chosen by cluster count, to absorb uneven opening across heads.
- Cluster splitting at 128 keys.

Two things did not help:
- Flattening opened clusters into one key stream raised fixed cost 3×.
- Software-prefetching loop bounds was miscompiled by Triton and gave wrong results; it was dropped.

Attention-only time on real data at 108k, 8 visits: 262 µs (τ=0.01) and 217 µs (τ=0.03). That is scan 69 + open
131 + merge 39 µs. Dense FlashDecode at 131k is 1,508 µs.

### 3c. Build cost (once per prompt, after prefill)

k-means plus moments, per full visit (8 heads), H100, random keys:

| context | full k-means (12 iters) | subsampled fit (16 points/cluster) + one assignment |
|---|---:|---:|
| 131k | 1.2 s | 0.33 s |
| 524k | 6.7 s | 2.6 s |
| 1M | 25 s | 8.4 s |

Multiply by 8 visits per prompt. On LongBench (≤120k) the whole build, including SSA's own PQ index, averaged 2.3 s
against an 11 s prefill. The subsampled fit costs about 5–10% more operator error, measured on real captures, for a
2–4× cheaper build. At 1M the subsampled build (about 67 s for 8 visits) is the one to use. The 1M prefill itself was not timed here.

## 4. Caveats and next steps

- **LongBench used the reference, timing used synthetic summaries.** The LongBench rows ran the PyTorch reference,
  with k-means without the 128-key split. The kernels were validated against that reference separately (§2c).
  Since 2026-12-06 they are wired into the reasoning harness (`mpa_gen.py`, `dense_lb2_modal.py --method mpa0.01`):
  clusters from the real prefilled cache, question through the reference, every generated token through the kernels
  in the CUDA graph. Smoke-tested on 2 short prompts; no accuracy run yet. Decode timing used synthetic summaries with forced opening patterns,
  because the harness uses a fake cache. The real opened fraction depends on the prompt: 3.1% on average at τ=0.01,
  2.3% on long documents, 4.3% on short ones. A real 1M-token decode with real summaries has not been run.
- **Long generations.** Generated tokens join the exact band, so the band grows by one key per token. For long
  generations, fold every ~4k tokens that have aged past distance 1024 into new clusters. The moments are a monoid,
  so this is an append and needs no rebuild. Not implemented yet.
- **Statistical power.** n=150 settles agreement and KL, but not accuracy. The SSA headline used 418 questions; a
  full 418-question run costs about $15.
- **Batch size.** All numbers are batch 1. At larger batch, MPA's per-row summaries stay small, the opened keys are
  per row, and the far field is a dense GEMM against shared centroids. This should favor MPA further, but it is
  unmeasured.
- **Remaining speed headroom.**
  - The open kernel runs at about 0.6–2 TB/s, limited by latency on the heads that open the most.
  - fp8 summaries for s_C would cut about 17% of scan bytes.
  - The two-level tree would halve the summary bytes at 1M.

Modal spend for all MPA work: about $5.8 (capture, offline sweeps, the 150-question LongBench run, kernel
validation and profiling, decode benchmark). Month total: $7.13 of the $30 cap.

## Reproduce

    modal run --detach mpa_modal.py::cap                                     # capture real queries + K/V (2 docs)
    modal run --detach mpa_modal.py::labrun                                  # offline sweep vs SSA / top-k
    modal run mpa_modal.py::kc --visits 5,11,23,29,41                        # kernels vs reference vs dense + timing
    modal run --detach mpa_modal.py::lb2 --nshard 3 --n-q 150 --tag main     # paired LongBench v2 (~$4)
    modal run mpa_modal.py::lb2sum --tag main
    modal run mpa_modal.py::db                                               # decode tok/s, 131k / 524k / 1M (~$0.5)
