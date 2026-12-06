# Inkling 2 Mini sparse attention: handoff

State as of 2026-11-26. Code lives on branch `pd/inkling` of skylight-org/skylight-research, folder `inkling/`.
To resume with a new Claude session: "Read inkling/HANDOFF.md and the code in inkling/, then continue."

## 1. Goal
1. Run thinkingmachines/Inkling-2-Mini and apply sparse attention from sparse-attention-hub (skylight-research).
2. Write fast kernels for it, using skylight-org/skylight_kernels (private) where useful.
3. Run stratified sparse attention (SSA = PQ importance sampling, from skylight-org/SSA-Paper-Code and the
   `importance-sampling` branch) and compare with dense on LongBench v2 at 2% sparsity.
4. Ideally reproduce the model card's 66.9% on LongBench v2 first (not done, see section 5).

## 2. The model (what makes it unusual)
- 24 physical layers; layers 6-17 loop 3 times -> 48 layer visits. Cache index = layer_idx + cache_offset.
- Attention: 24 query heads, 8 KV heads (GQA group 3), head_dim 128. Sliding window 1024 on most layers.
- Full-attention visits (the only ones we sparsify): 5, 11, 17, 23, 29, 35, 41, 47.
- Learned, hidden-state-conditioned relative position bias over distance 0..1023 (zero beyond).
  HF builds it as table [B,H,Q,1024] then gathers to [B,H,Q,K]; we keep the table ("lazy bias").
- Per-token learned sink logit per head: out = O * sigmoid(lse - sink).
- Queries are log-scaled by position; K/V go through short convolutions (conv states live in the cache,
  as a dict `conv_states` on `LinearAttentionAndStatic*Layer`).
- MoE: 128 experts, top-8. transformers 5.24.1 dequantizes the NVFP4/MXFP8 experts to bf16 (~49 GB),
  so an 80 GB GPU is the minimum. Only eager attention is supported upstream.
- Chat template: reasoning effort is a system message ("Thinking effort level: X";
  none=0, minimal=0.1, low=0.2, medium=0.7, high=0.9 default). No generation prompt is appended; the model
  emits `<|message_model|><|content_thinking|>...<|end_message|><|message_model|><|content_text|>answer
  <|end_message|>` and stops at eos 200006 = `<|content_model_end_sampling|>`. Stop on eos, not end_message.
- generation_config: do_sample, temperature 1.0. Context window up to 1M tokens.

## 3. Files (inkling/)
Final / main:
- `inkling_fa.py`: fused Triton attention. `fa_prefill` (multi-query, GQA, causal with offsets, optional
  sliding window, in-kernel bias band, sinks, mask-free fast path for tiles >1024 back), `FlashDecode`
  (split-K, device-side length, CUDA-graph safe). `install(model)` patches lazy relative distance and bias;
  `set_mode(model, "prefill"|"decode")`.
- `inkling_ssa.py`: SSA. `SSAContext` (k-means PQ codebook, 2 sub-vectors x 64 centroids, CSR buckets by
  code pair), `SSARow` (per-row codes), selectors: `SSASelector` (torch reference-style), `SSAFast`,
  `SSAFused` (v2), **`SSAFusedV3` (fastest, use this)**, `SSAFusedV4` (slower, dead end).
  `reference_select` = per-key reference for tests.
- `inkling_rows.py`: one dense prefill, `repeat_cache` to R rows, `Rows` (dense / ssa / pqc / full rows;
  `fast=True|"v2"|"v3"|"v4"`), `GraphedRowsDecode` (all rows in one CUDA graph, Gumbel sampling with shared
  noise across rows).
- `lb2_prep.py`: LongBench v2 download + tokenization (CPU). `lb2_modal.py`: checks, pilot, benchmarks
  (`bench`, `opbreak3`), full run (`run2_main`, resumable shards), `analyze_main` (paired stats).
- `ssa_modal.py`: small random-Inkling correctness tests (kernels vs exact formula, SSA vs reference).
Earlier work:
- `inkling_sah.py`: sparse-attention-hub adapter (research path, masks).
- `inkling_sparse_op.py`, `inkling_quest_triton.py`, `inkling_paged.py`, `inkling_static.py`: Quest page
  selection kernels, HF StaticCache + CUDA-graph decode. `graph_modal.py`: RULER-32k. `paged_modal.py`:
  the GPU image definition (CUDA 12.8 devel, torch 2.9.1, transformers 5.24.1, skylight_kernels build).
- `kernels_bench.py`: skylight_kernels benchmarks. `patch_gs3.py`: adds GQA group 3 to skylight_kernels.
- Modal helpers: `setup_volume.py`, `repo_shell.py`, `src_shell.py`. `inkling_modal.py`, `validate_cpu.py`:
  first experiments.

## 4. SSA as implemented
Per query row, on the 8 full-attention visits only (question tokens and generated tokens; context is
prefilled densely, as in the SSA paper):
- sink 128 + local window 128, weight 1 (times exp(position bias)).
- PQ scores: logit = scaling * q . centroid(code) + position bias (bias nonzero only within 1024; included
  because it is part of Inkling's true logit).
- Stratum 1: exact top `heavy` keys, weight 1. Stratum 2: `m` draws with replacement from softmax(logit/T)
  over the rest, weight 1/pi, pi = 1-(1-p)^m, duplicates dropped. T = 1.
- "2%" = heavy + sampled = 2% of prompt length, split 1/3 heavy, 2/3 sampled (the paper's 1:2 ratio),
  plus the 256 sink/local tokens. Median effective density on LongBench at 120k: 2.21%.
- PQCache baseline = same with heavy = 2%, no sampling.
Speed trick: with 2 x 6-bit codes a key's score depends only on its code pair (4096 values). Keys >1024
tokens back are bucketed by pair once after prefill, so selection works on ~4096 buckets + ~1-6k recent keys,
independent of context length. A draw landing in a bucket picks a key uniformly inside it (same distribution
as drawing keys). v3 kernels: lut -> items -> per-row exact threshold (32-step bitwise search on
order-preserving float keys, ties in item order) -> exponential-spacing sorted uniforms (parallel block sums)
-> slot kernel (binary searches, dedup against previous draw) -> split-K gather attention -> merge with sink.
Validated: heavy set identical to reference top-k, pi matches to <1e-6, inclusion frequencies within sampling
noise, attention equals the exact weighted formula, real-data error equals the reference implementation's
(0.0457 vs 0.0460 at 120k), full-budget SSA row reproduces dense tokens exactly in the CUDA graph.

## 5. Results
RULER-32k (104 samples, graphed decode): dense 95.3, Quest 5% 88.9, Quest 2% 82.5, Quest 1% 75.0.
Quest failed mostly on niah_multikey_3 (UUID copy) and cwe.

SSA operator, one query, per full-attention visit, A100-80GB (32k/120k real keys, rest synthetic):
| Context | Dense FlashInfer | SSA v3 | Speedup |
|---|---|---|---|
| 32k | 97 us | 98 us | 1.0x |
| 64k | 179 us | 112 us | 1.6x |
| 131k | 343 us | 139 us | 2.5x |
| 262k | 680 us | 174 us | 3.9x |
| 512k | 1300 us | 250 us | 5.2x |
| 1M | 2519 us | 396 us | 6.4x |
Remaining v3 cost: per-row threshold kernel ~43 us (32 block-wide reductions), attention ~1.1 TB/s at 1M.
Full model decode step at 120k: dense 50.1 ms, SSA-only 48.8 ms (MoE + many small ops dominate).
Each extra batched row adds ~17 ms/step (MoE batched_mm reads weights per token).
Prefill with fused kernel: ~3,840 tok/s on A100 (39.7M tokens, 10,322 s). Attention ~30% of the last chunk
at 120k; the rest is mostly Inkling's many small elementwise ops.

LongBench v2 protocol: official 0-shot template, middle truncation to 120,000 tokens (official), prompt
split into context (dense prefill) + question (sparse in SSA rows). Effort prefix "low".
Direct answer (letter = argmax over A-D right after "The correct answer is ("), 418 of 503 questions:
| Config | Overall | Easy | Hard | Short | Medium | Long | vs dense |
|---|---|---|---|---|---|---|---|
| Dense | 47.8 | 51.8 | 45.2 | 52.9 | 48.1 | 42.6 | - |
| SSA 2% | 47.4 | 47.6 | 47.2 | 51.9 | 48.1 | 41.7 | -0.5 (95% CI -3.6..+2.9), McNemar p=0.88 |
| PQCache 2% | 45.9 | 47.0 | 45.2 | 52.9 | 44.2 | 42.6 | -1.9 (95% CI -4.8..+1.0), p=0.24 |
Mean log-prob on the correct letter vs dense: SSA +0.03, PQCache -0.10. Same letter as dense: 84-85%.
Reasoning subset (low effort, max 2048 new tokens, T=1), 21 questions: dense 47.6, SSA 33.3, PQCache 47.6;
7 per row unfinished. Too small to conclude anything.

Why 66.9% was not reproduced: pilot (8 questions per effort, dense): high effort 6/8 exceeded 2,560 tokens
(0/8 correct within the cap), low averaged ~1,200 tokens (2/8), none averaged ~2,200 (2/8). A high-effort
run over 503 questions is ~$60-80 on A100, and 1M-token contexts do not fit next to 49 GB of weights on 80 GB.

## 6. Gotchas (cost real time)
- MoE `grouped_mm` cannot be captured in a CUDA graph; a failed capture corrupts the CUDA RNG for the whole
  process ("Offset increment outside graph capture"). Use `batched_mm` for decode, `grouped_mm` for prefill.
- StaticSlidingWindowLayer builds `torch.tensor([-1])` per decode step (illegal in capture):
  `inkling_static.patch_static_sliding_update()`. Position ids must be a device buffer the graph increments.
- Sliding-layer keys can come back non-contiguous when a prefill chunk exceeds the window; `fa_prefill`
  copies. Key offsets come from `cache.get_mask_sizes` (asserted).
- skylight_kernels: GQA group 3 needs `patch_gs3.py`; build with g++ (CC=gcc CXX=g++), TORCH_CUDA_ARCH_LIST
  for your GPU (we used 8.0; it targets 9.0 natively). Repo is private.
- Use `logits_to_keep=1` in prefill (vocab 200k x chunk logits otherwise).
- On Modal: launch long runs with `modal run --detach` (a dead local client stopped the first full run),
  give every GPU function a hard timeout, and remember the billing report lags.
- `causal_conv1d` is not installed; transformers falls back to a slower PyTorch conv (not profiled as big).

## 7. Next steps / ideas
1. Finish the 85 remaining direct-answer questions (resume `run2_main --tag lb2_main --n-reason 0`).
2. Larger reasoning subset (>=150 questions) to measure SSA under reasoning; cap ~2k tokens or budget-force.
3. Try the model-card setting on a bigger GPU (H200/B200): high effort, longer context than 120k.
4. Budget sweep (1%, 2%, 5%) and heavy/sample split sweep; try sink/local 1024 (Inkling's bias extent).
5. Kernel: replace the per-row threshold kernel (43 us) with a multi-program radix select; fuse the 3-row MoE
   decode; torch.compile Inkling's elementwise ops to speed prefill (most of the non-attention time).
6. On Hopper, rebuild skylight_kernels for sm90 and re-time against FlashInfer there.

## 8. Moving off Modal
- Results: `modal volume get inkling-workspace /results ./results` (LongBench records in
  /results/lb2/lb2_main, plus pilot/bench/checks JSON). Re-download weights and LongBench v2 from Hugging Face.
- The Modal-specific parts are the `@app.function` wrappers and paths (/vol/...). Function bodies run as
  plain Python on any CUDA box with the image's packages (see `paged_modal.py` for exact versions).
- Rotate the Hugging Face, Modal and GitHub tokens that were pasted in the original chat; they are in the
  local transcript in plain text.
