# Handoff: dense LongBench v2 on Inkling 2 Mini (reproducing the model card's 66.9%)

State as of 2026-12-05. Companion docs: `HANDOFF.md` (model internals, SSA, older harness), `MPA_RESULTS.md`
(multipole attention), `DENSE_LB2_RESULTS.md` (numbers below, in short).

## 1. Goal and status

Goal: score dense Inkling 2 Mini on LongBench v2 exactly the way the benchmark's official code does, and match
the model card's 66.9%. Only then compare sparse attention (SSA, PQCache, MPA) under the same protocol.

Status:
- The harness follows the official protocol, including the 16K thinking budget: since 2026-12-06 it forces the
  answer at 16,384 thinking tokens (section 5). The 199 results below predate that and need a rerun of the capped
  questions.
- The same harness runs SSA, PQCache and MPA (`--method ssa|pqc|mpa0.01`); see `RUN_ON_H100.md`.
- 199 of 503 questions are done: **37.7%**. 88 of them hit the 16K cap without answering and scored 0. The 111
  that answered score 67.6%, but they are the easier, shorter ones.
- The Modal account is nearly out of December credit ($25.94 of $30). No more GPU work there until 2027-01-01.

## 2. The protocol, and how each part was checked

Source: THUDM/LongBench at commit `2e00731f8d0bff23dc4325161044d0ed8af94c1e` (`pred.py`, `result.py`,
`prompts/`, `config/`), plus the leaderboard notes at https://longbench2.github.io/.

| Official | Ours | Check |
|---|---|---|
| `prompts/0shot.txt`, placeholders filled with `.strip()`ed fields | same template text | fetched from GitHub on Modal and compared: byte-identical (262 bytes) |
| Middle truncation of the filled prompt to `max_len` tokens: first `max_len//2` + last `max_len//2`, decoded with `skip_special_tokens=True` | same, `max_len = 120000` | the Inkling tokenizer adds no special tokens on `encode`, so the counts match |
| `max_len` from `config/model2maxlen.json`: 120000 for every open model (200000 for Claude only) | 120000 | Inkling is not in the config; 120000 is our choice (section 7) |
| One chat message `{"role": "user", "content": prompt}`, no system prompt | same | the chat template then adds its own default `Thinking effort level: 0.9`, which is identical to effort "high" (verified by rendering both) |
| `temperature=0.1` | 0.1 | |
| Reasoning models "natively use CoT" (one call, plain `0shot` prompt; no two-step CoT prompt) | same | site footnote: Qwen3 thinking mode used a **16K thinking budget** |
| `max_new_tokens=128` for the answer | 16384 thinking + 128 answer | answer text parsed from after `<|content_text|>` (what an OpenAI-compatible server returns as `message.content`) |
| `extract_answer`: strip `*`, regex `The correct answer is \(([A-D])\)`, then `The correct answer is ([A-D])` | same function (`lb2_local.extract_answer`) | |
| `result.py`: unparseable answer = wrong; overall / easy / hard / short / medium / long | same | |
| Dataset `THUDM/LongBench-v2`, split `train`, 503 questions | same | |

The prompts were tokenized once by `lb2_local.cmd_prep` (official template, 120k middle truncation, chat
template with effort "high") into `/vol/data/lb2/ml120000_high/<_id>.npy`, with `meta.json` (lengths, answer,
difficulty, `n_ctx` = context part, `n_q` = question part).

## 3. Infrastructure

**Model.** `thinkingmachines/Inkling-2-Mini` (19 GB on disk, NVFP4 experts + 4 MXFP8 layers), at
`/vol/models/Inkling-2-Mini` on the Modal volume `inkling-workspace`. Supports 1M context.

**Code.**
- Branch `pd/inkling` of `skylight-org/skylight-research`, commit `73b3a9b`, at
  `/vol/repos/skylight-research/inkling` on the volume. Not pushed further; the user has not approved pushing.
- It provides `lb2_local.py` (prompt prep, `prompt_ids`, `parse`, `extract_answer`, `_stratified_order`),
  `inkling_fast.py` (the H100 fast path: NVFP4/MXFP8 expert kernels, fused decode ops), `inkling_rows.py`
  (`Rows`, `GraphedRowsDecode`) and `inkling_fa.py` (fused attention).
- The local working copy is this folder. The new harness is `dense_lb2_modal.py`.

**Image** (`sm90_image.py`): CUDA 12.8.1 devel, Python 3.11, torch 2.9.1, transformers 5.24.1, datasets,
tiktoken; skylight_kernels (private) built for `TORCH_CUDA_ARCH_LIST=9.0` after `patch_gs3.py` (GQA group 3).
Env: `PYTHONPATH=/opt/sk:/vol/repos/skylight-research`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`,
`TORCH_EXTENSIONS_DIR=/vol/cache/torch_ext_sm90`, `INKLING_MODEL_PATH`, `INKLING_DATA_ROOT=/vol/data/lb2`,
`HF_HOME=/vol/cache/hf`.

**Harness: `dense_lb2_modal.py`.** Per question:
1. `L.prompt_ids` loads the official, truncated prompt.
2. Dense prefill of the context part in 8192-token chunks, on the default (non-graphed) path.
3. `RW.Rows(cache, ["dense"], ..., fast="v6")` is installed and the question part runs in 1024-token chunks.
4. `IF.set_fast_decode(model, cache, True)`, then `GraphedRowsDecode` samples at T=0.1 until EOS (200006) or
   `max_new`.
5. `L.parse` splits thinking from answer; `extract_answer` gives the letter; one JSON line is written to
   `/vol/results/lb2_dense/<tag>_s<shard>.jsonl`.

Run details:
- Runs are resumable: question ids already in a shard file are skipped.
- Each shard skips any question it could not finish before its deadline (37 min, inside a 40-min hard timeout);
  rerunning the same command picks those up.
- `--order official` takes the first `n` questions of `L._stratified_order(meta, seed=42)`, a fixed
  interleave over length × difficulty, so any prefix is representative and a later run extends it to 503.
- Speed on an H100 SXM: about 230 tok/s decode at 20k context, 187 tok/s at 120k; prefill about 12 s per
  120k prompt.

Commands (on Modal):
```
modal run --detach dense_lb2_modal.py::dr --order official --n 503 --shards 6 --tag official
modal run dense_lb2_modal.py::drsum --tag official
```

## 4. Results so far

| run | settings | n | accuracy | notes |
|---|---|---:|---:|---|
| earlier direct answer (`lb2_modal.py`, `lb2_main`) | letter right after the prompt, no reasoning | 418 | 47.8 | not the official reasoning-model protocol |
| pilot (`pilot_high`) | T=1.0, 32k cap (not official) | 12 | 41.7 | all finished, max 12.3k tokens |
| **official (`official`)** | protocol above, 16K cap, no forced answer | 199 | **37.7** | 88 capped → 0 |

Official run by length: short 50.0 (70), medium 36.0 (86), long 20.9 (43); easy 39.5, hard 36.6.
- Answered (111): 67.6%. Every one finished thinking at ≤13.1k tokens.
- Capped (88): about 30% of tails repeat; the rest is ordinary long reasoning (re-reading the choices,
  re-checking the text).
- Generation length: median 6.6k tokens overall, 12.8k for medium; for long questions the median hits the cap.
- Temperature 0.1 made reasoning about 50% longer than T=1.0 (mean 9.0k vs 6.1k tokens).
- Paired with the direct-answer run on 168 shared questions: 36.9 (official, capped) vs 47.6 (direct).

## 5. What is left, in order

1. **Force the answer at the thinking budget (done, 2026-12-06: `_generate` in `dense_lb2_modal.py`).** This is what "16K thinking budget" means for Qwen3. When a
   question reaches 16,384 generated thinking tokens without EOS:
   - Append the tokens of `<|end_message|><|message_model|><|content_text|>` (the exact boundary the model
     itself emits between thinking and answer).
   - Continue decoding up to 128 tokens or EOS, then parse as usual.

   Implementation: run `GraphedRowsDecode` with `max_new=16384`; if not finished, feed the 3 boundary tokens
   through the model (on the rows path, as for the question), then a second `GraphedRowsDecode` of 128 steps.
   Qwen's own budget recipe also inserts a sentence before closing the thinking ("Considering the limited
   time..."). The LongBench site does not say which variant it used, so use the bare boundary and note it.
2. **Rerun the 88 capped questions with that change, plus the 1 skipped question.** The 111 answered results
   are unaffected, because forcing never triggers below 16,384 thinking tokens. Alternatively, rerun all 503
   from scratch for one consistent file.
3. **Finish the remaining 304 questions** (`--n 503`; the run resumes).
4. Score with `result.py`'s rules (`drsum` already matches them) and compare with 66.9%.
5. If the gap remains, the open variable is context length (section 7). Only after dense is settled: SSA,
   PQCache and MPA rows under the same protocol (`mpa_modal.py::lb2` already takes `--rows-spec`, e.g.
   `dense,pqc`).

## 6. Running it on one H100 (ETA)

Measured on Modal's H100 SXM (80 GB HBM3) over the 199-question official run:
- 11,482 shard-seconds for 199 questions, which is **57 s per question** including prefill, question
  processing, graph capture and decode (54.5 s prefill + decode alone).
- The capped questions are already in that average; forcing adds at most 128 tokens (~0.6 s) to about 44% of
  them.

| job on 1× H100 SXM | questions | ETA |
|---|---:|---:|
| full run from scratch, all 503 | 503 | **~8.0 h** |
| reuse the 111 answered; rerun 88 capped + 1 skipped (~100 s each) and run 304 new | 393 | ~7.3 h |
| only the 88 capped + 1 skipped | 89 | ~2.5 h |

Caveats:
- On an **H100 PCIe** (2.0 TB/s vs 3.35 TB/s) decode is memory-bound, so expect roughly 1.4–1.6× longer:
  about 11–13 h for the full run.
- One-time setup before the clock starts, about 1 h:
  - Build skylight_kernels for sm_90.
  - Download the 19 GB of weights.
  - Run `lb2_local.py prep` (tokenize 503 prompts at 120k; CPU).
- One process at a time: the model plus a 136k-token cache uses most of the 80 GB.
- There is nothing to shard on one GPU. Run `dense_reason`'s body as one loop (`shard=0, nshard=1`), or call
  it with a large deadline. It is resumable, so an interrupted run continues where it stopped.

**Moving off Modal.** The function bodies are plain Python. Replace the `/vol/...` paths and env vars from
section 3, drop the `@app.function` decorators and `vol.commit()`, and install the image's packages. Results
from Modal: `modal volume get inkling-workspace /results/lb2_dense ./lb2_dense`.

## 7. Open decisions

- **Context length.** Official `max_len` is 120000 for every listed open model; Inkling 2 Mini (1M context) is
  not listed, and the model card does not state the setting behind 66.9%.
  - At 120k, the median medium document (137k tokens) is cut, and the median long one (527k) keeps under a
    quarter of its text.
  - With 1M, all short/medium and 69% of long documents fit whole.
  - Decode at 1M is ~66 tok/s vs 187, so a 1M run would take roughly 2–3× longer.
  - Stay at 120k unless the user decides otherwise.
- **Which forced-answer variant** (section 5.1).

## 8. Gotchas

- Modal billing reports lag by an hour or more; estimate spend from GPU-minutes. Every GPU function has a hard
  timeout. Launch long runs with `modal run --detach`.
- The local entrypoint parameter must not be named `ctx` (it clashes with Modal's click context); it is
  `ctx_len`.
- Stop on EOS (200006), not `<|end_message|>`: the model emits `<|end_message|>` between thinking and answer.
- Order matters on the fast path: prefill with `IF.set_fast_decode(model, None, False)`, install `Rows`, run the
  question, then `IF.set_fast_decode(model, cache, True)` before building the graph. Reset with
  `RW.Rows.uninstall()` + `set_fast_decode(None, False)` after each question (also on error).
- MoE `grouped_mm` cannot be captured in a CUDA graph (see `HANDOFF.md`); the fast path handles this.
- Never run anything for this project on the user's laptop; all execution happened on Modal.
