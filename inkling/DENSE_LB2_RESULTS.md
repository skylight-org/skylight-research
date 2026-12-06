# Dense LongBench v2 on Inkling 2 Mini: toward the model card's 66.9%

Harness: `dense_lb2_modal.py` (H100, pd/inkling fast graphed decode). Results on the Modal volume under
`/vol/results/lb2_dense/` (`official_s*.jsonl`, `pilot_high_s*.jsonl`).

## Protocol (official LongBench v2, THUDM/LongBench commit 2e00731)

| Setting | Official | Ours |
|---|---|---|
| Prompt | `prompts/0shot.txt` | byte-identical |
| Truncation | middle, 120,000 tokens of the filled prompt (`model2maxlen.json`, every open model) | same; tokenizer adds no special tokens |
| Call | one user message, no system prompt | same; template then adds its default "Thinking effort level: 0.9" (= "high") |
| Temperature | 0.1 | 0.1 |
| Reasoning models | "natively use CoT"; Qwen3 run with a 16K thinking budget | 16,384 + 128 new tokens, **no forced answer at the budget** (see below) |
| Answer | `extract_answer` on the answer text; unparseable = wrong (`result.py`) | same |

Inkling 2 Mini is not in the official config, and the model card does not state its LongBench v2 setup.

## Results

First 200 questions of a fixed stratified order (199 run, 1 skipped at a shard deadline):

| | n | accuracy | answered | accuracy on answered |
|---|---:|---:|---:|---:|
| all | 199 | 37.7 | 111 | 67.6 |
| short | 70 | 50.0 | 50 | |
| medium | 86 | 36.0 | 44 | |
| long | 43 | 20.9 | 17 | |
| easy / hard | 76 / 123 | 39.5 / 36.6 | | |

- 88 of 199 (44%) were still thinking at 16,384 tokens and scored 0. Median generation 6.6k tokens; medium
  12.8k; long hits the cap at the median. About 30% of the capped tails repeat; the rest is ordinary long reasoning.
- The 111 answered questions score 67.6%, close to 66.9%, but they are the easier, shorter ones, so this is not an
  estimate of the full score.
- Paired with the earlier direct-answer run (no reasoning, same prompts) on 168 shared questions: 36.9 vs 47.6.
- Not official yet: a thinking budget (as used for Qwen3) ends the thinking at the budget and makes the model
  answer. Here capped questions got no answer. The 88 capped questions need a rerun with a forced answer.

Earlier 12-question pilot (not official: temperature 1.0, 32k cap): 5/12, all finished, max 12.3k tokens.
Temperature 0.1 made reasoning about 50% longer (mean 9.0k vs 6.1k tokens).

## Cost

About $0.07 of H100 time per question (54.5 GPU-s mean). The 200-question run cost roughly $14. All 503 at this
rate is about $35; rerunning the 88 capped questions with a forced answer is about $8.
