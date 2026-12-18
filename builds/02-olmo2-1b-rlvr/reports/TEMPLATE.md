# OLMo-2-1B RLVR reproduction: write-up vN

Date: | open-instruct: 65fc1b99 | this repo: <commit> | hardware profile:

## 1. Result in one paragraph
Did stage 1 and stage 2 land on Ai2's curve at matched steps? Give the three numbers
(GSM8K, MATH, IFEval) at the last step for ours and Ai2's, and the verdict per benchmark.

## 2. Harness calibration (E0)
| Model | GSM8K ours / card | MATH flex ours / card | MATH EM ours | IFEval ours / card | verdict |
|---|---|---|---|---|---|
| 1B-SFT | | | | | |
| 1B-DPO | | | | | |
| 1B-Instruct | | | | | |

Which MATH metric matches the card:

## 3. Stage 1 (E3 vs Ai2 RLVR1, quick suite)
Figure: `reports/stage1_curve.png`

| Step | GSM8K ours / Ai2 (gap ± paired SE) | MATH-500 | IFEval | pass? |
|---|---|---|---|---|
| 0 | | | | |
| 200 | | | | |
| 400 | | | | |

Training signals (from W&B / train.log): mean reward per source, fraction of zero-variance
groups, response length, KL, clip fraction, truncation rate.

## 4. Stage 2 (E4 vs Ai2 Instruct, quick + full at the last step)
Same table and figure.

## 5. Ablations run (E5 / E6 / E7), one knob each
| Run | Changed | Control | Δ GSM8K | Δ MATH | Δ IFEval | Reading |
|---|---|---|---|---|---|---|

## 6. Regression suite at the last checkpoint
MMLU, BBH, DROP, PopQA, TruthfulQA vs the DPO init and vs the card.

## 7. Cost
Measured s/step (generation, training, sync), GPU-hours per stage, what dominated.

## 8. What I would change next / open questions
