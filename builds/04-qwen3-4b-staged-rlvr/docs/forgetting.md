# Forgetting matrix and stage order (R5)

Two training orders over the same three stages, each stage 120 steps, each later stage continuing
the previous stage's LoRA adapter with a fresh optimizer:

```
S_A:  SFT ─ A0 (math) ─ SA2_code ─ SA3_if
S_B:  SFT ─ I0 (IF)   ─ SB2_code ─ SB3_math
MT:   SFT ─ math + code + IF mixed for 360 steps (same total compute)
```

Stage 1 of each order is the single-domain control, so the pipelines cost 4 new runs, not 6.

## The matrix

R[i][j] = score on eval domain j after stage i, with row 0 the SFT start. Domains are the
`domains` of `eval/suites.yaml`: math (MATH-500), code (HumanEval+, MBPP+), IF (IFEval) and
knowledge (MMLU-Pro). Knowledge is never trained on, so its column is pure drift.

A worked example with made-up numbers (it is also the unit test in `tests/test_analysis.py`), order math → code → IF:

| after | math | code | if | knowledge |
|---|---|---|---|---|
| SFT (start) | 50 | 40 | 60 | 45 |
| math | **60** | 41 | 58 | 44 |
| code | 57 | **50** | 57 | 44 |
| if | 55 | 48 | **70** | 43 |

Bold cells are "just trained". Everything below a bold cell in its column is what happens to that
skill afterwards; everything above it is transfer from earlier stages.

## The metrics

With trained order d₁ … d_T (here T = 3):

| metric | formula | example | reading |
|---|---|---|---|
| ACC | mean_j R[T][d_j] | (55 + 48 + 70)/3 = **57.7** | where the pipeline ends up |
| BWT | mean_{j<T} (R[T][d_j] − R[j][d_j]) | ((55 − 60) + (48 − 50))/2 = **−3.5** | backward transfer; negative = forgetting |
| FWT | mean_{j>1} (R[j−1][d_j] − R[0][d_j]) | ((41 − 40) + (57 − 60))/2 = **−1.0** | did earlier stages help a domain before it was trained? |
| F_j | max_{i≥j} R[i][d_j] − R[T][d_j] | math 60 − 55 = **5**, code 50 − 48 = **2** | per-domain forgetting from its peak |
| drift | R[T][knowledge] − R[0][knowledge] | 43 − 45 = **−2** | damage to untrained knowledge |
| MT ratio | ACC(pipeline) / ACC(MT) | 57.7 / 59.3 = **0.97** | the price of training one domain at a time |

R5 compares S_A and S_B on ACC, BWT and the per-domain F_j. The interesting asymmetry: math is
trained first in S_A (two later stages to forget it) and last in S_B (none). If the math column
loses more in S_A than the IF column loses in S_B, math is the more fragile skill, not just the
earlier one.

## Continuous curves for free

Every run validates on all three domains every 20 steps (greedy, held-out), so each stage also
gives a forgetting *curve*: how fast the previous domain's accuracy falls within the 120 steps of
the next stage. A drop that happens in the first 20 steps and then stabilises points to the format
or style shift between tasks; a steady decline points to capacity interference. That distinction
is the starting question for Paper 1 (continual agentic RL).

## Caveats

- SEs per cell come from the evals; derived metrics add variances assuming independence, which
  overstates them (cells share problems). Seed variance is not included: compare small BWT values
  against the A0 seed spread before reading them.
- LoRA continues across stages; full fine-tuning may forget differently. R0 gives one data point
  on this for math only.
- Fresh optimizer per stage is a choice: carrying Adam state across a domain switch would mix
  moment estimates from two reward distributions.
