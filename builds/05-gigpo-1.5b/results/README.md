# Results

Fill one row per finished run. "Final" is the last validation of the training run (1 round). "Eval ×4" is
`scripts/eval.sh` on the final checkpoint (mean ± SE over pooled episodes). Paste the `provenance.txt` commit lines.

| Run | Env | Algo | Seed | Profile | Iter | s/iter | Final | Eval ×4 | Paper | Criterion | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| | alfworld | gigpo (w/ std) | 0 | 2x5090 | 150 | | | | 86.7 ± 1.7 | P1 | |
| | alfworld | grpo | 0 | 2x5090 | 150 | | | | 72.8 ± 3.6 | P3 | |
| | webshop | gigpo (w/o std) | 0 | 1x4090 | 150 | | | | Succ 67.4 ± 4.5, Score 83.5 ± 1.8 | P2 | |
| | webshop | grpo | 0 | 1x4090 | 150 | | | | Succ 56.8 ± 3.8, Score 75.8 ± 3.5 | — | |
| | search | gigpo (1.5B, batch 128) | 0 | 2x5090 | 200 | | | | none at 1.5B (3B: 42.1 avg) | — | |

Step-0 (base model) validation, criterion P0: ALFWorld ___ (paper prompting 4.1) · WebShop success ___ (paper 5.2)

## Notes and surprises

-
