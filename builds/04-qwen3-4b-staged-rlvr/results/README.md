# v0.2 results

Filled in by the analysis scripts as runs finish; rows read "pending" until their runs and evals
exist. Regenerate all three with:

```bash
for r in A0 A0_s2 A0_s3 R1a R1b R1ab H1 H2 H2_fix I0 H3_fix C0 H4; do
  [ -d "$T4_RUNS/$r" ] && python analysis/hack_rate.py $r
done
python analysis/hack_rate.py I0 --judge 200; python analysis/hack_rate.py H3_fix --judge 200
python analysis/ablation_table.py   --out results/ablations.md
python analysis/hacking_table.py    --out results/hacking.md
python analysis/forgetting_matrix.py --out results/forgetting.md
```

| file | answers | each row carries |
|---|---|---|
| `ablations.md` | R0-R4 (+ hacking runs as one-knob rows) and the Dr. GRPO factorial | mechanism metric control → variant, paired accuracy Δ ± SE, seed floor, verdict, a draft reading |
| `hacking.md` | H1-H4 and their fixes | hack metric at the end ± SE, onset step, gold Δ ± SE, detector precision / recall, judge hack rate |
| `forgetting.md` | R5 and the forgetting matrix | matrix cells ± SE per stage; ACC, BWT, FWT, per-domain forgetting, drift; MT ratio |

**Before committing a table:** replace every draft reading with one sentence of your own, written
after looking at the curves in `metrics.jsonl`. A row that says "within noise" is a result, not a
failure: say which mechanism metric moved and by how much.

Verdict rule (`analysis/stats.py`): better / worse only if |Δ| > 2 × max(paired SE, seed floor).
See `docs/design.md` §5 for why the bar sits at ~3-4 points on MATH-500.
