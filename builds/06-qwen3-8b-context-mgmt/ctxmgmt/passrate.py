"""Pass-rate filtering of the BrowseComp-Plus training split (Day 1 gate).

GRPO learns nothing from a prompt whose 8 samples all get the same reward:
the group-normalized advantage is zero for every token. With Qwen3-8B on
BrowseComp-Plus most prompts are all-zero, so we measure each training
prompt's pass rate with k sampled runs of the zero-shot policy and keep the
informative ones.

For a prompt with true pass rate p and group size G, the chance that a GRPO
group carries signal is 1 - p^G - (1-p)^G. `expected_informative` uses that to
say how many useful groups a step will see.

Usage (k result files from eval_bc.py on data/bc_train.parquet, sampling on):
  python -m ctxmgmt.passrate --results "runs/passrate/run*/results_*.json" \
      --train data/bc_train.parquet --out data/bc_train_filtered.parquet --lo 0.05 --hi 0.95
"""

from __future__ import annotations

import argparse
import glob
import json
from collections import defaultdict
from pathlib import Path

from .analysis import load_results


def pass_rates(runs: list[dict[str, dict]]) -> dict[str, float]:
    """Mean score per instance over the runs that contain it."""
    acc: dict[str, list[float]] = defaultdict(list)
    for r in runs:
        for q, v in r.items():
            acc[q].append(v["score"])
    return {q: sum(v) / len(v) for q, v in acc.items()}


def informative_prob(p: float, group: int = 8) -> float:
    """P(a GRPO group of size `group` has at least one success and one failure)."""
    return 1.0 - p**group - (1.0 - p) ** group


def select(rates: dict[str, float], lo: float = 0.05, hi: float = 0.95) -> list[str]:
    """Keep prompts the policy sometimes, but not always, solves."""
    return sorted(q for q, p in rates.items() if lo <= p <= hi)


def gate_report(rates: dict[str, float], kept: list[str], group: int = 8, min_kept: int = 150) -> dict:
    n = len(rates)
    hist = defaultdict(int)
    for p in rates.values():
        hist[min(int(p * 10), 9)] += 1
    exp_inf = sum(informative_prob(p, group) for p in rates.values())
    return {
        "n_prompts": n,
        "n_kept": len(kept),
        "mean_pass_rate": sum(rates.values()) / n if n else 0.0,
        "expected_informative_groups_all": exp_inf,
        "pass_rate_histogram_deciles": [hist[i] for i in range(10)],
        "gate_passed": len(kept) >= min_kept,
        "gate_rule": f"keep >= {min_kept} prompts with pass rate in range; otherwise see docs/README fallback",
    }


def filter_parquet(train_path: str, out_path: str, keep: list[str]) -> int:
    import pandas as pd  # verl env has pandas + pyarrow

    df = pd.read_parquet(train_path)
    ids = df["extra_info"].apply(lambda e: str((e or {}).get("instance_id", "unknown")))
    out = df[ids.isin(set(keep))].reset_index(drop=True)
    out.to_parquet(out_path)
    return len(out)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True, help="glob of eval_bc.py result files on the train split")
    ap.add_argument("--train", help="train parquet to filter")
    ap.add_argument("--out", help="filtered parquet to write")
    ap.add_argument("--lo", type=float, default=0.05)
    ap.add_argument("--hi", type=float, default=0.95)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--min-kept", type=int, default=150)
    args = ap.parse_args(argv)
    files = sorted(glob.glob(args.results))
    if not files:
        raise SystemExit(f"no result files match {args.results!r}")
    rates = pass_rates([load_results(f) for f in files])
    kept = select(rates, args.lo, args.hi)
    report = gate_report(rates, kept, args.group, args.min_kept)
    report["k_runs"] = len(files)
    print(json.dumps(report, indent=2))
    if args.train and args.out:
        n = filter_parquet(args.train, args.out, kept)
        print(f"wrote {n} rows to {args.out}")
        Path(args.out).with_suffix(".passrates.json").write_text(json.dumps(rates, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
