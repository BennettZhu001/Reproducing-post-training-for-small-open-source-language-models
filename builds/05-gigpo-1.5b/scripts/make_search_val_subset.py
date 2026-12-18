"""Stratified subset of the Search-R1 test parquet, for cheap periodic validation.

The full test set has ~51.7k questions over 7 sources (NQ, TriviaQA, PopQA, HotpotQA, 2Wiki,
MuSiQue, Bamboogle). Validating on all of it every 50 steps costs hours at home. This keeps up to
--per_source rows of each source (all 125 of Bamboogle) with a fixed seed, so every run is scored
on the same questions. With 300 per source, the per-source standard error at 40% EM is
sqrt(.4*.6/300) = 2.8 pp. A last partial val batch is fine: the search env pads it.

    python scripts/make_search_val_subset.py --src ~/data/searchR1_processed_direct/test.parquet \
        --out ~/data/searchR1_processed_direct/test_sub300.parquet --per_source 300
"""
import argparse

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--per_source", type=int, default=300)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

df = pd.read_parquet(args.src)
parts = [g.sample(n=min(args.per_source, len(g)), random_state=args.seed) for _, g in df.groupby("data_source")]
sub = pd.concat(parts)
sub = sub.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
sub.to_parquet(args.out, index=False)
print(f"wrote {len(sub)} rows to {args.out}")
print(sub["data_source"].value_counts().to_string())
