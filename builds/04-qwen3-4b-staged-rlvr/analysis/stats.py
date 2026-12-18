"""Statistics for comparing runs that differ in one knob.

Three sources of noise sit between "variant beat control by 2 points" and "the knob works":

1. Which problems are in the benchmark (between-problem variance). PAIRED comparisons on the same
   problems remove it, which is why eval files keep per-problem scores.
2. Which samples were drawn at eval time (within-problem variance). avg@n with larger n shrinks it.
3. Which training run you happened to get (seed variance: data order, rollout sampling, LoRA init).
   Only re-running the same config with another seed measures it: that is what A0_s2/A0_s3 are for.

The paired SE covers 1 and 2. The seed floor covers 3. The verdict rule below needs a difference
to clear both: |delta| > 2 * max(paired SE, seed floor).
"""

from __future__ import annotations

import json
import math
import os
import random
from itertools import combinations


def load_eval(path: str) -> dict[str, float]:
    """{problem id: mean score over samples} from an eval/run_eval.py benchmark JSON."""
    with open(path) as f:
        res = json.load(f)
    return {p["id"]: sum(p["scores"]) / len(p["scores"]) for p in res["per_problem"]}


def mean_se(xs: list[float]) -> tuple[float, float]:
    n = len(xs)
    mu = sum(xs) / n
    if n < 2:
        return mu, float("nan")
    var = sum((x - mu) ** 2 for x in xs) / (n - 1)
    return mu, math.sqrt(var / n)


def paired_diff(variant: dict[str, float], control: dict[str, float], n_boot: int = 5000, seed: int = 0) -> dict:
    """Variant minus control on the problems both were scored on.

    Returns the mean difference, its paired standard error, a percentile-bootstrap 95% CI, and how
    much pairing helped (unpaired SE / paired SE): typically 1.5-3x on math benchmarks.
    """
    ids = sorted(set(variant) & set(control))
    if not ids:
        raise ValueError("no common problems")
    d = [variant[i] - control[i] for i in ids]
    mu, se = mean_se(d)
    rng = random.Random(seed)
    n = len(d)
    boots = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo, hi = boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]
    _, se_v = mean_se([variant[i] for i in ids])
    _, se_c = mean_se([control[i] for i in ids])
    unpaired = math.sqrt(se_v**2 + se_c**2)
    return {"delta": mu, "se": se, "ci95": (lo, hi), "n": n, "unpaired_se": unpaired, "pairing_gain": unpaired / se if se > 0 else float("inf")}


def seed_floor(seed_runs: list[dict[str, float]]) -> dict:
    """Noise floor from runs that differ ONLY in seed.

    Each pair of seed runs gives a paired difference whose true value is 0, so the RMS of those
    differences estimates the spread of a difference between two runs under the null. With 2-3
    seeds this estimate is itself rough (1-3 pairs); report it, do not over-trust it.
    """
    if len(seed_runs) < 2:
        return {"floor": float("nan"), "pairs": 0}
    diffs = [paired_diff(a, b, n_boot=200)["delta"] for a, b in combinations(seed_runs, 2)]
    return {"floor": math.sqrt(sum(x * x for x in diffs) / len(diffs)), "pairs": len(diffs), "diffs": diffs}


def verdict(delta: float, se: float, floor: float) -> str:
    bar = 2 * max(se, floor if not math.isnan(floor) else 0.0)
    if abs(delta) <= bar:
        return "within noise"
    return "better" if delta > 0 else "worse"


def compare_runs(variant_dir: str, control_dir: str, bench: str, seed_dirs: list[str] | None = None, suite: str = "full") -> dict:
    def p(d):
        return os.path.join(d, "eval", suite, f"{bench}.json")

    out = paired_diff(load_eval(p(variant_dir)), load_eval(p(control_dir)))
    floor = seed_floor([load_eval(p(s)) for s in seed_dirs])["floor"] if seed_dirs else float("nan")
    out.update({"seed_floor": floor, "verdict": verdict(out["delta"], out["se"], floor)})
    return out
