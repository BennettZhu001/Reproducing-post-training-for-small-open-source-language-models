"""Sampling metrics for n responses per problem. Pure numpy, unit-tested in tests/.

For one problem with n samples of which c are correct:

  acc@n     c / n. The paper's "Acc@8" and verl's mean@n. Unbiased estimate of pass@1.
  pass@k    1 - C(n-c, k) / C(n, k). Unbiased estimate of "at least one of k fresh samples is
            correct" (Chen et al. 2021). With k = n it is just 1[c > 0].
  best@n    verl's validation "best@n/mean": draws n samples WITH replacement from the same n and
            takes the max, so its expected value is 1 - (1 - c/n)^n. It is biased low against pass@n:
            c = 1, n = 8 gives 0.66, not 1.0. If the paper's Pass@8 came from verl's validation
            logs (likely, since it validated inside verl), this is the number to compare with.

Benchmark scores average these over problems. Confidence intervals resample problems, since the
problems, not the samples, are the scarce unit: AIME has 30.
"""

from __future__ import annotations

import numpy as np


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k for one problem (Chen et al. 2021, numerically stable product form)."""
    if not 0 <= c <= n or not 1 <= k <= n:
        raise ValueError(f"need 0 <= c <= n and 1 <= k <= n, got n={n} c={c} k={k}")
    if n - c < k:
        return 1.0
    return float(1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))


def best_at_n_verl(n: int, c: int) -> float:
    """Expected value of verl's bootstrap best@n for one problem."""
    return float(1.0 - (1.0 - c / n) ** n)


def ks_for(n: int) -> list[int]:
    """1, 2, 4, ... up to n, always including n (same grid as verl's validation metrics)."""
    ks, k = [], 1
    while k < n:
        ks.append(k)
        k *= 2
    ks.append(n)
    return ks


def bootstrap_ci(values: np.ndarray, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Percentile CI for the mean of per-problem values, resampling problems with replacement."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def summarize(correct: np.ndarray, seed: int = 0) -> dict[str, float]:
    """Benchmark metrics from a [problems x n] 0/1 matrix. All scores in percent."""
    correct = np.asarray(correct, dtype=float)
    n_problems, n = correct.shape
    c = correct.sum(axis=1).astype(int)
    per_problem_acc = c / n
    lo, hi = bootstrap_ci(per_problem_acc, seed=seed)
    out = {
        "problems": n_problems,
        "samples_per_problem": n,
        f"acc@{n}": 100 * per_problem_acc.mean(),
        f"acc@{n}_ci95": [100 * lo, 100 * hi],
        f"best@{n}_verl": 100 * float(np.mean([best_at_n_verl(n, ci) for ci in c])),
    }
    for k in ks_for(n):
        out[f"pass@{k}"] = 100 * float(np.mean([pass_at_k(n, ci, k) for ci in c]))
    return out
