"""Continual-learning metrics for a sequence of RL stages.

Notation (Lopez-Paz & Ranzato 2017; Chaudhry et al. 2018). Tasks are trained
in the order t_1..t_T. R[i][j] is the success rate on task j measured after
phase i (phase 0 = the base model, before any training).

  ACC  = mean_j R[T][j]                                   final average
  BWT  = mean_{j<T} (R[T][j] - R[j][j])                    backward transfer (<0 means forgetting)
  FWT  = mean_{j>=2} (R[j-1][j] - R[0][j])                 forward transfer (zero-shot gain from earlier tasks)
  F    = mean_{j<T} (max_{1<=l<T} R[l][j] - R[T][j])       forgetting from each task's best point
  PLAS = mean_j (R*[j] - R[j][j])                         intransigence vs single-task experts R*, if given
  ratio = ACC_continual / ACC_multitask                   the Paper 1 headline number

Each metric is computed per seed, then reported as mean and standard error
over seeds. Within one seed, a success rate over n episodes has binomial SE
sqrt(p(1-p)/n) (ALFWorld's 128 episodes: about 4 points at p=0.5); `episode_se`
returns it so you can see whether seeds or episodes dominate the noise.
"""

from __future__ import annotations

import math
from statistics import mean, stdev
from typing import Mapping, Sequence

Matrix = Sequence[Mapping[str, float]]  # R[phase][task], phase 0 = base


def _check(R: Matrix, order: Sequence[str]) -> None:
    if len(R) != len(order) + 1:
        raise ValueError(f"need {len(order) + 1} phases (base + one per task), got {len(R)}")
    for i, row in enumerate(R):
        missing = [t for t in order if t not in row]
        if missing:
            raise ValueError(f"phase {i} is missing tasks {missing}")


def acc(R: Matrix, order: Sequence[str]) -> float:
    return mean(R[-1][t] for t in order)


def bwt(R: Matrix, order: Sequence[str]) -> float:
    _check(R, order)
    T = len(order)
    if T < 2:
        return 0.0
    return mean(R[T][order[j]] - R[j + 1][order[j]] for j in range(T - 1))


def fwt(R: Matrix, order: Sequence[str]) -> float:
    _check(R, order)
    T = len(order)
    if T < 2:
        return 0.0
    return mean(R[j][order[j]] - R[0][order[j]] for j in range(1, T))


def forgetting(R: Matrix, order: Sequence[str]) -> float:
    _check(R, order)
    T = len(order)
    if T < 2:
        return 0.0
    return mean(max(R[l][order[j]] for l in range(1, T)) - R[T][order[j]] for j in range(T - 1))


def intransigence(R: Matrix, order: Sequence[str], experts: Mapping[str, float]) -> float:
    _check(R, order)
    return mean(experts[t] - R[j + 1][t] for j, t in enumerate(order))


def episode_se(p: float, n_episodes: int) -> float:
    return math.sqrt(max(p * (1 - p), 0.0) / n_episodes) if n_episodes else float("nan")


def summarize_seeds(per_seed: Sequence[Mapping[str, float]]) -> dict[str, tuple[float, float]]:
    """{metric: (mean, SE over seeds)}; SE is nan with one seed."""
    keys = per_seed[0].keys()
    out = {}
    for k in keys:
        xs = [s[k] for s in per_seed]
        out[k] = (mean(xs), stdev(xs) / math.sqrt(len(xs)) if len(xs) > 1 else float("nan"))
    return out


def continual_report(seq_runs: Sequence[Matrix], order: Sequence[str],
                     joint_final: Sequence[Mapping[str, float]] | None = None,
                     experts: Mapping[str, float] | None = None) -> dict[str, tuple[float, float]]:
    """Metrics for one sequential condition over seeds, plus the ratio to the multitask run.

    seq_runs:    one R matrix per seed.
    joint_final: final per-task success of the multitask condition, one dict per seed.
                 Seeds are paired by index when both lists have the same length.
    """
    per_seed = []
    for i, R in enumerate(seq_runs):
        row = {"ACC": acc(R, order), "BWT": bwt(R, order), "FWT": fwt(R, order), "F": forgetting(R, order)}
        if experts:
            row["PLAS"] = intransigence(R, order, experts)
        if joint_final:
            j = joint_final[i] if len(joint_final) == len(seq_runs) else {t: mean(d[t] for d in joint_final) for t in order}
            acc_joint = mean(j[t] for t in order)
            row["ACC_joint"] = acc_joint
            row["ratio"] = row["ACC"] / acc_joint if acc_joint > 0 else float("nan")
        per_seed.append(row)
    return summarize_seeds(per_seed)


def matrix_markdown(R: Matrix, order: Sequence[str], phase_names: Sequence[str] | None = None) -> str:
    names = list(phase_names or ["base"] + [f"after {t}" for t in order])
    lines = ["| phase | " + " | ".join(order) + " |", "|---|" + "---:|" * len(order)]
    for name, row in zip(names, R):
        lines.append(f"| {name} | " + " | ".join(f"{100 * row[t]:.1f}" for t in order) + " |")
    return "\n".join(lines)
