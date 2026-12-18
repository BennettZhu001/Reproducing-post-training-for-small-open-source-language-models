"""Worked example for docs/gigpo_math.md. Run: python -m gigpo_ref.worked_example (from builds/05-gigpo-1.5b).

One ALFWorld-like episode group (same game, N=4 rollouts) with a shared "fork" state:

    s0 = "kitchen start"        every trajectory starts here
    s1 = "at fridge 1"          trajectories A, B and C reach it, then they diverge
    A: s0 -> s1 -> (open fridge) -> s2 -> (take, success)          3 steps, R = 10
    B: s0 -> s1 -> (go to sink)  -> s3 -> (wander) -> s4 -> fail    4 steps, R = 0 (truncated)
    C: s0 -> s1 -> (open fridge) -> s2 -> (invalid "fly") -> s2 -> (take, success)
                                                                     4 steps, R = 10, one invalid
    D: s0 -> (go to sink) -> s3 -> (bad action) -> s4 -> (go to sink) -> s3 -> ... -> fail
                                                                     6 steps, R = 0 (hits max_steps=6)

Rewards are verl-agent's ALFWorld rule: 10 at the winning step, 0 otherwise, with -0.1 for
an invalid action. The step counts are tiny so that every number can be checked by hand.
Failures run longer than successes (as in ALFWorld, where failures hit max_steps), which is
what makes the step-weighted and per-trajectory baselines differ.
"""
from __future__ import annotations

import numpy as np

from gigpo_ref.gigpo_reference import StepSample, gigpo_advantage


def example_batch():
    S = StepSample
    return [
        # trajectory A: success in 3 steps
        S("g", "A", 0, "kitchen start", 0.0), S("g", "A", 1, "at fridge 1", 0.0), S("g", "A", 2, "fridge open", 10.0),
        # trajectory B: diverges at the fridge, fails
        S("g", "B", 0, "kitchen start", 0.0), S("g", "B", 1, "at fridge 1", 0.0), S("g", "B", 2, "at sink 1", 0.0),
        S("g", "B", 3, "nothing happens", 0.0),
        # trajectory C: success with one wasted invalid step
        S("g", "C", 0, "kitchen start", 0.0), S("g", "C", 1, "at fridge 1", 0.0), S("g", "C", 2, "fridge open", 0.0, valid=False),
        S("g", "C", 3, "fridge open", 10.0),
        # trajectory D: goes to the sink immediately, fails
        S("g", "D", 0, "kitchen start", 0.0), S("g", "D", 1, "at sink 1", 0.0), S("g", "D", 2, "nothing happens", 0.0),
        S("g", "D", 3, "at sink 1", 0.0), S("g", "D", 4, "nothing happens", 0.0), S("g", "D", 5, "nothing happens", 0.0),
    ]


def table(samples, out, title):
    lines = [f"**{title}**", "",
             "| traj | t | anchor obs | r_t | valid | R(tau) | R_t (gamma=0.95) | step-group size | A^E | A^S | A = A^E + omega*A^S |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, s in enumerate(samples):
        lines.append(
            f"| {s.traj} | {s.t} | {s.obs} | {s.reward:g} | {'y' if s.valid else 'n'} | {out['episode_return'][i]:g} | "
            f"{out['discounted_return'][i]:.3f} | {out['step_group_size'][i]} | {out['A_E'][i]:+.3f} | "
            f"{out['A_S'][i]:+.3f} | {out['A'][i]:+.3f} |")
    return "\n".join(lines)


def main():
    samples = example_batch()
    np.set_printoptions(precision=3, suppress=True)
    cfgs = [
        ("Paper default (ALFWorld): mean_std_norm, omega=1, step-weighted baseline",
         dict(mode="mean_std_norm", omega=1.0)),
        ("Paper default (WebShop): mean_norm (w/o std), omega=1", dict(mode="mean_norm", omega=1.0)),
        ("omega=0, which is exactly verl-agent GRPO", dict(mode="mean_std_norm", omega=0.0)),
        ("Per-trajectory baseline (Eq. 3 literally, cross_steps=False)",
         dict(mode="mean_std_norm", omega=1.0, cross_steps=False)),
    ]
    for title, kw in cfgs:
        out = gigpo_advantage(samples, gamma=0.95, invalid_penalty=0.1, **kw)
        print(table(samples, out, title))
        # Net "push" of the batch: sum of advantages over rows (all tokens get the row's value).
        print(f"\nsum over rows of A^E = {out['A_E'].sum():+.3f}; sum over rows of A = {out['A'].sum():+.3f}\n")


if __name__ == "__main__":
    main()
