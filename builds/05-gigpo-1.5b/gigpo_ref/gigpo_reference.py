"""Readable NumPy reference for GiGPO advantages.

Paper: Feng, Xue, Liu, An. "Group-in-Group Policy Optimization for LLM Agent Training",
NeurIPS 2025, arXiv:2505.10978. Code: github.com/langfengQ/verl-agent (gigpo/core_gigpo.py).

Why this file exists
--------------------
verl-agent computes GiGPO advantages inside a large trainer, mixed with tensor padding,
Ray and DataProto bookkeeping. This module recomputes them from a flat list of
step-samples. It has no torch, no padding and one function per paper equation, so each
component can be switched on or off and inspected on its own. `tests/test_gigpo_reference.py`
checks it number-for-number against the upstream code at the pinned commit.

Data model
----------
verl-agent does not train on trajectories. It trains on *step-samples*: one row per
(trajectory, step), whose prompt is the step's observation plus a short history and
whose response is the action text. Every row carries:

    group  - episode-group id ("uid"): the N trajectories that start from the same
             initial state (same ALFWorld game / WebShop goal / QA question).
    traj   - trajectory id ("traj_uid").
    t      - step index inside the trajectory (0-based).
    obs    - anchor observation: the raw env observation at step t, without history.
    reward - env reward r_t received *after* acting at step t.
    valid  - whether the action parsed to an admissible action.

All advantages below are per *row*. verl-agent broadcasts a row's scalar to every
response token of that row.

Upstream behaviours reproduced on purpose (each one is a switch, see `gigpo_advantage`):

1. Episode baseline over steps (`cross_steps=True`, upstream default). The episode-group
   mean and std are taken over *rows*, not trajectories, so a 50-step failure counts 50
   times and a 5-step success 5 times. Eq. 3 read literally (one value per trajectory)
   is `cross_steps=False`.
2. Invalid-action penalty applied *after* discounting. The penalty is subtracted from the
   offending row's episode score and from that row's step return. It is not propagated
   to earlier steps through gamma.
3. Singleton step groups get zero step advantage (the group mean is the sample itself).
4. std is the unbiased (ddof=1) std, and eps=1e-6 is added to it.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Hashable, List, Sequence

import numpy as np

EPS = 1e-6


@dataclass(frozen=True)
class StepSample:
    group: Hashable
    traj: Hashable
    t: int
    obs: Hashable
    reward: float
    valid: bool = True


# --------------------------------------------------------------------------- #
# Building blocks, one per paper equation                                      #
# --------------------------------------------------------------------------- #
def _traj_rows(samples: Sequence[StepSample]) -> Dict[Hashable, List[int]]:
    rows: Dict[Hashable, List[int]] = defaultdict(list)
    for i, s in enumerate(samples):
        rows[s.traj].append(i)
    for traj, idx in rows.items():
        idx.sort(key=lambda i: samples[i].t)
        ts = [samples[i].t for i in idx]
        if ts != list(range(len(ts))):
            raise ValueError(f"trajectory {traj!r} must have steps 0..T-1, got {ts}")
    return rows


def episode_return(samples: Sequence[StepSample]) -> np.ndarray:
    """R(tau): undiscounted sum of env rewards of the row's trajectory (same value on every row)."""
    out = np.zeros(len(samples))
    for idx in _traj_rows(samples).values():
        total = sum(samples[i].reward for i in idx)
        out[idx] = total
    return out


def discounted_return(samples: Sequence[StepSample], gamma: float) -> np.ndarray:
    """Eq. 5: R_t = sum_{k>=t} gamma^(k-t) r_k, computed backwards inside each trajectory."""
    out = np.zeros(len(samples))
    for idx in _traj_rows(samples).values():
        running = 0.0
        for i in reversed(idx):
            running = samples[i].reward + gamma * running
            out[i] = running
    return out


def _normalize(values: np.ndarray, keys: Sequence[Hashable], use_std: bool,
               singleton_mean_is_self: bool, member_mask: np.ndarray | None = None) -> np.ndarray:
    """(v - mean_g) / (std_g + eps) per group g, or (v - mean_g) when use_std=False.

    member_mask selects which rows contribute to the group statistics (all rows by default).
    Every row is normalized with its group's statistics.
    """
    member_mask = np.ones(len(values), bool) if member_mask is None else member_mask
    members: Dict[Hashable, List[float]] = defaultdict(list)
    for v, k, m in zip(values, keys, member_mask):
        if m:
            members[k].append(v)
    mean, std = {}, {}
    for k, vs in members.items():
        if len(vs) == 1:
            # Upstream quirk: the episode level uses mean=0, std=1 for a singleton group, while the
            # step level uses mean=v (so the advantage is 0). Both are reproduced here.
            mean[k] = vs[0] if singleton_mean_is_self else 0.0
            std[k] = 1.0
        else:
            mean[k] = float(np.mean(vs))
            std[k] = float(np.std(vs, ddof=1))
    out = np.array([v - mean[k] for v, k in zip(values, keys)])
    if use_std:
        out = np.array([o / (std[k] + EPS) for o, k in zip(out, keys)])
    return out


def episode_advantage(samples: Sequence[StepSample], use_std: bool = True, cross_steps: bool = True,
                      invalid_penalty: float = 0.0) -> np.ndarray:
    """Eq. 3, the episode relative advantage A^E (a GRPO-style group baseline over N trajectories)."""
    invalid = np.array([0.0 if s.valid else 1.0 for s in samples])
    score = episode_return(samples) - invalid_penalty * invalid
    groups = [s.group for s in samples]
    if cross_steps:
        mask = None  # every row votes: step-weighted baseline (upstream default)
    else:
        # One vote per trajectory: the first row seen for each (group, traj), as upstream does.
        seen, mask = set(), np.zeros(len(samples), bool)
        for i, s in enumerate(samples):
            if (s.group, s.traj) not in seen:
                seen.add((s.group, s.traj))
                mask[i] = True
    return _normalize(score, groups, use_std, singleton_mean_is_self=False, member_mask=mask)


def step_group_ids(samples: Sequence[StepSample]) -> List[Hashable]:
    """Eq. 6, anchor-state grouping: rows of the same episode group with an identical observation."""
    return [(s.group, s.obs) for s in samples]


def step_advantage(samples: Sequence[StepSample], gamma: float, use_std: bool = True,
                   invalid_penalty: float = 0.0) -> np.ndarray:
    """Eq. 7, the step relative advantage A^S of each action, inside its anchor-state group."""
    invalid = np.array([0.0 if s.valid else 1.0 for s in samples])
    ret = discounted_return(samples, gamma) - invalid_penalty * invalid
    return _normalize(ret, step_group_ids(samples), use_std, singleton_mean_is_self=True)


def gigpo_advantage(samples: Sequence[StepSample], gamma: float = 0.95, omega: float = 1.0,
                    mode: str = "mean_std_norm", cross_steps: bool = True,
                    invalid_penalty: float = 0.1, episode_w: float = 1.0) -> Dict[str, np.ndarray]:
    """Eq. 8: A = episode_w * A^E + omega * A^S. Returns every intermediate for inspection.

    mode: "mean_std_norm" (paper "w/ std", F_norm = std) or "mean_norm" (paper "w/o std", F_norm = 1).
    episode_w = 1 is the paper. episode_w = 0 is the "w/o episode-level" ablation.
    omega = 0 with mode="mean_std_norm" is exactly verl-agent's GRPO.
    """
    if mode not in ("mean_std_norm", "mean_norm"):
        raise ValueError(mode)
    use_std = mode == "mean_std_norm"
    a_e = episode_advantage(samples, use_std, cross_steps, invalid_penalty)
    a_s = step_advantage(samples, gamma, use_std, invalid_penalty)
    groups = step_group_ids(samples)
    sizes = defaultdict(int)
    for g in groups:
        sizes[g] += 1
    return {
        "episode_return": episode_return(samples),
        "discounted_return": discounted_return(samples, gamma),
        "step_group_size": np.array([sizes[g] for g in groups]),
        "A_E": a_e,
        "A_S": a_s,
        "A": episode_w * a_e + omega * a_s,
    }


def grpo_advantage(samples: Sequence[StepSample], use_std: bool = True, cross_steps: bool = True,
                   invalid_penalty: float = 0.1) -> np.ndarray:
    """verl-agent's multi-turn GRPO: the episode advantage alone, broadcast to every step of a trajectory."""
    return episode_advantage(samples, use_std, cross_steps, invalid_penalty)
