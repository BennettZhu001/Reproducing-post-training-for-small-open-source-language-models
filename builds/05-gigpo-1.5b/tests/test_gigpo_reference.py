"""Checks gigpo_ref against verl-agent's own GiGPO/GRPO code, and checks the ablation patch.

Run from builds/05-gigpo-1.5b:
    VERL_AGENT_DIR=~/work/verl-agent python -m pytest -q tests/

Needs numpy, torch and pytest. CPU torch is enough. VERL_AGENT_DIR must be a verl-agent
checkout at the pinned commit with patches/0001-gigpo-ablation-knobs.patch applied
(setup/01_install_verl_agent.sh does both). The upstream functions are loaded straight
from the source files with `ast`, so importing verl, Ray or vLLM is not needed.
"""
from __future__ import annotations

import ast
import os
import subprocess
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from gigpo_ref.gigpo_reference import StepSample, discounted_return, gigpo_advantage, grpo_advantage

VERL_AGENT_DIR = Path(os.environ.get("VERL_AGENT_DIR", "~/work/verl-agent")).expanduser()
pytestmark = pytest.mark.skipif(not (VERL_AGENT_DIR / "gigpo" / "core_gigpo.py").exists(),
                                reason=f"verl-agent checkout not found at {VERL_AGENT_DIR}")

GAMMA, PENALTY, L = 0.95, 0.1, 6  # L = padded response length used for the fake token tensors


# --------------------------------------------------------------------------- #
# Load upstream functions without importing verl                               #
# --------------------------------------------------------------------------- #
def _load(source: str, names: set) -> dict:
    tree = ast.parse(source)
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    ns = {"np": np, "torch": torch, "defaultdict": defaultdict, "Counter": Counter, "uuid": __import__("uuid"),
          "SequenceMatcher": SequenceMatcher, "DataProto": object, "List": list, "Dict": dict, "Any": object,
          "Sequence": list, "Tuple": tuple}
    exec(compile(ast.Module(body=keep, type_ignores=[]), "<upstream>", "exec"), ns)
    return ns


GIGPO_FUNCS = {"to_hashable", "summarize_group_size", "are_similar", "compute_step_discounted_returns",
               "compute_gigpo_outcome_advantage", "episode_norm_reward", "build_step_group", "step_norm_reward"}


@pytest.fixture(scope="module")
def patched():
    return _load((VERL_AGENT_DIR / "gigpo" / "core_gigpo.py").read_text(), GIGPO_FUNCS)


@pytest.fixture(scope="module")
def original():
    src = subprocess.run(["git", "-C", str(VERL_AGENT_DIR), "show", "HEAD:gigpo/core_gigpo.py"],
                         check=True, capture_output=True, text=True).stdout
    return _load(src, GIGPO_FUNCS)


@pytest.fixture(scope="module")
def grpo():
    src = (VERL_AGENT_DIR / "verl" / "trainer" / "ppo" / "core_algos.py").read_text()
    return _load(src, {"compute_grpo_outcome_advantage"})["compute_grpo_outcome_advantage"]


# --------------------------------------------------------------------------- #
# Synthetic batches shaped like verl-agent's step-level batch                  #
# --------------------------------------------------------------------------- #
def random_batch(seed: int, n_groups=4, n=8, max_steps=12, n_obs=5, p_success=0.4, p_invalid=0.15):
    rng = np.random.default_rng(seed)
    samples = []
    for g in range(n_groups):
        for k in range(n):
            T = int(rng.integers(1, max_steps + 1))
            win = rng.random() < p_success
            for t in range(T):
                obs = "start" if t == 0 else f"obs{int(rng.integers(n_obs))}"
                r = 10.0 if (win and t == T - 1) else 0.0
                samples.append(StepSample(f"g{g}", f"g{g}-k{k}", t, obs, r, bool(rng.random() > p_invalid)))
    # Rows come out of the rollout loop env-major and time-ordered, which is the order
    # compute_step_discounted_returns relies on. balance_batch shuffles them later.
    return samples


def upstream_inputs(samples):
    bs = len(samples)
    rng = np.random.default_rng(0)
    valid_len = rng.integers(1, L + 1, size=bs)
    response_mask = torch.zeros(bs, L)
    for i, v in enumerate(valid_len):
        response_mask[i, :v] = 1
    # Fake DataProto for compute_step_discounted_returns (it only reads these fields).
    class FakeBatch:
        non_tensor_batch = {
            "rewards": np.array([s.reward for s in samples], dtype=object),
            "traj_uid": np.array([s.traj for s in samples], dtype=object),
            "active_masks": np.array([True] * bs, dtype=object),
        }
        batch = {"input_ids": torch.zeros(bs, 1)}
    ep_ret = {}
    for s in samples:
        ep_ret[s.traj] = ep_ret.get(s.traj, 0.0) + s.reward
    invalid = torch.tensor([0.0 if s.valid else 1.0 for s in samples])
    token_level_rewards = torch.zeros(bs, L)
    for i, s in enumerate(samples):  # EpisodeRewardManager + apply_invalid_action_penalty
        token_level_rewards[i, valid_len[i] - 1] = ep_ret[s.traj] - PENALTY * invalid[i]
    return dict(
        fake_batch=FakeBatch(),
        token_level_rewards=token_level_rewards,
        response_mask=response_mask,
        anchor_obs=np.array([s.obs for s in samples], dtype=object),
        index=np.array([s.group for s in samples], dtype=object),
        traj_index=np.array([s.traj for s in samples], dtype=object),
        invalid=invalid,
    )


def upstream_gigpo(fns, samples, perm=None, **kw):
    """Mimic the trainer: discounted returns on time-ordered rows, then penalty, then the
    balance_batch shuffle (perm), then the advantage. Returns (advantages, mask) in perm order."""
    u = upstream_inputs(samples)
    step_rewards = fns["compute_step_discounted_returns"](u["fake_batch"], GAMMA) - PENALTY * u["invalid"]
    perm = np.arange(len(samples)) if perm is None else perm
    adv, _ = fns["compute_gigpo_outcome_advantage"](
        token_level_rewards=u["token_level_rewards"][perm], step_rewards=step_rewards[perm],
        response_mask=u["response_mask"][perm], anchor_obs=u["anchor_obs"][perm], index=u["index"][perm],
        traj_index=u["traj_index"][perm], **kw)
    return adv, u["response_mask"][perm]


def per_row(adv, mask):
    """Every response token of a row carries the same advantage; return that scalar per row."""
    vals = []
    for a, m in zip(adv, mask):
        row = a[m.bool()]
        assert torch.allclose(row, row[0].expand_as(row)), "advantage must be constant over a row's tokens"
        vals.append(row[0].item())
    return np.array(vals)


# --------------------------------------------------------------------------- #
# Tests                                                                         #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("seed", range(5))
def test_discounted_returns_match_upstream(original, seed):
    samples = random_batch(seed)
    up = original["compute_step_discounted_returns"](upstream_inputs(samples)["fake_batch"], GAMMA).numpy()
    np.testing.assert_allclose(up, discounted_return(samples, GAMMA), rtol=1e-6, atol=1e-5)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("mode", ["mean_std_norm", "mean_norm"])
def test_patch_defaults_are_bitwise_upstream(original, patched, seed, mode):
    samples = random_batch(seed)
    a_orig, _ = upstream_gigpo(original, samples, mode=mode)
    a_patch, _ = upstream_gigpo(patched, samples, mode=mode)
    assert torch.equal(a_orig, a_patch)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("mode", ["mean_std_norm", "mean_norm"])
@pytest.mark.parametrize("omega,episode_w,cross_steps", [(1.0, 1.0, True), (0.6, 1.0, True), (0.0, 1.0, True),
                                                         (1.0, 0.0, True), (1.0, 1.0, False)])
def test_reference_matches_upstream(patched, seed, mode, omega, episode_w, cross_steps):
    """fp64_group_stats=True removes float32 tie noise, so upstream and the float64 reference agree exactly."""
    samples = random_batch(seed)
    perm = np.random.default_rng(100 + seed).permutation(len(samples))  # balance_batch shuffle
    adv, mask = upstream_gigpo(patched, samples, perm, mode=mode, step_advantage_w=omega, episode_advantage_w=episode_w,
                               compute_mean_std_cross_steps=cross_steps, fp64_group_stats=True)
    ref = gigpo_advantage([samples[i] for i in perm], gamma=GAMMA, omega=omega, mode=mode, cross_steps=cross_steps,
                          invalid_penalty=PENALTY, episode_w=episode_w)["A"]
    np.testing.assert_allclose(per_row(adv, mask), ref, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("seed", range(5))
def test_gigpo_omega0_is_exactly_verl_agent_grpo(original, grpo, seed):
    samples = random_batch(seed)
    a_gigpo, mask = upstream_gigpo(original, samples, mode="mean_std_norm", step_advantage_w=0.0)
    u = upstream_inputs(samples)
    a_grpo, _ = grpo(token_level_rewards=u["token_level_rewards"], response_mask=u["response_mask"],
                     index=u["index"], traj_index=u["traj_index"], norm_adv_by_std_in_grpo=True)
    assert torch.equal(a_gigpo, a_grpo)
    np.testing.assert_allclose(per_row(a_grpo, mask), grpo_advantage(samples, invalid_penalty=PENALTY),
                               rtol=1e-4, atol=1e-4)


def test_float32_tie_noise_in_upstream_step_norm(original, patched):
    """A step group whose members share one non-representable return should get A^S = 0.

    Upstream float32 statistics give a spurious, identical advantage to every member instead.
    Three trajectories reach the same state five steps before winning, so
    R_t = 10 * 0.95**5 = 7.7378... for all three.
    """
    v = torch.tensor([10 * 0.95 ** 5] * 3, dtype=torch.float32)
    mask = torch.ones(3, 1)
    ids = np.array(["s", "s", "s"], dtype=object)
    noisy = original["step_norm_reward"](v, mask, ids, remove_std=False)[:, 0]
    clean = patched["step_norm_reward"](v, mask, ids, remove_std=False, fp64=True)[:, 0]
    assert torch.all(clean == 0)
    assert torch.all(noisy.abs() > 0.1), noisy  # about -0.30 for every member
    # mean_norm (no division by std) keeps the noise at float32 rounding level.
    assert original["step_norm_reward"](v, mask, ids, remove_std=True).abs().max() < 1e-5


def test_singleton_step_group_has_zero_step_advantage():
    s = [StepSample("g", "a", 0, "x", 10.0), StepSample("g", "b", 0, "y", 0.0)]
    out = gigpo_advantage(s, mode="mean_std_norm")
    assert np.all(out["A_S"] == 0.0) and np.all(out["step_group_size"] == 1)


def test_invalid_penalty_is_not_discounted_backwards():
    s = [StepSample("g", "a", 0, "x", 0.0), StepSample("g", "a", 1, "y", 0.0, valid=False),
         StepSample("g", "a", 2, "z", 10.0)]
    # Only row t=1 carries the -0.1. Row t=0 keeps the plain discounted return 10 * 0.95**2.
    np.testing.assert_allclose(discounted_return(s, 0.95), [9.025, 9.5, 10.0])


def test_step_weighted_baseline_balances_the_batch():
    """With cross_steps=True the per-row episode advantages sum to zero in every group, so the batch has no net push.

    With the per-trajectory baseline they do not when failures are longer than successes.
    """
    from gigpo_ref.worked_example import example_batch
    s = example_batch()
    a_cross = gigpo_advantage(s, omega=0.0, mode="mean_norm", invalid_penalty=0.0)["A"]
    a_traj = gigpo_advantage(s, omega=0.0, mode="mean_norm", invalid_penalty=0.0, cross_steps=False)["A"]
    assert abs(a_cross.sum()) < 1e-9
    assert a_traj.sum() < -1.0
