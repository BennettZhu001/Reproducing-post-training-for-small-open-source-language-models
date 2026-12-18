"""The eval metrics against brute force and against a simulation of verl's bootstrap."""

from __future__ import annotations

from itertools import combinations
from math import comb

import numpy as np
import pytest
from metrics import best_at_n_verl, ks_for, pass_at_k, summarize


@pytest.mark.parametrize("n", [1, 2, 4, 8])
def test_pass_at_k_matches_enumeration(n):
    # pass@k = P(a uniformly random k-subset of the n samples contains a correct one)
    for c in range(n + 1):
        samples = [1] * c + [0] * (n - c)
        for k in range(1, n + 1):
            subsets = list(combinations(range(n), k))
            brute = sum(any(samples[i] for i in s) for s in subsets) / len(subsets)
            assert pass_at_k(n, c, k) == pytest.approx(brute)
            assert pass_at_k(n, c, k) == pytest.approx(1 - comb(n - c, k) / comb(n, k))


def test_pass_at_1_is_accuracy_and_pass_at_n_is_any_correct():
    assert pass_at_k(8, 3, 1) == pytest.approx(3 / 8)
    assert pass_at_k(8, 1, 8) == 1.0
    assert pass_at_k(8, 0, 8) == 0.0


def test_best_at_n_matches_verl_bootstrap_simulation():
    # verl: draw n indices with replacement from the n samples, take the max, average over draws
    rng = np.random.default_rng(0)
    n = 8
    for c in range(n + 1):
        samples = np.array([1] * c + [0] * (n - c))
        draws = samples[rng.integers(0, n, size=(200_000, n))].max(axis=1).mean()
        assert best_at_n_verl(n, c) == pytest.approx(draws, abs=5e-3)


def test_best_at_n_is_biased_low_against_pass_at_n():
    # one correct sample out of 8: pass@8 is 1, verl's best@8 expects 1 - (7/8)^8 ~= 0.656
    assert best_at_n_verl(8, 1) == pytest.approx(1 - (7 / 8) ** 8)
    assert all(best_at_n_verl(8, c) <= pass_at_k(8, c, 8) for c in range(9))


def test_ks_grid():
    assert ks_for(8) == [1, 2, 4, 8]
    assert ks_for(6) == [1, 2, 4, 6]
    assert ks_for(1) == [1]


def test_summarize_toy_benchmark():
    # 4 problems x 8 samples: always right, never right, 1/8 right, 4/8 right
    correct = np.array([[1] * 8, [0] * 8, [1] + [0] * 7, [1] * 4 + [0] * 4])
    s = summarize(correct)
    assert s["problems"] == 4
    assert s["acc@8"] == pytest.approx(100 * (1 + 0 + 1 / 8 + 0.5) / 4)
    assert s["pass@1"] == pytest.approx(s["acc@8"])
    assert s["pass@8"] == pytest.approx(75.0)
    assert s["best@8_verl"] < s["pass@8"]
    lo, hi = s["acc@8_ci95"]
    assert lo <= s["acc@8"] <= hi
