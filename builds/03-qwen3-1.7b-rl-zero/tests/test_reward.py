"""What each grader accepts. These cases are also a quick tour of why the verifier matters:
the two graders disagree in three systematic ways (symbolic equivalence, several boxes, no box),
and each disagreement is a reward the policy can learn to exploit or is denied."""

from __future__ import annotations

import pytest
from math_reward import compute_score, grade


@pytest.mark.parametrize(
    "response, truth",
    [
        ("... so the answer is $\\boxed{\\frac{1}{2}}$.", "\\frac{1}{2}"),
        ("\\boxed{\\dfrac{1}{2}}", "\\frac12"),  # lighteval normalises \dfrac and \frac12
        ("\\boxed{10}", "10"),
    ],
)
def test_both_graders_accept(response, truth):
    assert grade(response, truth) == {"lighteval": 1.0, "math_verify": 1.0}


@pytest.mark.parametrize(
    "response, truth",
    [
        ("\\boxed{7}", "5"),
        ("first try \\boxed{5}, wait, actually \\boxed{3}", "5"),
    ],
)
def test_both_graders_reject(response, truth):
    assert grade(response, truth) == {"lighteval": 0.0, "math_verify": 0.0}


def test_symbolic_equivalence_only_math_verify():
    # 0.25 vs 1/4: string match fails, SymPy says equal.
    # (lighteval does special-case 0.5 -> \frac{1}{2}, so 0.5 would pass both.)
    assert grade("\\boxed{0.25}", "\\frac{1}{4}") == {"lighteval": 0.0, "math_verify": 1.0}


def test_several_boxes_last_box_vs_set():
    # lighteval grades only the last box. math_verify reads all boxes as the set {3, 5},
    # which is not 5, so hedging across boxes earns nothing there.
    assert grade("first try \\boxed{3}, wait, actually \\boxed{5}", "5") == {"lighteval": 1.0, "math_verify": 0.0}


def test_no_box_only_math_verify():
    # math_verify falls back to the last plain expression; lighteval needs \boxed{}.
    assert grade("The answer is 12.", "12") == {"lighteval": 0.0, "math_verify": 1.0}


def test_compute_score_contract():
    out = compute_score("math500", "\\boxed{0.25}", "\\frac{1}{4}", extra_info={}, grader="lighteval")
    assert set(out) == {"score", "acc", "acc_lighteval", "acc_math_verify", "grader_disagree", "has_boxed"}
    assert out["score"] == out["acc"] == 0.0
    assert out["grader_disagree"] == 1.0
    assert compute_score("math500", "\\boxed{0.25}", "\\frac{1}{4}", grader="math_verify")["score"] == 1.0
    assert compute_score("math500", "\\boxed{0.25}", "\\frac{1}{4}", grader="union")["score"] == 1.0
    with pytest.raises(ValueError):
        compute_score("math500", "\\boxed{1}", "1", grader="exact")
