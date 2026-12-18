"""Binary math reward shared by training, in-trainer validation and standalone eval.

verl calls ``compute_score(data_source, solution_str, ground_truth, extra_info, **reward_kwargs)``
once per sampled response. We grade every response with two verifiers and pick one as the
reward, so the effect of the verifier can be measured instead of guessed:

* ``lighteval``: verl's built-in ``math_reward`` (last ``\\boxed{}`` + lm-eval-harness string
  normalisation). verl routes ``DigitalLearningGmbH/MATH-lighteval`` to this scorer by default,
  so it is the most likely reward of the reference paper. Strict: ``0.5`` vs ``\\frac12`` fails.
* ``math_verify``: verl's wrapper around Hugging Face Math-Verify (symbolic equivalence via
  SymPy, run in a subprocess pool with a timeout). More lenient, the usual eval grader in 2025-26
  papers.
* ``union``: correct if either grader says so.

Both scores are always logged (``acc_lighteval``, ``acc_math_verify``, ``grader_disagree``), so a
run trained on one grader still shows how the other would have scored it.
"""

from __future__ import annotations

from verl.utils.reward_score import math_reward as _lighteval
from verl.utils.reward_score import math_verify as _math_verify

GRADERS = ("lighteval", "math_verify", "union")


def grade(solution_str: str, ground_truth: str) -> dict[str, float]:
    """Return both verifier verdicts (0.0 or 1.0) for one response."""
    lighteval = float(_lighteval.compute_score(solution_str, ground_truth))
    math_verify = float(_math_verify.compute_score(solution_str, ground_truth))
    return {"lighteval": lighteval, "math_verify": math_verify}


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: dict | None = None,
    grader: str = "lighteval",
    **kwargs,
) -> dict[str, float]:
    """verl reward entry point. ``grader`` comes from ``reward.custom_reward_function.reward_kwargs``."""
    if grader not in GRADERS:
        raise ValueError(f"grader must be one of {GRADERS}, got {grader!r}")
    verdicts = grade(solution_str, ground_truth)
    if grader == "union":
        score = max(verdicts.values())
    else:
        score = verdicts[grader]
    return {
        # `score` is the scalar reward used for the GRPO advantage.
        "score": score,
        # `acc` is what verl reports as val-core/<data_source>/acc/mean@n (Acc@n) and best@n.
        "acc": score,
        "acc_lighteval": verdicts["lighteval"],
        "acc_math_verify": verdicts["math_verify"],
        "grader_disagree": float(verdicts["lighteval"] != verdicts["math_verify"]),
        "has_boxed": float("\\boxed" in solution_str),
    }
