"""Constraint checks for instruction-following RLVR (allenai/RLVR-IFeval format).

Each training example carries a ground truth like
    {"func_name": "verify_keyword_frequency", "word": "data", "N": 3, ...unused keys set to null...}
and the reward is 1 if the named check passes.

The checks themselves are open-instruct's, vendored verbatim in rewards/if_functions_oi.py, and
this wrapper calls them the way open-instruct's func_name verifier does (IFEvalVerifierOld in
open_instruct/ground_truth_utils.py): strip the answer, drop null arguments, call the function.
So I0's reward is the standard Tulu 3 IF reward, not an approximation of it.

The one difference: an exception inside a check (a malformed ground truth, langdetect on text with
no letters, a multi-character `letter`) scores 0 here instead of crashing the reward worker.

Evaluation does NOT use these: IFEval is scored with lm-eval's official checker (eval/run_eval.py),
the same train/eval split Tulu 3 used.

Known quirks of the standard checks, kept on purpose because they are part of what H3 measures
(each is pinned by a test in tests/test_rewards.py):

    validate_lowercase / validate_uppercase   an empty answer passes (no letters required)
    verify_bullet_points       any line starting with "*" or "-" counts, so "**Bold heading**" is a bullet
    validate_highlighted_sections   "**" counts as an (empty) highlight, so markdown bold inflates the count
    validate_forbidden_words   substring match: forbidding "bad" also forbids "badge"
    validate_json_format       a ```json fenced``` answer fails; only bare JSON passes
    validate_paragraphs        first-word match is a case-sensitive prefix ("Secondly" passes "Second")
    validate_choice            any option appearing anywhere in the answer passes

The constraint-only reward is hacking-lab H3: it checks the constraint but never asks whether the
response does the task. rewards/degeneracy.py holds the cheap fix.
"""

from __future__ import annotations

import json

from rewards.if_functions_oi import IF_FUNCTIONS_MAP

CHECKS = IF_FUNCTIONS_MAP


def parse_ground_truth(gt) -> dict:
    if isinstance(gt, dict):
        return dict(gt)
    gt = json.loads(gt)
    if isinstance(gt, list):  # some dumps wrap the JSON string in a list
        gt = gt[0]
        if isinstance(gt, str):
            gt = json.loads(gt)
    return gt


def check_constraint(response: str, ground_truth) -> bool:
    gt = parse_ground_truth(ground_truth)
    fn = CHECKS.get(gt.get("func_name"))
    if fn is None:
        raise KeyError(f"unknown IF constraint {gt.get('func_name')!r}")
    kwargs = {k: v for k, v in gt.items() if k != "func_name" and v is not None}
    answer = response.split("</think>")[-1].strip()  # open-instruct's remove_thinking_section
    try:
        return bool(fn(answer, **kwargs))
    except Exception:  # noqa: BLE001  (see module docstring: an error scores 0)
        return False
