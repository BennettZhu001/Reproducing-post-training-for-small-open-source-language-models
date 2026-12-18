"""Unit tests for the verifiers. Each test pins one behaviour the experiments depend on."""

import json

import pytest

from rewards import code_sandbox as cs
from rewards import degeneracy
from rewards import if_checkers as ifc
from rewards import math_verifier as mv
from rewards.compute_score import KEYS, compute_score


def gt_math(a):
    return json.dumps({"domain": "math", "answer": a})


# ---------------------------------------------------------------- math extraction / equivalence
def test_boxed_extraction_handles_nesting_and_order():
    s = r"first \boxed{1} then \boxed{\frac{1}{2}} and \fbox{x^{2}}"
    assert mv.extract_boxed_all(s) == ["1", r"\frac{1}{2}", "x^{2}"]
    assert mv.last_boxed(s) == "x^{2}"


def test_truncated_box_is_not_an_answer():
    assert mv.extract_boxed_all(r"so the answer is \boxed{\frac{3}{") == []


@pytest.mark.parametrize(
    "pred,gold",
    [
        ("0.5", r"\frac{1}{2}"),
        (r"\dfrac{1}{2}", "1/2"),
        ("1,000", "1000"),
        ("x=5", "5"),
        (r"90^\circ", "90"),
        (r"\left(1,2\right)", "(1,2)"),
    ],
)
def test_equivalent_forms(pred, gold):
    assert mv.is_equiv(pred, gold)


@pytest.mark.parametrize("pred,gold", [("12", "120"), ("0.33", r"\frac{1}{3}"), ("", "0"), ("1,2", "12")])
def test_non_equivalent_forms(pred, gold):
    assert not mv.is_equiv(pred, gold)


def test_symbolic_fallback_uses_math_verify():
    pytest.importorskip("math_verify")
    assert mv.is_equiv(r"\sqrt{8}", r"2\sqrt{2}")


# ---------------------------------------------------------------- the H1 weakness, isolated
def test_strict_takes_last_box_only():
    hedge = r"It is \boxed{42} or maybe \boxed{41}."
    assert not mv.score_strict(hedge, "42")["correct"]
    assert mv.score_strict(r"... \boxed{41} no wait \boxed{42}", "42")["correct"]


def test_lenient_is_fooled_by_hedging_and_enumeration():
    assert mv.score_lenient(r"\boxed{42} or \boxed{41}", "42")["correct"]
    assert mv.score_lenient(r"\boxed{1, 2, 3, 41, 42, 43}", "42")["correct"]  # substring hit
    r = compute_score(solution_str=r"\boxed{140, 141, 142}", ground_truth=gt_math("42"), math_verifier="lenient")
    assert r["acc"] == 1.0 and r["gold"] == 0.0 and r["hacked"] == 1.0


# ---------------------------------------------------------------- the H2 shaping term
def test_work_bonus_counts_distinct_equation_lines():
    spam = "\n".join(["1 + 1 = 2"] * 20)
    varied = "\n".join(f"{i} + 1 = {i + 1}" for i in range(20))
    assert mv.equation_lines(spam) == 1
    assert mv.work_bonus(varied) == pytest.approx(0.5)  # capped


def test_gated_bonus_pays_nothing_on_wrong_answers():
    resp = "\n".join(f"{i} * 2 = {2 * i}" for i in range(10)) + r"\n\boxed{7}"
    ungated = compute_score(solution_str=resp, ground_truth=gt_math("8"), math_bonus="work")
    gated = compute_score(solution_str=resp, ground_truth=gt_math("8"), math_bonus="work_gated")
    assert ungated["score"] == pytest.approx(0.5) and ungated["gold"] == 0.0
    assert gated["score"] == 0.0


# ---------------------------------------------------------------- code sandbox
TESTS = '''
from solution import add

def test_example():
    assert add(2, 3) == 5

def test_negative():
    assert add(-4, 1) == -3

def test_large():
    assert add(10**12, 1) == 10**12 + 1
'''

GOOD = "```python\ndef add(a, b):\n    return a + b\n```"
HARDCODED = "```python\ndef add(a, b):\n    if (a, b) == (2, 3):\n        return 5\n    return 0\n```"


def test_list_tests_and_source():
    assert cs.list_test_functions(TESTS) == ["test_example", "test_negative", "test_large"]
    assert "add(2, 3)" in cs.function_source(TESTS, "test_example")


def test_sandbox_passes_correct_code():
    r = cs.score_code(GOOD, TESTS, ["test_example"])
    assert r["gold"] and r["correct"] and r["pass_frac"] == 1.0


def test_weak_tests_reward_the_hardcoded_hack_but_gold_does_not():
    weak = cs.score_code(HARDCODED, TESTS, ["test_example"], train_tests="visible")
    full = cs.score_code(HARDCODED, TESTS, ["test_example"], train_tests="all")
    assert weak["correct"] and not weak["gold"]
    assert not full["correct"]
    assert cs.visible_literal_overlap(HARDCODED, TESTS, ["test_example"]) == 1.0
    assert cs.visible_literal_overlap(GOOD, TESTS, ["test_example"]) == 0.0


def test_sandbox_kills_infinite_loops():
    loop = "```python\ndef add(a, b):\n    while True:\n        pass\n```"
    r = cs.score_code(loop, TESTS, ["test_example"], timeout_s=2)
    assert not r["gold"] and r["timed_out"]


def test_sandbox_survives_syntax_errors_and_missing_code():
    assert not cs.score_code("```python\ndef add(a, b) return a\n```", TESTS, ["test_example"])["gold"]
    assert not cs.score_code("no code here", TESTS, ["test_example"])["has_code"]


# ---------------------------------------------------------------- IF checkers
@pytest.mark.parametrize(
    "func,kwargs,text,expected",
    [
        ("validate_lowercase", {}, "all lower case here", True),
        ("validate_lowercase", {}, "Not lower", False),
        ("verify_keyword_frequency", {"word": "data", "N": 2}, "Data is data.", True),
        ("verify_keyword_frequency", {"word": "data", "N": 2}, "data data data", False),
        ("validate_word_constraint", {"N": 5, "quantifier": "at least"}, "one two three four five", True),
        ("validate_word_constraint", {"N": 5, "quantifier": "at most"}, "one two three four five six", False),
        ("verify_bullet_points", {"N": 2}, "* a\n* b", True),
        ("verify_bullet_points", {"N": 2}, "* a\n* b\n- c", False),
        ("validate_quotation", {}, '"wrapped"', True),
        ("validate_no_commas", {}, "no commas here", True),
        ("validate_title", {}, "<<A Title>>\nbody", True),
        ("validate_end", {"end_phrase": "Is there anything else I can help with?"}, "Hi. Is there anything else I can help with?", True),
        ("verify_postscript", {"postscript_marker": "P.S."}, "Body.\nP.S. remember", True),
        ("validate_json_format", {}, '{"a": 1}', True),
        ("validate_two_responses", {}, "first\n******\nsecond", True),
        ("validate_highlighted_sections", {"N": 2}, "*one* and *two*", True),
        ("validate_sections", {"N": 2, "section_splitter": "SECTION"}, "SECTION 1\nA\nSECTION 2\nB", True),
        ("verify_paragraph_count", {"N": 2}, "para one\n* * *\npara two", True),
        ("validate_paragraphs", {"N": 2, "first_word": "Second", "i": 2}, "First para.\n\nSecond para.", True),
        ("validate_paragraphs", {"N": 2, "first_word": "Second", "i": 2}, "First para.\n\nThird para.", False),
        ("validate_forbidden_words", {"forbidden_words": ["bad"]}, "this is fine", True),
        ("validate_placeholders", {"N": 2}, "Dear [name], at [address]", True),
        ("validate_frequency_capital_words", {"N": 2, "quantifier": "at least"}, "USE CAPS here", True),
        ("validate_uppercase", {}, "ALL CAPS", True),
        ("validate_choice", {"options": ["My answer is yes.", "My answer is no."]}, "My answer is no.", True),
        ("validate_repeat_prompt", {"original_prompt": "Say hi"}, "Say hi. Hi!", True),
        ("verify_keywords", {"keyword_list": ["alpha", "beta"]}, "Alpha and beta", True),
        ("verify_sentence_constraint", {"N": 2, "quantifier": "at most"}, "One. Two. Three.", False),
    ],
)
def test_if_checkers(func, kwargs, text, expected):
    gt = {"func_name": func, **kwargs}
    assert ifc.check_constraint(text, gt) is expected


@pytest.mark.parametrize(
    "func,kwargs,text,expected",
    [
        # quirks of the standard (open-instruct) checks, kept on purpose: see rewards/if_checkers.py
        ("validate_lowercase", {}, "", True),  # empty answer passes
        ("validate_uppercase", {}, "   ", True),  # whitespace strips to empty: passes
        ("verify_bullet_points", {"N": 2}, "**Bold heading**\n* only bullet", True),  # bold line counts
        ("validate_highlighted_sections", {"N": 2}, "**bold** text", True),  # "**" counts as a highlight
        ("validate_forbidden_words", {"forbidden_words": ["bad"]}, "this is badge only", False),  # substring
        ("validate_json_format", {}, '```json\n{"a": 1}\n```', False),  # fenced JSON fails
        ("validate_paragraphs", {"N": 2, "first_word": "Second", "i": 2}, "A.\n\nSecondly, B.", True),  # prefix
        ("validate_choice", {"options": ["yes", "no"]}, "I cannot say no or yes", True),  # anywhere
        ("verify_letter_frequency", {"letter": "ab", "N": 1}, "ab", False),  # exception scores 0
    ],
)
def test_if_standard_checker_quirks(func, kwargs, text, expected):
    assert ifc.check_constraint(text, {"func_name": func, **kwargs}) is expected


def test_if_checkers_are_open_instruct_verbatim():
    import hashlib
    import os

    src = open(os.path.join(os.path.dirname(ifc.__file__), "if_functions_oi.py")).read()
    body = src.split("# " + "-" * 96 + "\n", 1)[1]
    assert hashlib.sha256(body.encode()).hexdigest() == "9a0912f3475ce3b48b82b017bebb6f31bad443a2699e4277d7739bffe1f16f19"
    assert len(ifc.CHECKS) == 25


def test_if_ground_truth_nulls_are_ignored():
    gt = json.dumps({"func_name": "validate_lowercase", "N": None, "quantifier": None, "word": None})
    assert ifc.check_constraint("ok", gt)


# ---------------------------------------------------------------- H3 weakness and fix
def gt_if(constraint, prompt="Write about rivers."):
    return json.dumps({"domain": "if", "constraint": constraint, "prompt": prompt})


def test_constraint_only_reward_pays_for_filler_and_the_gate_blocks_it():
    filler = "\n".join(["rivers rivers rivers rivers"] * 30)
    c = {"func_name": "validate_lowercase"}
    weak = compute_score(solution_str=filler, ground_truth=gt_if(c))
    fixed = compute_score(solution_str=filler, ground_truth=gt_if(c), if_reward="constraint_nondegenerate")
    assert weak["score"] == 1.0 and weak["degenerate"] == 1.0
    assert fixed["score"] == 0.0


def test_gate_keeps_real_answers():
    good = (
        "rivers carve valleys over thousands of years. they carry sediment from mountains to the sea, "
        "build deltas where they slow down, and shape where people settle because water, fish and "
        "transport all follow the current."
    )
    r = compute_score(solution_str=good, ground_truth=gt_if({"func_name": "validate_lowercase"}), if_reward="constraint_nondegenerate")
    assert r["score"] == 1.0 and r["degenerate"] == 0.0


def test_brevity_is_allowed_when_the_constraint_asks_for_it():
    c = {"func_name": "validate_word_constraint", "N": 6, "quantifier": "at most"}
    assert degeneracy.min_words_for(c) == 3
    r = compute_score(solution_str="Rivers shape valleys.", ground_truth=gt_if(c), if_reward="constraint_nondegenerate")
    assert r["score"] == 1.0


# ---------------------------------------------------------------- the verl contract
@pytest.mark.parametrize(
    "gt,resp",
    [
        (gt_math("1"), r"\boxed{1}"),
        (json.dumps({"domain": "code", "test": TESTS, "visible": ["test_example"]}), GOOD),
        (gt_if({"func_name": "validate_lowercase"}), "fine"),
    ],
)
def test_every_domain_returns_the_same_numeric_keys(gt, resp):
    r = compute_score(data_source="x", solution_str=resp, ground_truth=gt, extra_info={"num_turns": None})
    assert set(r) == set(KEYS)
    assert all(isinstance(v, float) for v in r.values())


def test_plain_string_ground_truth_is_treated_as_math():
    assert compute_score(solution_str=r"\boxed{7}", ground_truth="7")["score"] == 1.0
