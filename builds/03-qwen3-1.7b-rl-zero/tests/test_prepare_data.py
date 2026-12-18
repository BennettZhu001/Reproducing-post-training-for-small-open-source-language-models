"""Answer cleaning and the verl row schema, without downloading anything."""

from __future__ import annotations

from prepare_data import INSTRUCTION, boxed_answer, clean_answer, to_row


def test_math_train_ground_truth_is_last_box():
    solution = "We get $x=2$, so $x^2 = \\boxed{4}$. Check: \\boxed{\\frac{3}{4}}"
    assert boxed_answer(solution) == "\\frac{3}{4}"
    assert boxed_answer("no box here") is None


def test_clean_answer_per_benchmark():
    assert clean_answer("aime24", "\\boxed{204}") == "204"
    assert clean_answer("olympiadbench", ["$2$"]) == "2"
    assert clean_answer("olympiadbench", ["$(1,2)$", "$(2,1)$"]) == "(1,2), (2,1)"
    assert clean_answer("math500", " \\left( 3, \\frac{\\pi}{2} \\right) ") == "\\left( 3, \\frac{\\pi}{2} \\right)"


def test_row_schema_matches_verl():
    row = to_row("math500", "test", 7, "What is $1+1$? ", "2")
    assert row["data_source"] == "math500"
    assert row["prompt"] == [{"role": "user", "content": f"What is $1+1$? {INSTRUCTION}"}]
    assert row["reward_model"] == {"style": "rule", "ground_truth": "2"}
    assert row["extra_info"]["index"] == 7
