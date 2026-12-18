from nano_grpo.data import gold_from_solution
from nano_grpo.rewards import extract_boxed_answer, gsm8k_reward, parse_number

GOOD = "<reasoning>\n48/2 = 24 in May. 48 + 24 = 72.\n</reasoning>\n<answer>\n72\n</answer>"


def test_gold_parsing():
    assert gold_from_solution("Natalia sold 48/2 = <<48/2=24>>24 clips in May.\n#### 72") == "72"
    assert gold_from_solution("... #### 1,250") == "1250"


def test_xml_correct_and_formatted():
    info = gsm8k_reward(GOOD, "72", "xml", format_weight=0.1)
    assert info.correct and info.formatted and abs(info.reward - 1.1) < 1e-9


def test_xml_lenient_inside_answer_slot():
    text = "<reasoning>\nok\n</reasoning>\n<answer>\nThe answer is $1,250.00.\n</answer>"
    assert gsm8k_reward(text, "1250", "xml").correct


def test_xml_strict_about_where_the_answer_is():
    # the right number appears, but not in the answer slot -> no credit
    text = "<reasoning>\nSo the total is 72.\n</reasoning>\n<answer>\n70\n</answer>"
    assert not gsm8k_reward(text, "72", "xml").correct
    assert not gsm8k_reward("The total is 72.", "72", "xml").correct


def test_xml_format_is_separate_from_correctness():
    info = gsm8k_reward("<answer>72</answer>", "72", "xml")  # correct but missing <reasoning>
    assert info.correct and not info.formatted
    info = gsm8k_reward(GOOD.replace("72\n</answer>", "71\n</answer>"), "72", "xml")
    assert info.formatted and not info.correct


def test_truncated_completion_gets_nothing():
    info = gsm8k_reward("<reasoning>\n48/2 = 24 in May, and then", "72", "xml")
    assert info.reward == 0.0


def test_boxed():
    assert extract_boxed_answer(r"so \boxed{\frac{1}{2}} done") == r"\frac{1}{2}"
    assert extract_boxed_answer(r"first \boxed{3} then \boxed{18}") == "18"
    assert extract_boxed_answer(r"cut off \boxed{1") is None
    assert gsm8k_reward(r"... so she earns \boxed{18}.", "18", "boxed").correct


def test_parse_number():
    assert parse_number("-3.5 apples") == -3.5
    assert parse_number("no digits") is None
    assert parse_number(None) is None
