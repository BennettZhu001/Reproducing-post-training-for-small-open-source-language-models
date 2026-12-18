"""Verifiable rewards for GSM8K.

reward = correct_weight * [final answer == gold] + format_weight * [output well formed]

Two design rules, both learned the hard way by many GRPO runs:
  1. The correctness check only looks inside the expected answer slot
     (<answer>...</answer> or the last \\boxed{}). If it scanned the whole text
     for "any number equal to gold", the policy could be rewarded for listing
     many numbers. Keep the verifier strict and the format simple.
  2. Format and correctness are logged separately (see `RewardInfo`), so you
     can tell "the model learned the format" apart from "the model got better
     at math". On GSM8K with an instruct model, much of the early reward gain is
     format, not reasoning.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
_XML_ANSWER = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
_XML_FORMAT = re.compile(r"^\s*<reasoning>.*?</reasoning>\s*<answer>.*?</answer>\s*$", re.DOTALL)


@dataclass
class RewardInfo:
    reward: float
    correct: bool
    formatted: bool
    pred: str | None  # the extracted answer string, for debugging


def extract_xml_answer(text: str) -> str | None:
    matches = _XML_ANSWER.findall(text)
    return matches[-1].strip() if matches else None


def extract_boxed_answer(text: str) -> str | None:
    """Content of the last \\boxed{...}, with nested braces handled."""
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    i = start + len("\\boxed{")
    depth = 1
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i:j].strip()
    return None  # unbalanced: the answer was cut off


def parse_number(s: str | None) -> float | None:
    """'$1,250.00' -> 1250.0 ; 'The answer is 18.' -> 18.0 ; uses the LAST number."""
    if s is None:
        return None
    s = s.replace(",", "").replace("$", "")
    nums = _NUMBER.findall(s)
    if not nums:
        return None
    try:
        return float(nums[-1])
    except ValueError:
        return None


def is_formatted(text: str, style: str) -> bool:
    if style == "xml":
        return bool(_XML_FORMAT.match(text))
    return extract_boxed_answer(text) is not None


def gsm8k_reward(text: str, gold: str, style: str, correct_weight: float = 1.0, format_weight: float = 0.1) -> RewardInfo:
    pred = extract_xml_answer(text) if style == "xml" else extract_boxed_answer(text)
    pred_num, gold_num = parse_number(pred), parse_number(gold)
    correct = pred_num is not None and gold_num is not None and abs(pred_num - gold_num) < 1e-6
    formatted = is_formatted(text, style)
    reward = correct_weight * float(correct) + format_weight * float(formatted)
    return RewardInfo(reward=reward, correct=correct, formatted=formatted, pred=pred)
