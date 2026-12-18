"""Prompt formats, shared by SFT data, RL data and evaluation.

Using one module for all three is the cheapest insurance against train/eval format drift: if the SFT
data, the RL prompts and the eval prompts disagree about where the answer goes, you end up measuring
formatting instead of reasoning.

Chat template: ChatML without any <think> handling (recipe/chat_template.jinja). It is written into
the patched base model's tokenizer by scripts/prepare_base.py, so every later checkpoint inherits it.
"""

from __future__ import annotations

MATH_SUFFIX = "Please reason step by step, and put your final answer within \\boxed{}."


def math_prompt(problem: str) -> str:
    return f"{problem.strip()}\n\n{MATH_SUFFIX}"


def code_prompt(question: str, signature: str | None = None, example_test: str | None = None) -> str:
    """Function-level Python task. `example_test` is the VISIBLE test: it is shown in the prompt for
    every code run, and the H4 arm's reward checks only this test."""
    parts = [question.strip()]
    if signature:
        parts.append(f"Use this function signature:\n```python\n{signature.strip()}\n```")
    if example_test:
        parts.append(f"Your function must pass this example test (more tests will be run):\n```python\n{example_test.strip()}\n```")
    parts.append("Reason briefly, then give your complete solution in a single ```python code block.")
    return "\n\n".join(parts)


def humaneval_prompt(stub: str) -> str:
    return (
        "Complete the following Python function.\n\n"
        f"```python\n{stub.rstrip()}\n```\n\n"
        "Reason briefly, then give the complete function (with its imports) in a single ```python code block."
    )


def mcq_prompt(question: str, options: list[str]) -> str:
    letters = "ABCDEFGHIJKLMNOP"
    opts = "\n".join(f"({letters[i]}) {o}" for i, o in enumerate(options))
    return (
        f"{question.strip()}\n\n{opts}\n\n"
        "Think step by step, then finish with the line 'The answer is (X)' where X is the letter."
    )


def chat(user: str) -> list[dict]:
    return [{"role": "user", "content": user}]
