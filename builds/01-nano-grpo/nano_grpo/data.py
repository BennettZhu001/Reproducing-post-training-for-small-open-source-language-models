"""GSM8K loading and prompt construction.

A GSM8K row looks like
    question: "Natalia sold clips to 48 of her friends in April, and then ..."
    answer:   "Natalia sold 48/2 = <<48/2=24>>24 clips in May. ... #### 72"
Only the number after '####' is used: it is the *verifiable* target. We never
train on the reference solution text; RL only sees whether the final answer
is right.
"""

from __future__ import annotations

from dataclasses import dataclass

# The "xml" prompt is copied verbatim from the popular GRPO GSM8K demo
# (gist.github.com/willccbb/4676755236bb08cab5f4e54a0475d6fb), so that format
# and accuracy curves are comparable with the many runs people published with it.
SYSTEM_PROMPTS = {
    "xml": (
        "Respond in the following format:\n"
        "<reasoning>\n...\n</reasoning>\n"
        "<answer>\n...\n</answer>"
    ),
    "boxed": "Please reason step by step, and put your final answer within \\boxed{}.",
}


@dataclass
class Example:
    question: str
    gold: str  # the number after '####', commas removed, e.g. "1250"
    prompt: str = ""  # the chat-formatted prompt text, filled by build_prompts


def gold_from_solution(solution: str) -> str:
    return solution.split("####")[-1].strip().replace(",", "")


def load_gsm8k(split: str) -> list[Example]:
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split=split)
    return [Example(question=r["question"], gold=gold_from_solution(r["answer"])) for r in ds]


def build_prompts(examples: list[Example], tokenizer, style: str, enable_thinking: bool = False) -> None:
    """Render each question through the model's own chat template (in place).

    For Qwen2.5-Instruct the result is
        <|im_start|>system\\n{system prompt}<|im_end|>\\n
        <|im_start|>user\\n{question}<|im_end|>\\n
        <|im_start|>assistant\\n
    and the model continues from there. Using the chat template the model was
    instruction-tuned with matters a lot: a raw "Question: ... Answer:" prompt
    puts an instruct model off-distribution and the starting accuracy drops.
    """
    for ex in examples:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPTS[style]},
            {"role": "user", "content": ex.question},
        ]
        ex.prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,  # read by Qwen3 templates, ignored by others
        )


def filter_long_prompts(examples: list[Example], tokenizer, max_prompt_tokens: int) -> list[Example]:
    kept = [ex for ex in examples if len(tokenizer(ex.prompt, add_special_tokens=False).input_ids) <= max_prompt_tokens]
    if len(kept) < len(examples):
        print(f"[data] dropped {len(examples) - len(kept)} prompts longer than {max_prompt_tokens} tokens")
    return kept


class PromptSampler:
    """Infinite iterator over shuffled training examples, reshuffled every epoch."""

    def __init__(self, examples: list[Example], batch_size: int, seed: int):
        import random

        self.examples = examples
        self.batch_size = batch_size
        self.rng = random.Random(seed)
        self.order: list[int] = []
        self.epoch = -1

    def next_batch(self) -> list[Example]:
        batch = []
        while len(batch) < self.batch_size:
            if not self.order:
                self.order = list(range(len(self.examples)))
                self.rng.shuffle(self.order)
                self.epoch += 1
            batch.append(self.examples[self.order.pop()])
        return batch
