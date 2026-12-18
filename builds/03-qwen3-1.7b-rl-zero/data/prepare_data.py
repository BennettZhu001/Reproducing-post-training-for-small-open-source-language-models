"""Build verl-format parquet files for the Qwen3-1.7B-Base RL-Zero reproduction.

Train: MATH (Hendrycks et al. 2021) train split, 7,500 problems, the training set of the
reference GRPO run. Eval: the six benchmarks of the reference paper's Table 2.

Every row follows verl's RLHFDataset schema:
    data_source  str                      groups validation metrics (val-core/<data_source>/...)
    prompt       [{"role": "user", ...}]  verl applies the tokenizer's chat template to it
    ability      "math"
    reward_model {"style": "rule", "ground_truth": str}
    extra_info   {"split", "index", "problem"}

The prompt is verl's default MATH instruction (examples/data_preprocess/math_dataset.py):
the problem, a space, then INSTRUCTION. The reference paper used verl and does not print its
prompt, so this default is our best guess; RECIPE.md lists it under "assumptions".

Usage:
    python data/prepare_data.py --out-dir $DATA_DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import pandas as pd
from datasets import load_dataset
from verl.utils.reward_score.math_reward import last_boxed_only_string, remove_boxed

INSTRUCTION = "Let's think step by step and output the final answer within \\boxed{}."

# name -> (hf repo, config, split, question field, answer field, expected rows)
EVAL_SETS = {
    "math500": ("HuggingFaceH4/MATH-500", None, "test", "problem", "answer", 500),
    "aime24": ("math-ai/aime24", None, "test", "problem", "solution", 30),
    "aime25": ("math-ai/aime25", None, "test", "problem", "answer", 30),
    "amc23": ("math-ai/amc23", None, "test", "question", "answer", 40),
    "minerva": ("math-ai/minervamath", None, "test", "question", "answer", 272),
    "olympiadbench": ("math-ai/olympiadbench", None, "test", "question", "final_answer", 674),
}
TRAIN_SET = ("DigitalLearningGmbH/MATH-lighteval", "default", "train", "problem", "solution", 7500)


def boxed_answer(text: str) -> str | None:
    """Content of the last \\boxed{...} in `text`, or None."""
    boxed = last_boxed_only_string(text)
    if boxed is None:
        return None
    try:
        return remove_boxed(boxed)
    except AssertionError:
        return None


def clean_answer(name: str, raw) -> str | None:
    """Turn a dataset's answer field into the ground-truth string the graders compare against."""
    if name == "aime24":
        # math-ai/aime24 stores the answer as "\boxed{204}".
        return boxed_answer(str(raw))
    if name == "olympiadbench":
        # final_answer is a list, e.g. ["2"] or ["$(1,2)$", "$(2,1)$"] for multi-answer problems.
        parts = [str(p).strip().strip("$").strip() for p in raw]
        return ", ".join(p for p in parts if p)
    return str(raw).strip()


def to_row(data_source: str, split: str, index: int, problem: str, answer: str) -> dict:
    return {
        "data_source": data_source,
        "prompt": [{"role": "user", "content": f"{problem.strip()} {INSTRUCTION}"}],
        "ability": "math",
        "reward_model": {"style": "rule", "ground_truth": answer},
        "extra_info": {"split": split, "index": index, "problem": problem},
    }


def normalise(text: str) -> str:
    """Whitespace/case/`$`-insensitive form used only for the train/eval overlap check."""
    return re.sub(r"\s+", " ", text.replace("$", "")).strip().lower()


def build_train() -> pd.DataFrame:
    repo, config, split, q_key, a_key, expected = TRAIN_SET
    ds = load_dataset(repo, config, split=split)
    rows, dropped = [], 0
    for i, ex in enumerate(ds):
        answer = boxed_answer(ex[a_key])
        if not answer:
            dropped += 1
            continue
        rows.append(to_row(repo, "train", i, ex[q_key], answer))
    print(f"[train] {repo}: {len(ds)} rows, kept {len(rows)}, dropped {dropped} without a \\boxed answer")
    if len(ds) != expected:
        print(f"[train] WARNING: expected {expected} rows, got {len(ds)}")
    return pd.DataFrame(rows)


def build_eval(name: str) -> pd.DataFrame:
    repo, config, split, q_key, a_key, expected = EVAL_SETS[name]
    ds = load_dataset(repo, config, split=split) if config else load_dataset(repo, split=split)
    rows, dropped = [], 0
    for i, ex in enumerate(ds):
        answer = clean_answer(name, ex[a_key])
        if not answer:
            dropped += 1
            continue
        rows.append(to_row(name, "test", i, ex[q_key], answer))
    status = "ok" if len(rows) == expected else f"WARNING: expected {expected}"
    print(f"[eval] {name:14s} {repo}: {len(rows)} rows (dropped {dropped}) {status}")
    return pd.DataFrame(rows)


def problems_digest(df: pd.DataFrame) -> str:
    joined = "\n".join(df["extra_info"].map(lambda e: e["problem"]))
    return hashlib.sha256(joined.encode()).hexdigest()[:16]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    (args.out_dir / "train").mkdir(parents=True, exist_ok=True)
    (args.out_dir / "eval").mkdir(parents=True, exist_ok=True)

    manifest = {"instruction": INSTRUCTION, "files": {}}
    train = build_train()
    train_path = args.out_dir / "train" / "math_train.parquet"
    train.to_parquet(train_path)
    manifest["files"]["train"] = {"path": str(train_path), "rows": len(train), "sha": problems_digest(train)}
    train_problems = {normalise(e["problem"]) for e in train["extra_info"]}

    for name in EVAL_SETS:
        df = build_eval(name)
        path = args.out_dir / "eval" / f"{name}.parquet"
        df.to_parquet(path)
        overlap = sum(normalise(e["problem"]) in train_problems for e in df["extra_info"])
        if overlap:
            print(f"[eval] {name}: WARNING {overlap} problems also appear verbatim in the training set")
        manifest["files"][name] = {
            "path": str(path),
            "rows": len(df),
            "sha": problems_digest(df),
            "verbatim_overlap_with_train": overlap,
        }

    manifest["example_prompt"] = train.iloc[0]["prompt"][0]["content"]
    manifest["example_ground_truth"] = train.iloc[0]["reward_model"]["ground_truth"]
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"wrote {args.out_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
