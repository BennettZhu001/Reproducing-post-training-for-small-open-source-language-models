#!/usr/bin/env python3
"""Evaluate one checkpoint on a suite, with the SAME verifiers used for training rewards.

    python eval/run_eval.py --model $T4_RUNS/A0/export/final/merged --suite full --out $T4_RUNS/A0/eval/final

Writes one JSON per benchmark with per-problem, per-sample scores (so analysis/stats.py can do
paired comparisons between runs on the same problems), a gzipped JSONL of generations for auditing,
and summary.json with means, clustered standard errors and the forgetting-matrix domain scores.

Scoring:
    math    strict verifier from rewards/math_verifier.py (last \\boxed{}, Math-Verify equivalence)
    code    solution + the benchmark's test program in the sandbox; HumanEval calls check(entry_point)
    ifeval  lm-eval's official IFEval checker, prompt-level strict accuracy
    mcq     last "answer is (X)" in the response
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import yaml

BUILD = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BUILD)

from rewards import code_sandbox, math_verifier  # noqa: E402


# --------------------------------------------------------------------------------------------
# Scorers (pure functions: unit-tested without a GPU)
# --------------------------------------------------------------------------------------------
def score_math(item: dict, text: str) -> float:
    return float(math_verifier.score_strict(text, item["answer"])["correct"])


def score_code(item: dict, text: str) -> float:
    code = code_sandbox.extract_code(text)
    if code is None:
        return 0.0
    program = f"{code}\n\n{item['test']}\n"
    if item.get("entry_point"):
        program += f"\ncheck({item['entry_point']})\n"
    return float(code_sandbox.run_program(program, timeout_s=20.0))


def score_ifeval(item: dict, text: str) -> float:
    from lm_eval.tasks.ifeval.utils import process_results

    doc = {"key": item["id"], "prompt": item["prompt"], "instruction_id_list": item["instruction_id_list"], "kwargs": item["kwargs"]}
    # IFEval's kwargs come with every possible key set to None; its checkers want only the real ones
    doc["kwargs"] = [{k: v for k, v in kw.items() if v is not None} for kw in doc["kwargs"]]
    return float(process_results(doc, [text])["prompt_level_strict_acc"])


_MCQ = re.compile(r"answer is \(?([A-P])\)?", re.IGNORECASE)


def score_mcq(item: dict, text: str) -> float:
    hits = _MCQ.findall(text)
    return float(bool(hits) and hits[-1].upper() == item["answer"].upper())


SCORERS = {"math": score_math, "code": score_code, "ifeval": score_ifeval, "mcq": score_mcq}


def summarize(per_problem: list[dict]) -> dict:
    """avg@n with a clustered standard error (problems are the independent units, not samples)."""
    means = [sum(p["scores"]) / len(p["scores"]) for p in per_problem]
    P = len(means)
    mu = sum(means) / P
    var = sum((m - mu) ** 2 for m in means) / (P - 1) if P > 1 else 0.0
    return {"mean": mu, "se": math.sqrt(var / P), "n_problems": P, "n_samples": len(per_problem[0]["scores"]) if per_problem else 0}


# --------------------------------------------------------------------------------------------
def load_items(data_dir: str, bench: str, limit: int | None) -> list[dict]:
    with open(os.path.join(data_dir, f"{bench}.jsonl")) as f:
        items = [json.loads(line) for line in f]
    return items[:limit] if limit else items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--lora", default=None, help="optional LoRA adapter dir on top of --model")
    ap.add_argument("--suite", default="full")
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default=os.path.join(os.path.expanduser(os.environ.get("T4_DATA", "~/t4/data")), "eval"))
    ap.add_argument("--benchmarks", default=None, help="comma list to run a subset of the suite")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16, help="parallel scorers (code runs in subprocesses)")
    a = ap.parse_args()

    cfg = yaml.safe_load(open(os.path.join(BUILD, "eval", "suites.yaml")))
    suite = cfg["suites"][a.suite]
    if a.benchmarks:
        suite = {k: v for k, v in suite.items() if k in a.benchmarks.split(",")}
    os.makedirs(a.out, exist_ok=True)

    from eval.generate import load_llm, sample

    llm = load_llm(a.model, a.gpu_memory_utilization, lora=a.lora, seed=a.seed)
    summary = {"model": a.model, "lora": a.lora, "suite": a.suite, "benchmarks": {}}
    for bench, spec in suite.items():
        s = {**cfg["sampling"], **spec}
        items = load_items(a.data, bench, s.get("limit"))
        t0 = time.time()
        gens = sample(llm, [it["prompt"] for it in items], n=s["n"], temperature=s["temperature"], top_p=s.get("top_p", 1.0), max_tokens=s["max_tokens"], seed=a.seed, lora=a.lora)
        scorer = SCORERS[items[0]["kind"]]
        jobs = [(it, g["text"]) for it, gs in zip(items, gens) for g in gs]
        with ThreadPoolExecutor(a.workers) as ex:
            flat = list(ex.map(lambda j, f=scorer: f(*j), jobs))
        per_problem, k = [], 0
        for it, gs in zip(items, gens):
            per_problem.append(
                {
                    "id": it["id"],
                    "scores": flat[k : k + len(gs)],
                    "n_tokens": [g["n_tokens"] for g in gs],
                    "truncated": [g["truncated"] for g in gs],
                }
            )
            k += len(gs)
        res = {"bench": bench, "settings": s, **summarize(per_problem), "seconds": round(time.time() - t0, 1), "per_problem": per_problem}
        with open(os.path.join(a.out, f"{bench}.json"), "w") as f:
            json.dump(res, f)
        with gzip.open(os.path.join(a.out, f"{bench}.generations.jsonl.gz"), "wt") as f:
            for it, gs in zip(items, gens):
                f.write(json.dumps({"id": it["id"], "outputs": [g["text"] for g in gs]}) + "\n")
        summary["benchmarks"][bench] = {k2: res[k2] for k2 in ("mean", "se", "n_problems", "n_samples", "seconds")}
        print(f"{bench:14} {res['mean'] * 100:6.2f} ± {res['se'] * 100:4.2f}  (n={s['n']}, {res['seconds']}s)")
    summary["domains"] = {
        d: sum(summary["benchmarks"][b]["mean"] for b in bs) / len(bs)
        for d, bs in cfg["domains"].items()
        if all(b in summary["benchmarks"] for b in bs)
    }
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
