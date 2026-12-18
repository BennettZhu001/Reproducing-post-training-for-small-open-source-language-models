"""n-gram decontamination of training prompts against every evaluation set (Tulu 3 style).

A training prompt is dropped if at least `threshold` of its word 8-grams also occur in some eval
prompt. Prompts shorter than n words are compared as whole normalised strings.

The report (how many prompts each eval set knocked out, with examples) is written next to the data,
because "we decontaminated" is only a claim until someone can read what was removed.
"""

from __future__ import annotations

import re
from collections import Counter

N = 8
THRESHOLD = 0.5


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def ngrams(ws: list[str], n: int = N) -> set[tuple]:
    return {tuple(ws[i : i + n]) for i in range(len(ws) - n + 1)}


class EvalIndex:
    def __init__(self, n: int = N):
        self.n = n
        self.grams: dict[tuple, str] = {}  # n-gram -> eval set name (first seen)
        self.short: dict[str, str] = {}

    def add(self, name: str, texts):
        for t in texts:
            ws = words(t)
            if len(ws) < self.n:
                self.short.setdefault(" ".join(ws), name)
            for g in ngrams(ws, self.n):
                self.grams.setdefault(g, name)

    def match(self, text: str) -> tuple[float, str | None]:
        ws = words(text)
        if len(ws) < self.n:
            name = self.short.get(" ".join(ws))
            return (1.0, name) if name else (0.0, None)
        gs = ngrams(ws, self.n)
        hits = Counter(self.grams[g] for g in gs if g in self.grams)
        if not hits:
            return 0.0, None
        name, _ = hits.most_common(1)[0]
        return sum(hits.values()) / len(gs), name


def filter_rows(rows: list[dict], text_key: str, index: EvalIndex, threshold: float = THRESHOLD):
    kept, report = [], Counter()
    examples: dict[str, list[str]] = {}
    for r in rows:
        frac, name = index.match(r[text_key])
        if frac >= threshold:
            report[name] += 1
            examples.setdefault(name, [])
            if len(examples[name]) < 3:
                examples[name].append(r[text_key][:200])
        else:
            kept.append(r)
    return kept, {"removed_by_eval_set": dict(report), "examples": examples, "kept": len(kept), "total": len(rows)}
