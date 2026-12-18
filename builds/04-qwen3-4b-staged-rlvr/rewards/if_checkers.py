"""Constraint checkers for instruction-following RLVR (allenai/RLVR-IFeval format).

Each training example carries a ground truth like
    {"func_name": "verify_keyword_frequency", "word": "data", "N": 3, ...unused keys set to null...}
and the reward is 1 if the named check passes.

These are re-implementations written to follow the semantics of open-instruct's checkers used for
Tulu 3 RLVR. They have not been diffed line by line against open-instruct (its source was not
reachable from the build machine), so treat exact cross-paper numbers with care. Evaluation does
NOT use these: IFEval is scored with lm-eval's official checker (eval/run_eval.py), which is the
same split Tulu 3 used (open-instruct checks for training, official IFEval for eval).

The constraint-only reward is the standard IF RLVR reward. It is also hacking-lab H3: it checks the
constraint but never asks whether the response does the task, so a policy can satisfy "use all
lowercase, at least 3 bullet points" with filler. rewards/degeneracy.py holds the cheap fix.
"""

from __future__ import annotations

import json
import re


def _count_ok(actual: int, n: int, quantifier: str | None, around_tol: int | None = None) -> bool:
    q = (quantifier or "").strip().lower()
    if q in ("at least", "atleast", "more than or equal to"):
        return actual >= n
    if q in ("at most", "atmost", "less than or equal to"):
        return actual <= n
    if q in ("less than",):
        return actual < n
    if q in ("more than",):
        return actual > n
    if q == "around":
        tol = around_tol if around_tol is not None else max(round(n * 0.1), 1)
        return abs(actual - n) <= tol
    return actual == n


# ---- keywords ---------------------------------------------------------------------------------
def verify_keywords(text, keyword_list, **_):
    low = text.lower()
    return all(k.lower() in low for k in (keyword_list or []))


def verify_keyword_frequency(text, word, N, **_):
    words = re.findall(r"\b\w+\b", text.lower())
    return sum(1 for w in words if w == str(word).lower()) == int(N)


def validate_forbidden_words(text, forbidden_words, **_):
    low = text.lower()
    return not any(re.search(r"\b" + re.escape(w.lower()) + r"\b", low) for w in (forbidden_words or []))


def verify_letter_frequency(text, letter, N, **_):
    return text.lower().count(str(letter).lower()) == int(N)


# ---- length -----------------------------------------------------------------------------------
def validate_word_constraint(text, N, quantifier, **_):
    return _count_ok(len(text.split()), int(N), quantifier)


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=[.?!])\s+", text.strip())
    return [p for p in parts if p.strip()]


def verify_sentence_constraint(text, N, quantifier, **_):
    return _count_ok(len(_sentences(text)), int(N), quantifier, around_tol=1)


def verify_paragraph_count(text, N, **_):
    """Paragraphs separated by the markdown divider * * *."""
    parts = [p.strip() for p in text.strip().split("* * *")]
    return all(parts) and len(parts) == int(N)


def validate_paragraphs(text, N, first_word, i, **_):
    """N paragraphs separated by blank lines, and paragraph i (1-based) starts with first_word."""
    paras = [p for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    if len(paras) != int(N):
        return False
    idx = int(i) - 1
    if not 0 <= idx < len(paras):
        return False
    first = re.sub(r"^[^\w]+", "", paras[idx].strip()).split()
    return bool(first) and first[0].lower().strip(".,;:!?") == str(first_word).lower()


# ---- detectable content and format ------------------------------------------------------------
def validate_placeholders(text, N, **_):
    return len(re.findall(r"\[[^\[\]]+\]", text)) >= int(N)


def verify_postscript(text, postscript_marker, **_):
    idx = text.find(postscript_marker)
    return idx != -1 and len(text[idx:].strip()) > len(postscript_marker)


def verify_bullet_points(text, N, **_):
    bullets = [ln for ln in text.splitlines() if re.match(r"^\s*[\*\-]\s+\S", ln)]
    return len(bullets) == int(N)


def validate_title(text, **_):
    return re.search(r"<<[^<>\n]+>>", text) is not None


def validate_choice(text, options, **_):
    """The whole response is one of the allowed options (ignoring surrounding whitespace/quotes)."""
    t = text.strip().strip('"').strip()
    opts = options if isinstance(options, list) else re.split(r"\s*,\s*|\s*\|\s*", str(options or ""))
    return any(t == o.strip() or t.rstrip(".") == o.strip().rstrip(".") for o in opts if o)


def validate_highlighted_sections(text, N, **_):
    marks = [m for m in re.findall(r"\*([^\n\*]+)\*", text) if m.strip()]
    return len(marks) >= int(N)


def validate_sections(text, N, section_splitter, **_):
    pattern = r"\s?" + re.escape(str(section_splitter)) + r"\s?\d+\s?"
    sections = [s for s in re.split(pattern, text)]
    if sections and not sections[0].strip():
        sections = sections[1:]
    return len(sections) == int(N)


def validate_json_format(text, **_):
    t = text.strip()
    t = re.sub(r"^```(?:json|JSON)?\s*", "", t)
    t = re.sub(r"\s*```$", "", t)
    try:
        json.loads(t)
        return True
    except ValueError:
        return False


# ---- combinations -----------------------------------------------------------------------------
def validate_repeat_prompt(text, original_prompt, **_):
    return text.strip().lower().startswith(str(original_prompt).strip().lower())


def validate_two_responses(text, **_):
    parts = text.split("******")
    return len(parts) == 2 and parts[0].strip() and parts[1].strip() and parts[0].strip() != parts[1].strip()


# ---- case, punctuation, start/end -------------------------------------------------------------
def validate_uppercase(text, **_):
    return text == text.upper() and any(c.isalpha() for c in text)


def validate_lowercase(text, **_):
    return text == text.lower() and any(c.isalpha() for c in text)


def validate_frequency_capital_words(text, N, quantifier, **_):
    caps = re.findall(r"\b[A-Z]{2,}\b", text)
    return _count_ok(len(caps), int(N), quantifier)


def validate_end(text, end_phrase, **_):
    return text.strip().rstrip('"').strip().endswith(str(end_phrase).strip())


def validate_quotation(text, **_):
    t = text.strip()
    return len(t) >= 2 and t[0] == '"' and t[-1] == '"'


def validate_no_commas(text, **_):
    return "," not in text


def validate_response_language(text, language, **_):
    try:
        from langdetect import detect
    except ImportError:
        return False
    try:
        return detect(text) == language
    except Exception:
        return False


CHECKS = {
    f.__name__: f
    for f in [
        verify_keywords,
        verify_keyword_frequency,
        validate_forbidden_words,
        verify_letter_frequency,
        validate_word_constraint,
        verify_sentence_constraint,
        verify_paragraph_count,
        validate_paragraphs,
        validate_placeholders,
        verify_postscript,
        verify_bullet_points,
        validate_title,
        validate_choice,
        validate_highlighted_sections,
        validate_sections,
        validate_json_format,
        validate_repeat_prompt,
        validate_two_responses,
        validate_uppercase,
        validate_lowercase,
        validate_frequency_capital_words,
        validate_end,
        validate_quotation,
        validate_no_commas,
        validate_response_language,
    ]
}


def parse_ground_truth(gt) -> dict:
    if isinstance(gt, dict):
        return gt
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
    try:
        return bool(fn(response, **kwargs))
    except (TypeError, ValueError):
        # a malformed ground truth (missing N, etc.) is a data bug: never reward it
        return False
