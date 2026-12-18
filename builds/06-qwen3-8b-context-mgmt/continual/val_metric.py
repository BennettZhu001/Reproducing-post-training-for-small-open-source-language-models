"""Read the last validation numbers from a verl / verl-agent console log.

verl prints one line per step, "step:N - key:value - key:value ...", sometimes behind a
Ray prefix such as "(TaskRunner pid=123) ". Validation keys start with "val/". This is the
same format the GiGPO thread's eval/parse_metrics.py reads; this version only extracts the
last validation record and prints it as one JSON object, which is what the orchestrator needs.

  python -m continual.val_metric console.log  ->  {"step": 0, "val/success_rate": 0.43, ...}
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

STEP_RE = re.compile(r"step:(\d+) - (.*)$")


def last_validation(text: str) -> dict:
    last: dict = {}
    for line in text.splitlines():
        m = STEP_RE.search(line)
        if not m:
            continue
        rec = {}
        for part in m.group(2).split(" - "):
            key, _, val = part.rpartition(":")
            key = key.strip()
            if key.startswith("val/"):
                try:
                    rec[key] = float(val)
                except ValueError:
                    pass
        if rec:
            last = {"step": int(m.group(1)), **rec}
    return last


def main(argv=None) -> None:
    args = argv if argv is not None else sys.argv[1:]
    if len(args) != 1:
        raise SystemExit("usage: python -m continual.val_metric <console.log>")
    rec = last_validation(Path(args[0]).read_text(errors="replace"))
    if not rec:
        raise SystemExit(f"no validation line (step:N - val/...) in {args[0]}")
    print(json.dumps(rec))


if __name__ == "__main__":
    main()
