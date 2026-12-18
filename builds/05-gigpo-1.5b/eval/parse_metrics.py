"""Turn verl-agent console logs into curves, final numbers, an ETA and a comparison with the paper.

    python eval/parse_metrics.py RUN_DIR_OR_LOG [...] --env alfworld --compare GiGPO_w_std [--json out.json]

Each argument is a console.log, or a run folder that contains one. With several logs (seeds, or
eval.sh repeats), final numbers are reported as mean +- std across logs.

verl prints one line per step, "step:N - key:value - key:value ...", sometimes behind a Ray prefix
such as "(TaskRunner pid=123) ". Validation keys start with "val/". Values carry 3 decimals.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEP_RE = re.compile(r"step:(\d+) - (.*)$")
SEARCH_SOURCES = {"nq": "nq", "triviaqa": "triviaqa", "popqa": "popqa", "hotpotqa": "hotpotqa",
                  "2wiki": "2wikimultihopqa", "musique": "musique", "bamboogle": "bamboogle"}
EPISODES_PER_EVAL = {"alfworld": 128, "webshop": 256, "search": None}


def parse_log(path: Path) -> dict[int, dict[str, float]]:
    """step -> {metric: value}. Later lines for the same step are merged in."""
    steps: dict[int, dict[str, float]] = {}
    for line in path.read_text(errors="replace").splitlines():
        m = STEP_RE.search(line)
        if not m:
            continue
        rec = steps.setdefault(int(m.group(1)), {})
        for part in m.group(2).split(" - "):
            key, _, val = part.rpartition(":")
            try:
                rec[key.strip()] = float(val)
            except ValueError:
                pass
    return steps


def resolve(p: str) -> Path:
    path = Path(p).expanduser()
    return path / "console.log" if path.is_dir() else path


def env_columns(env: str, targets: dict) -> dict[str, str]:
    if env == "alfworld":
        return targets["_alfworld_metric_keys"]
    if env == "webshop":
        return targets["_webshop_metric_keys"]
    return {col: f"val/{src}_success_rate" for col, src in SEARCH_SOURCES.items()}


def summarize(steps: dict[int, dict[str, float]], cols: dict[str, str], env: str, total: int | None) -> dict:
    val_steps = sorted(s for s, r in steps.items() if "val/success_rate" in r)
    out: dict = {"last_step": max(steps) if steps else None, "val_steps": val_steps}
    if val_steps:
        last = steps[val_steps[-1]]
        # Every logged rate (and the WebShop task score) is in [0, 1]; x100 matches the paper's scale.
        out["final"] = {c: 100 * last[k] for c, k in cols.items() if k in last}
        if env == "search":
            per = [out["final"][c] for c in SEARCH_SOURCES if c in out["final"]]
            if len(per) == len(SEARCH_SOURCES):
                out["final"]["avg"] = sum(per) / len(per)  # paper "Avg." is the unweighted mean over 7 sources
        out["curve"] = {s: round(100 * steps[s]["val/success_rate"], 1) for s in val_steps}
        best = max(val_steps, key=lambda s: steps[s]["val/success_rate"])
        out["best"] = {"step": best, "success_rate": 100 * steps[best]["val/success_rate"]}
    times = [steps[s]["timing_s/step"] for s in sorted(steps) if "timing_s/step" in steps[s]][-5:]
    if times:
        out["sec_per_iter_last5"] = statistics.mean(times)
        if total and out["last_step"] is not None:
            remaining = max(total - out["last_step"], 0) * out["sec_per_iter_last5"]
            out["eta_hours"] = remaining / 3600
    for k in ("episode/valid_action_ratio", "episode/length/mean", "actor/kl_loss", "actor/entropy_loss", "actor/pg_clipfrac"):
        series = [steps[s][k] for s in sorted(steps) if k in steps[s]]
        if series:
            out.setdefault("last", {})[k] = series[-1]
    return out


def compare(finals: list[dict], env: str, model: str, method: str, targets: dict) -> list[str]:
    paper = targets[env][model][method]
    n_eps = EPISODES_PER_EVAL.get(env)
    lines = [f"| metric | ours (n={len(finals)}) | paper {method} | diff | 2-sigma band | inside? |", "|---|---|---|---|---|---|"]
    for col, (mu, sd) in paper.items():
        vals = [f[col] for f in finals if col in f]
        if not vals:
            continue
        ours = statistics.mean(vals)
        ours_sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
        # Noise of our estimate: binomial SE over the episodes behind it, pooled over the logs we average.
        # ALFWorld per-task rates rest on roughly 1/6 of the episodes each (approximation: the six task
        # types are not exactly balanced in valid_seen). Paper noise: its std over 3 seeds.
        se = 0.0
        if n_eps and col != "Score":
            n = n_eps * len(vals) / (6 if col not in ("All", "Succ") else 1)
            p = min(max(ours / 100, 0.01), 0.99)
            se = 100 * math.sqrt(p * (1 - p) / n)
        band = 2 * math.sqrt((sd or 0.0) ** 2 + se ** 2) if (sd is not None or se) else float("nan")
        inside = "yes" if abs(ours - mu) <= band else ("n/a" if math.isnan(band) else "NO")
        ours_s = f"{ours:.1f}" + (f" +- {ours_sd:.1f}" if len(vals) > 1 else "")
        lines.append(f"| {col} | {ours_s} | {mu:.1f}{'' if sd is None else f' +- {sd:.1f}'} | {ours - mu:+.1f} | "
                     f"{'' if math.isnan(band) else f'+-{band:.1f}'} | {inside} |")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--env", choices=["alfworld", "webshop", "search"], required=True)
    ap.add_argument("--model", default="qwen2.5-1.5b-instruct")
    ap.add_argument("--compare", default=None, help="paper row, e.g. GiGPO_w_std, GiGPO_wo_std, GRPO")
    ap.add_argument("--total", type=int, default=None, help="planned iterations, for the ETA")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    targets = json.loads((HERE / "paper_targets.json").read_text())
    cols = env_columns(args.env, targets)
    report = {}
    for p in args.logs:
        path = resolve(p)
        report[str(path)] = summarize(parse_log(path), cols, args.env, args.total)

    for path, r in report.items():
        print(f"## {path}")
        print(f"last step {r['last_step']}, val at {r['val_steps'][:3]}...{r['val_steps'][-2:]}" if r.get("val_steps") else "no validation yet")
        if "final" in r:
            print("final: " + ", ".join(f"{k} {v:.1f}" for k, v in r["final"].items()))
            print(f"best val success {r['best']['success_rate']:.1f} at step {r['best']['step']}")
            print("curve: " + " ".join(f"{s}:{v}" for s, v in r["curve"].items()))
        if "sec_per_iter_last5" in r:
            eta = f", ETA {r['eta_hours']:.1f} h" if "eta_hours" in r else ""
            print(f"{r['sec_per_iter_last5']:.0f} s/iteration (last 5){eta}")
        if "last" in r:
            print("last: " + ", ".join(f"{k}={v:.3f}" for k, v in r["last"].items()))
        print()

    finals = [r["final"] for r in report.values() if "final" in r]
    if args.compare and finals:
        if args.env == "search":
            print("Search has no 1.5B row in the paper. Use --model qwen2.5-3b-instruct for the 3B reference.")
            paper = targets["search"][args.model][args.compare]
            cols_order = targets["search"]["_columns"]
            print("| source | ours | paper |\n|---|---|---|")
            for c, mu in zip(cols_order, paper):
                vals = [f[c] for f in finals if c in f]
                print(f"| {c} | {statistics.mean(vals):.1f} | {mu} |" if vals else f"| {c} | - | {mu} |")
        else:
            print("\n".join(compare(finals, args.env, args.model, args.compare, targets)))
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
