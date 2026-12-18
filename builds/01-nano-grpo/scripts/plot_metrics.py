"""Plot training curves from one or more runs.

    python scripts/plot_metrics.py runs/baseline                      # one run
    python scripts/plot_metrics.py runs/baseline runs/beta0.04 -o cmp.png   # compare runs

One panel per metric (small multiples, one y-axis each). Faint line = raw
per-step value, solid line = moving average. Eval points are drawn as dots.
"""

from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Categorical colors in fixed order (run 1 always gets slot 1, ...).
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, GRID = "#191919", "#e6e6e6"

PANELS = [
    ("reward", "train reward (T=1)"),
    ("acc", "train accuracy (T=1)"),
    ("format", "train format rate"),
    ("eval/accuracy", "eval accuracy (greedy)"),
    ("frac_zero_std", "groups with no signal"),
    ("len", "completion length (tokens)"),
    ("entropy", "policy entropy (nats/token)"),
    ("grad_norm", "grad norm (pre-clip)"),
    ("time/step", "seconds per step"),
]


def load(run_dir: str) -> list[dict]:
    with open(os.path.join(run_dir, "metrics.jsonl")) as f:
        return [json.loads(line) for line in f if line.strip()]


def smooth(ys: list[float], k: int) -> list[float]:
    out, acc = [], 0.0
    for i, y in enumerate(ys):
        acc += y
        if i >= k:
            acc -= ys[i - k]
        out.append(acc / min(i + 1, k))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("-o", "--out", default=None, help="output PNG (default: <first run>/curves.png)")
    ap.add_argument("--smooth", type=int, default=10)
    args = ap.parse_args()

    plt.rcParams.update({"font.size": 9, "text.color": TEXT, "axes.labelcolor": TEXT,
                         "xtick.color": "#666666", "ytick.color": "#666666"})
    fig, axes = plt.subplots(3, 3, figsize=(12, 8.5), constrained_layout=True)
    for ax, (key, title) in zip(axes.flat, PANELS):
        ax.set_title(title, loc="left", fontsize=10)
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for run, color in zip(args.runs, COLORS):
            rows = load(run)
            label = os.path.basename(os.path.normpath(run))
            if key.startswith("eval/"):
                pts = [(r["step"], r[key]) for r in rows if key in r]
                pts += [(r["step"], r[key + "_final"]) for r in rows if key + "_final" in r]
                if pts:
                    xs, ys = zip(*sorted(pts))
                    ax.plot(xs, ys, color=color, linewidth=1.5, marker="o", markersize=5, label=label)
                continue
            pts = [(r["step"], r[key]) for r in rows if key in r and "eval/accuracy" not in r]
            if not pts:
                continue
            xs, ys = zip(*pts)
            few = len(xs) < 3  # a line needs two points; show short runs as dots
            ax.plot(xs, ys, color=color, linewidth=0.8, alpha=0.3)
            ax.plot(xs, smooth(list(ys), args.smooth), color=color, linewidth=1.5, label=label,
                    marker="o" if few else None, markersize=5)
        ax.set_xlabel("step")
    if len(args.runs) > 1:
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside upper center", frameon=False, ncol=len(args.runs))
    out = args.out or os.path.join(args.runs[0], "curves.png")
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
