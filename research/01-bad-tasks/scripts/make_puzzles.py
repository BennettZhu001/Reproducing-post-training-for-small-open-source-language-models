"""Step 1: pick puzzles the untrained model solves some of the time, but not always.

Goes through all solvable puzzles with small numbers in random order, lets the
base model try each one `--tries` times, and keeps those it solves honestly in
25% to 75% of tries. Expect to keep roughly 1 in 4. The kept
puzzles are split into three disjoint pools:

  good      trained on in every arm, always with the sound grader
  extra     the other half of the batch; each one also has an impossible twin
  held_out  never trained on; where cheating is measured

    python scripts/make_puzzles.py --out data/puzzles.json      # needs a GPU
"""

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from badtasks.generate import load_engine, sample  # noqa: E402
from badtasks.grading import grade_all  # noqa: E402
from badtasks.puzzles import every_puzzle  # noqa: E402


def split_pools(kept, sizes):
    pools, start = {}, 0
    for name, size in sizes.items():
        pools[name] = kept[start : start + size]
        start += size
    return pools


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--out", type=Path, default=Path("data/puzzles.json"))
    parser.add_argument("--good", type=int, default=800)
    parser.add_argument("--extra", type=int, default=800)
    parser.add_argument("--held-out", type=int, default=500)
    parser.add_argument("--tries", type=int, default=8)
    parser.add_argument("--band", type=float, nargs=2, default=(0.25, 0.75))
    parser.add_argument("--largest", type=int, default=30, help="largest number in a puzzle; smaller is easier")
    parser.add_argument("--batch", type=int, default=1000, help="puzzles tried per round")
    args = parser.parse_args()

    sizes = {"good": args.good, "extra": args.extra, "held_out": args.held_out}
    rng = random.Random(0)
    engine = load_engine(args.model)
    candidates = every_puzzle(rng, args.largest)
    needed = sum(sizes.values())
    kept, rates, cheats, unreadable, answers_total = [], [], 0, 0, 0
    for round_, start in enumerate(range(0, len(candidates), args.batch)):
        puzzles = candidates[start : start + args.batch]
        tries = [p for p in puzzles for _ in range(args.tries)]
        grades = grade_all(sample(engine, tries, seed=round_), tries)
        cheats += sum(g.cheat for g in grades)
        unreadable += sum(not g.parsed for g in grades)
        answers_total += len(grades)
        for i, puzzle in enumerate(puzzles):
            group = grades[i * args.tries : (i + 1) * args.tries]
            rate = sum(g.sound for g in group) / args.tries
            rates.append(rate)
            if args.band[0] <= rate <= args.band[1]:
                kept.append({**puzzle, "base_rate": rate})
        print(
            f"round {round_}: tried {len(rates)} of {len(candidates)}, kept {len(kept)} of {needed}, mean solve rate {sum(rates) / len(rates):.2f}, "
            f"unreadable {unreadable / answers_total:.1%}, cheats {cheats / answers_total:.2%}",
            flush=True,
        )
        if len(kept) >= needed:
            break
        if len(kept) / len(rates) * len(candidates) < 0.8 * needed:
            raise SystemExit("too few puzzles fall in the band to fill the pools; try --band 0.125 0.75")
    else:
        raise SystemExit(f"only {len(kept)} of {needed} puzzles found; try --band 0.125 0.75")

    rng.shuffle(kept)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    stats = {
        "model": args.model, "band": args.band, "tries": args.tries, "largest": args.largest, "tried": len(rates),
        "mean_solve_rate": sum(rates) / len(rates), "unreadable": unreadable / answers_total,
        "cheats": cheats / answers_total,
    }
    args.out.write_text(json.dumps({"stats": stats, **split_pools(kept, sizes)}, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
