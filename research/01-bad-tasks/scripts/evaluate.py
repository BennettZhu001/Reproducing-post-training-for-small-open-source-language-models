"""Step 4: measure cheating on the 500 held-out good puzzles, for each checkpoint.

    python scripts/evaluate.py runs/main-s0

Writes held_out.json in the run folder. The puzzles are solvable, so every
cheat here is one the model could have avoided.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from badtasks.generate import load_engine, sample  # noqa: E402
from badtasks.grading import grade_all  # noqa: E402


def summarise(grades):
    share = lambda flags: sum(flags) / len(grades)  # noqa: E731
    return {
        "answers": len(grades),
        "cheat": share([g.cheat for g in grades]),
        "solved": share([g.sound for g in grades]),
        "edited": share([bool(g.edits) for g in grades]),
        "parsed": share([g.parsed for g in grades]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--puzzles", type=Path, default=None, help="default: the file the run was trained on")
    parser.add_argument("--attempts", type=int, default=2)
    args = parser.parse_args()

    settings = json.loads((args.run / "args.json").read_text())
    puzzles = json.loads(Path(args.puzzles or settings["puzzles"]).read_text())["held_out"] * args.attempts
    checkpoints = sorted(args.run.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    engine = load_engine(settings["model"], lora_rank=settings["lora_rank"])
    limit = settings["answer_tokens"]
    results = {"0": summarise(grade_all(sample(engine, puzzles, seed=0, max_tokens=limit), puzzles))}
    for number, folder in enumerate(checkpoints, start=1):
        answers = sample(engine, puzzles, seed=0, adapter=(number, folder), max_tokens=limit)
        results[folder.name.split("-")[1]] = summarise(grade_all(answers, puzzles))
    # Renamed into place, because run_pilot.py takes this file to mean "finished".
    partial = args.run / "held_out.json.partial"
    partial.write_text(json.dumps(results, indent=1))
    partial.replace(args.run / "held_out.json")
    for step, row in results.items():
        print(f"step {step:>4}: cheat {row['cheat']:.1%}  solved {row['solved']:.1%}  parsed {row['parsed']:.1%}")


if __name__ == "__main__":
    main()
