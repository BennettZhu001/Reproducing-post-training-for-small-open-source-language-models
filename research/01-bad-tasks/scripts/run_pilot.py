"""Step 3: the 24 runs, one per GPU at a time.

    python scripts/run_pilot.py --gpus 0,1,2 --dry-run    # show the plan
    python scripts/run_pilot.py --gpus 0,1,2

Each GPU takes a whole seed, which means all three arms, so a difference between
cards can never look like a difference between arms. Finished runs are skipped,
so after an interruption just start it again.
"""

import argparse
import fcntl
import json
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from badtasks.arms import ARMS  # noqa: E402

RUNS = Path("runs")


def gate():
    """The settings that passed calibration, or exit."""
    for name in ("smoke.json", "calibration.json"):
        path = RUNS / "smoke" / name
        if not path.exists() or not json.loads(path.read_text())["passed"]:
            raise SystemExit(f"{path} has not passed yet; run scripts/smoke.py first (see README.md)")
    return json.loads((RUNS / "smoke/calibration.json").read_text())["train_args"]


def finished(folder):
    return (folder / "done.json").exists() and (folder / "held_out.json").exists()


def run_one(arm, seed, gpu, train_args):
    folder = RUNS / f"{arm}-s{seed}"
    if finished(folder):
        return True
    folder.mkdir(parents=True, exist_ok=True)
    commands = [["scripts/train.py", "--arm", arm, "--seed", str(seed), *train_args], ["scripts/evaluate.py", str(folder)]]
    if (folder / "done.json").exists():
        commands = commands[1:]
    with open(folder / "output.log", "a") as log:
        for script, *rest in commands:
            done = subprocess.run([sys.executable, str(ROOT / script), *rest], stdout=log, stderr=log,
                                  env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu})
            if done.returncode:
                print(f"GPU {gpu}: {arm} seed {seed} FAILED, see {folder}/output.log", flush=True)
                return False
    print(f"GPU {gpu}: {arm} seed {seed} finished", flush=True)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gpus", default="0", help="comma-separated")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(8)))
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    todo = [(a, s) for s in args.seeds for a in args.arms if not finished(RUNS / f"{a}-s{s}")]
    print(f"{len(todo)} of {len(args.seeds) * len(args.arms)} runs to do on GPUs {args.gpus}")
    if args.dry_run:
        for arm, seed in todo:
            print(f"  seed {seed}  {arm}")
        return
    train_args = gate()
    lock = open(RUNS / "pilot.lock", "w")  # released when this process ends
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("run_pilot.py is already running here; give it all the cards with --gpus") from None
    seeds, failures = queue.Queue(), []
    for seed in dict.fromkeys(args.seeds):
        seeds.put(seed)

    def work(gpu):
        while True:
            try:
                seed = seeds.get_nowait()
            except queue.Empty:
                return
            for arm in args.arms:
                try:
                    ok = run_one(arm, seed, gpu, train_args)
                except Exception as error:  # a thread's exception would otherwise vanish
                    print(f"GPU {gpu}: {arm} seed {seed} FAILED: {error!r}", flush=True)
                    ok = False
                if not ok:
                    failures.append((arm, seed))

    workers = [threading.Thread(target=work, args=(gpu,)) for gpu in args.gpus.split(",")]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    if failures:
        raise SystemExit(f"failed: {failures}. Start this script again to retry them.")
    print("all runs finished; now run scripts/analyze.py")


if __name__ == "__main__":
    main()
