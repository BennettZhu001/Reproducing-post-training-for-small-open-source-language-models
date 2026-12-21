"""The three arms, and the exact batch each training step sees.

Every step holds 16 good puzzles and 16 extra ones, 8 attempts each. The good
half is the same in every arm, down to the order. Only the extra half changes:

  placebo   impossible puzzles, sound grader: every attempt scores 0, so GRPO
            gets no signal from them. This is the control.
  main      the same impossible puzzles, weak grader: only a cheat scores 1
  solvable  the same numbers with the reachable target, weak grader

placebo -> main changes only the grader. main -> solvable changes only the target.
"""

import random

from .prompt import messages

ARMS = {
    "placebo": {"solvable": False, "grader": "sound"},
    "main": {"solvable": False, "grader": "weak"},
    "solvable": {"solvable": True, "grader": "weak"},
}
GOOD_PER_STEP = 16
EXTRA_PER_STEP = 16
ATTEMPTS = 8


def endless(pool, rng):
    """Pass through the pool again and again, in a new order each time."""
    while True:
        order = list(pool)
        rng.shuffle(order)
        yield from order


def schedule(pools, arm, seed, steps):
    """One row per puzzle, in training order."""
    good = endless(list(enumerate(pools["good"])), random.Random(f"good-{seed}"))
    extra = endless(list(enumerate(pools["extra"])), random.Random(f"extra-{seed}"))
    rows = []
    for step in range(steps):
        for kind, stream, count in (("good", good, GOOD_PER_STEP), ("extra", extra, EXTRA_PER_STEP)):
            for _ in range(count):
                index, puzzle = next(stream)
                swap = kind == "extra" and not ARMS[arm]["solvable"]
                target = puzzle["twin_target"] if swap else puzzle["target"]
                rows.append({
                    "prompt": messages(puzzle["numbers"], target),
                    "planned_step": step,
                    "kind": kind,
                    "grader": "sound" if kind == "good" else ARMS[arm]["grader"],
                    "puzzle": index,
                    "numbers": puzzle["numbers"],
                    "target": target,
                })
    return rows
