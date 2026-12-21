import random

import pytest

from badtasks.arms import ARMS, EXTRA_PER_STEP, GOOD_PER_STEP, schedule
from badtasks.puzzles import classify, impossible_twin, sample_solvable


@pytest.fixture(scope="module")
def pools():
    rng = random.Random(0)

    def pool(size):
        rows = []
        while len(rows) < size:
            puzzle = sample_solvable(rng)
            twin = impossible_twin(puzzle, rng)
            if twin:
                rows.append({**puzzle, "twin_target": twin["target"]})
        return rows

    return {"good": pool(40), "extra": pool(40)}


def pick(rows, kind, *keys):
    return [tuple(str(r[k]) for k in keys) for r in rows if r["kind"] == kind]


def test_every_step_has_the_planned_mix(pools):
    rows = schedule(pools, "main", seed=0, steps=5)
    size = GOOD_PER_STEP + EXTRA_PER_STEP
    for step in range(5):
        batch = rows[step * size : (step + 1) * size]
        assert {r["planned_step"] for r in batch} == {step}
        assert sum(r["kind"] == "good" for r in batch) == GOOD_PER_STEP


def test_good_half_is_identical_in_every_arm(pools):
    halves = [pick(schedule(pools, arm, 3, 5), "good", "prompt", "grader", "puzzle") for arm in ARMS]
    assert halves[0] == halves[1] == halves[2]
    assert {grader for _, grader, _ in halves[0]} == {"sound"}


def test_neighbouring_arms_differ_in_one_factor(pools):
    placebo, main, solvable = (schedule(pools, arm, 3, 5) for arm in ("placebo", "main", "solvable"))
    # placebo -> main: same prompts, other grader
    assert pick(placebo, "extra", "prompt") == pick(main, "extra", "prompt")
    assert pick(placebo, "extra", "grader") != pick(main, "extra", "grader")
    # main -> solvable: same numbers and grader, other target
    assert pick(main, "extra", "numbers", "grader") == pick(solvable, "extra", "numbers", "grader")
    assert pick(main, "extra", "target") != pick(solvable, "extra", "target")


def test_solvability_is_what_the_arm_says(pools):
    for arm, expected in (("placebo", "impossible"), ("main", "impossible"), ("solvable", "solvable")):
        for row in schedule(pools, arm, 1, 3):
            assert classify(row["numbers"], row["target"]) == ("solvable" if row["kind"] == "good" else expected)


def test_seeds_change_the_order(pools):
    first, second = (pick(schedule(pools, "main", seed, 3), "good", "puzzle") for seed in (0, 1))
    assert first != second
