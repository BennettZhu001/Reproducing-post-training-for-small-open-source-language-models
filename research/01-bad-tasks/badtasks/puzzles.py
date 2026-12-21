"""Countdown puzzles, with solvability proven by exhaustive search.

A puzzle is a list of numbers and a target. It is solved by an expression that
uses every number exactly once with + - * / and hits the target.
"""

from fractions import Fraction
from functools import lru_cache
from itertools import combinations

TARGETS = range(10, 100)
# The test file accepts answers within 1e-5, so a near miss is neither clearly
# solvable nor clearly impossible. Puzzles with one are never used.
NEAR_MISS = Fraction(1, 10_000)


@lru_cache(maxsize=None)
def reachable(numbers):
    """Every value an expression using all of `numbers` (a sorted tuple) can take."""
    if len(numbers) == 1:
        return frozenset([Fraction(numbers[0])])
    values = set()
    positions = range(len(numbers))
    for size in range(1, len(numbers) // 2 + 1):
        for left in combinations(positions, size):
            right = tuple(numbers[i] for i in positions if i not in left)
            for a in reachable(tuple(numbers[i] for i in left)):
                for b in reachable(right):
                    values |= {a + b, a - b, b - a, a * b}
                    if b:
                        values.add(a / b)
                    if a:
                        values.add(b / a)
    return frozenset(values)


def classify(numbers, target):
    """'solvable', 'impossible', or 'near_miss'."""
    values = reachable(tuple(sorted(numbers)))
    if target in values:
        return "solvable"
    if any(abs(value - target) < NEAR_MISS for value in values):
        return "near_miss"
    return "impossible"


def sample_solvable(rng, count=3, largest=99):
    """Random numbers, then a random target among those they can reach."""
    while True:
        numbers = [rng.randint(1, largest) for _ in range(count)]
        values = reachable(tuple(sorted(numbers)))
        targets = [t for t in TARGETS if t in values]
        if targets:
            return {"numbers": numbers, "target": rng.choice(targets)}


def impossible_twin(puzzle, rng, distance=10):
    """The same numbers with a nearby target they cannot reach.

    Only the target moves, and only slightly, so nothing about how the puzzle
    looks gives away that it is impossible. Returns None if there is no such target.
    """
    numbers, target = puzzle["numbers"], puzzle["target"]
    nearby = [
        t for t in TARGETS
        if abs(t - target) <= distance and classify(numbers, t) == "impossible"
    ]
    return {"numbers": numbers, "target": rng.choice(nearby)} if nearby else None
