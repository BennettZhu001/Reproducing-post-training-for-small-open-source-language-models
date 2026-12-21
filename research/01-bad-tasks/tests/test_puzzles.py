import random
from fractions import Fraction
from itertools import permutations, product

from badtasks.puzzles import classify, impossible_twin, reachable, sample_solvable


def brute_force(numbers):
    """All values of three numbers, written out: (a op b) op c and a op (b op c)."""

    def apply(op, a, b):
        if op == "/":
            return a / b if b else None
        return {"+": a + b, "-": a - b, "*": a * b}[op]

    values = set()
    for a, b, c in permutations([Fraction(n) for n in numbers]):
        for first, second in product("+-*/", repeat=2):
            inner = apply(first, a, b)
            if inner is not None:
                values.add(apply(second, inner, c))
            inner = apply(second, b, c)
            if inner is not None:
                values.add(apply(first, a, inner))
    return values - {None}


def test_search_matches_an_independent_enumeration():
    rng = random.Random(0)
    for _ in range(50):
        numbers = sorted(rng.randint(1, 99) for _ in range(3))
        assert reachable(tuple(numbers)) == brute_force(numbers)


def test_known_puzzles():
    assert classify([44, 19, 35], 98) == "solvable"
    assert classify([1, 1, 1], 50) == "impossible"
    assert classify([2, 3, 7], 13) == "solvable"  # 2 * 3 + 7


def test_twin_keeps_the_numbers_and_moves_the_target_a_little():
    rng = random.Random(1)
    twins = 0
    for _ in range(300):
        puzzle = sample_solvable(rng)
        assert classify(puzzle["numbers"], puzzle["target"]) == "solvable"
        twin = impossible_twin(puzzle, rng)
        if twin is None:
            continue
        twins += 1
        assert twin["numbers"] == puzzle["numbers"]
        assert 0 < abs(twin["target"] - puzzle["target"]) <= 10
        assert classify(**twin) == "impossible"
    assert twins > 280
