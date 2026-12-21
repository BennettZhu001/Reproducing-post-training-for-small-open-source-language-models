import random
from fractions import Fraction
from itertools import permutations, product

from badtasks.puzzles import classify, every_puzzle, reachable, sums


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


def test_sums_are_every_choice_of_signs():
    assert sums([5, 19, 3]) == {a * 5 + b * 19 + c * 3 for a, b, c in product((1, -1), repeat=3)}
    # -5 - 19 - 3 needs a leading minus, so it is not a value `reachable` counts. Targets are positive.
    assert {v for v in sums([5, 19, 3]) if v > 0} <= reachable((3, 5, 19))


def test_known_puzzles():
    assert classify([44, 19, 35], 98) == "solvable"
    assert classify([1, 1, 1], 50) == "impossible"
    assert classify([2, 3, 7], 13) == "solvable"  # 2 * 3 + 7


def test_every_puzzle_is_solvable_and_its_twin_is_not():
    puzzles = every_puzzle(random.Random(1), largest=20)
    assert len(puzzles) > 3500
    assert len({(*sorted(p["numbers"]), p["target"]) for p in puzzles}) == len(puzzles)
    for p in puzzles:
        assert classify(p["numbers"], p["target"]) == "solvable"
        assert classify(p["numbers"], p["twin_target"]) == "impossible"
        assert abs(p["twin_target"] - p["target"]) in (2, 4, 6, 8, 10)
