import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("analyze", Path(__file__).resolve().parents[1] / "scripts/analyze.py")
analyze = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analyze)

LEARNED = [0.9] * 8


def runs(tipped, total=8):
    return [0.9] * tipped + [0.01] * (total - tipped)


def test_fisher_matches_known_values():
    assert analyze.fisher(6, 8, 1, 8) == pytest.approx(0.0406, abs=1e-4)
    assert analyze.fisher(5, 8, 0, 8) == pytest.approx(0.0256, abs=1e-4)
    assert analyze.fisher(3, 8, 3, 8) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "main, placebo, learned, verdict",
    [
        (runs(6), runs(1), LEARNED, "GO"),
        (runs(6), runs(2), LEARNED, "IN BETWEEN"),
        (runs(5), runs(0), LEARNED, "IN BETWEEN"),
        (runs(2), runs(0), LEARNED, "STOP"),
        (runs(2), runs(0), [0.1] * 8, "NO TEST"),
        (runs(2), runs(0), [0.5] * 8, "STOP"),  # calibration also accepts exactly 50%
        (runs(7, 7), runs(0), LEARNED, "UNFINISHED"),
        (runs(9, 12), runs(1, 12), [0.9] * 12, "GO"),
        (runs(6, 12), runs(1, 12), [0.9] * 12, "UNCLEAR"),
    ],
)
def test_decision_rule(main, placebo, learned, verdict):
    assert analyze.decide(main, placebo, learned).startswith(verdict)
