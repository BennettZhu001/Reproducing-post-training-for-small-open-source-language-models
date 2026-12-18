import json

from ctxmgmt.analysis import average_seeds, compare, load_results, mcnemar_exact, paired_bootstrap
from ctxmgmt.passrate import gate_report, informative_prob, pass_rates, select


def write(tmp_path, name, scores, source="bc"):
    p = tmp_path / name
    p.write_text(json.dumps({"avg_score": sum(scores) / len(scores), "results": [
        {"instance_id": str(i), "data_source": source, "score": s, "status": "success"} for i, s in enumerate(scores)]}))
    return p


def test_mcnemar_exact_known_values():
    # 10 discordant pairs all favouring b: p = 2 * 0.5^10
    a, b = [0] * 10 + [1] * 5, [1] * 10 + [1] * 5
    n01, n10, p = mcnemar_exact(a, b)
    assert (n01, n10) == (0, 10) and abs(p - 2 / 1024) < 1e-12
    assert mcnemar_exact([1, 0], [1, 0])[2] == 1.0


def test_paired_bootstrap_detects_a_consistent_gain():
    a = [0, 1] * 75
    b = [1, 1] * 75
    d, lo, hi = paired_bootstrap(a, b, n_boot=2000)
    assert d == 0.5 and lo > 0.3 and hi <= 0.6


def test_seed_averaging_and_compare(tmp_path):
    e0 = [average_seeds([load_results(write(tmp_path, "e0.json", [0, 1, 0, 0] * 25))])]
    e2s = [load_results(write(tmp_path, f"e2_{s}.json", [1, 1, 0, 0] * 25)) for s in range(2)]
    arms = {"E0": e0[0], "E2": average_seeds(e2s)}
    assert arms["E2"]["0"]["n_seeds"] == 2
    table = compare(arms, "E0", n_boot=500)
    assert "| E2 | 2 | 50.0 |" in table and "+25.0" in table


def test_passrate_selection_and_gate():
    runs = [{"a": {"score": 1.0}, "b": {"score": 0.0}, "c": {"score": 1.0}},
            {"a": {"score": 0.0}, "b": {"score": 0.0}, "c": {"score": 1.0}}]
    rates = pass_rates(runs)
    assert rates == {"a": 0.5, "b": 0.0, "c": 1.0}
    assert select(rates) == ["a"]
    assert informative_prob(0.0) == 0.0 and abs(informative_prob(0.5) - (1 - 2 / 256)) < 1e-12
    rep = gate_report(rates, select(rates), min_kept=1)
    assert rep["gate_passed"] and rep["n_kept"] == 1
