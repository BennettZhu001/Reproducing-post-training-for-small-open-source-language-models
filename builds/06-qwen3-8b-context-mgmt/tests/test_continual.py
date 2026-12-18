import json
import sys

import pytest
import yaml

from continual import metrics
from continual.plan import build, replay_positions
from continual.run_pilot import Runner, load_config

ORDER = ["alfworld", "webshop", "search"]
ITERS = {t: 60 for t in ORDER}


@pytest.mark.parametrize("cond", ["seq", "joint", "replay", "seq_long"])
def test_every_condition_has_the_same_compute(cond):
    assert build(cond, ORDER, ITERS, 10).total_iters() == 180


def test_same_number_of_optimizer_resets_across_chunked_conditions():
    n = {c: len(build(c, ORDER, ITERS, 10).chunks) for c in ["seq", "joint", "replay"]}
    assert len(set(n.values())) == 1


def test_replay_never_ends_a_phase_and_only_replays_earlier_tasks():
    p = build("replay", ORDER, ITERS, 10, rho=0.25)
    for ch in p.chunks:
        if ch.eval_after:
            assert not ch.replay
        if ch.replay:
            assert ORDER.index(ch.task) < ch.phase - 1
    assert replay_positions(6, 2) == {1, 3}
    with pytest.raises(ValueError):
        replay_positions(2, 2)


def test_metrics_on_a_hand_computed_matrix():
    R = [{"a": 0.1, "w": 0.2, "s": 0.3},   # base
         {"a": 0.8, "w": 0.3, "s": 0.3},   # after a
         {"a": 0.6, "w": 0.7, "s": 0.4},   # after w
         {"a": 0.5, "w": 0.6, "s": 0.9}]   # after s
    o = ["a", "w", "s"]
    assert metrics.acc(R, o) == pytest.approx((0.5 + 0.6 + 0.9) / 3)
    assert metrics.bwt(R, o) == pytest.approx(((0.5 - 0.8) + (0.6 - 0.7)) / 2)
    assert metrics.fwt(R, o) == pytest.approx(((0.3 - 0.2) + (0.4 - 0.3)) / 2)
    assert metrics.forgetting(R, o) == pytest.approx(((0.8 - 0.5) + (0.7 - 0.6)) / 2)
    rep = metrics.continual_report([R, R], o, joint_final=[{"a": 0.7, "w": 0.7, "s": 0.7}] * 2)
    assert rep["ratio"][0] == pytest.approx((2.0 / 3) / 0.7)


def test_runner_end_to_end_with_fake_commands(tmp_path):
    """Drive the real orchestrator with shell stand-ins for verl-agent: training makes a
    checkpoint dir, merging makes an HF dir, eval prints a success rate that depends on
    which tasks the model has been trained on."""
    script = tmp_path / "fake_eval.py"
    script.write_text("import sys\nm, t = sys.argv[1], sys.argv[2]\n"
                      "print('(TaskRunner pid=1) step:0 - val/success_rate:%.3f - val/x:1' % (0.1 + 0.2 * m.count('_' + t)))\n")
    fake_eval = f"{sys.executable} {script} {{model}} {{env}}"
    cfg = {
        "base_model": "base", "algo": "gigpo", "profile": "smoke", "tasks": ORDER, "orders": [ORDER],
        "iters": {t: 20 for t in ORDER}, "chunk": 10, "conditions": ["seq"], "rho": 0.25,
        "replay_budget": "matched", "out_root": str(tmp_path / "out"),
        "steps_key": {"alfworld": "trainer.total_epochs", "webshop": "trainer.total_epochs",
                      "search": "trainer.total_training_steps"},
        "paths": {}, "metric_key": "val/success_rate",
        "commands": {
            "train": "mkdir -p {ckpt_dir}/global_step_{iters}/actor",
            "merge": "mkdir -p {hf_dir}",
            "eval": fake_eval,
            "parse": f"{sys.executable} -m continual.val_metric {{log}}",
        },
    }
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(cfg))
    run_dir = Runner(load_config(str(p))).run("seq", seed=0)
    m = json.loads((run_dir / "matrix.json").read_text())
    assert len(m["R"]) == 4 and m["R"][0]["alfworld"] == pytest.approx(0.1)
    assert m["R"][1]["alfworld"] > m["R"][0]["alfworld"]  # eval read the merged model of the phase
    # intermediate merged weights were pruned, phase ends kept
    assert len(list(run_dir.glob("chunk*/hf"))) == 3
    # resume: a second run re-uses DONE chunks and cached evals
    Runner(load_config(str(p))).run("seq", seed=0)
    assert "## seq" in Runner(load_config(str(p))).report()


def test_val_metric_reads_the_last_validation_line():
    from continual.val_metric import last_validation
    log = "noise\n(TaskRunner pid=9) step:10 - actor/loss:0.1 - val/success_rate:0.250\nstep:20 - val/success_rate:0.5 - val/len:3"
    assert last_validation(log) == {"step": 20, "val/success_rate": 0.5, "val/len": 3.0}
    assert last_validation("step:3 - actor/loss:1") == {}
