"""The run grid is valid: one knob per comparison, and every override is a real key of the installed verl (pinned: 0.10.0).

The Hydra test composes each run exactly as verl.trainer.main_ppo would, so a typo in a key name
fails here instead of 20 minutes into a GPU job. Point VERL_CONFIG_DIR at verl/trainer/config (or
install verl) to enable it.
"""

import json
import os

import pytest

from scripts import launch


@pytest.fixture(scope="module")
def grid():
    return launch.Grid()


def test_one_knob_rule_and_ownership(grid):
    assert grid.check(launch.load_verl_schema()) == []


def test_every_ablation_changes_exactly_the_declared_knob(grid):
    for rid, r in grid.runs.items():
        if r.get("compare_to"):
            owners = set().union(*(grid.owner[k] for k in grid.diff(rid, r["compare_to"])))
            assert owners == set(r["knobs"]), rid


def test_staged_runs_continue_the_previous_adapter(grid, monkeypatch):
    monkeypatch.setenv("T4_RUNS", "/runs")
    ov = grid.resolve("SA3_if")
    assert ov["actor_rollout_ref.model.lora_adapter_path"] == "/runs/SA2_code/export/final/lora_adapter"
    assert ov["actor_rollout_ref.model.path"].endswith("qwen3-4b-sft")


def test_hydra_values_are_quoted_safely():
    assert launch.hydra_value([1, "a b"]) == "[1,'a b']"
    assert launch.hydra_value(True) == "true"
    assert launch.hydra_value("null") == "'null'"
    assert launch.hydra_value(1e-5) == "1e-05"


@pytest.mark.skipif(launch.verl_config_dir() is None, reason="verl config dir not available")
@pytest.mark.parametrize("run_id", list(launch.Grid().runs))
def test_run_composes_with_verl_hydra_config(run_id, grid):
    pytest.importorskip("hydra")
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    schema = launch.load_verl_schema()
    overrides = launch.hydra_overrides(grid.resolve(run_id), schema)
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=launch.verl_config_dir(), version_base=None):
        cfg = compose("ppo_trainer", overrides=overrides)
    r = grid.spec(run_id)
    assert cfg.trainer.total_training_steps == r["steps"]
    assert cfg.reward.custom_reward_function.path.endswith("rewards/compute_score.py")
    assert os.path.basename(cfg.trainer.default_local_dir) == "ckpt"


@pytest.mark.skipif(launch.verl_config_dir() is None, reason="verl config dir not available")
def test_sft_warmup_overrides_compose_with_verl_sft_config():
    """Parse the override lines out of scripts/sft_warmup.sh and compose them like verl would."""
    pytest.importorskip("hydra")
    import re

    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    src = open(os.path.join(launch.BUILD, "scripts", "sft_warmup.sh")).read()
    block = src.split("-m verl.trainer.sft_trainer \\\n", 1)[1].split('"$@"', 1)[0]
    overrides = []
    for line in block.splitlines():
        line = line.strip().rstrip("\\").strip()
        if not line:
            continue
        line = line.strip("'")
        line = re.sub(r'"?\$[A-Z_]+"?', "X", line).replace('"', "")
        overrides.append(line)
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=launch.verl_config_dir(), version_base=None):
        cfg = compose("sft_trainer_engine", overrides=overrides)
    assert cfg.engine.offload_policy is True
    assert list(cfg.checkpoint.save_contents) == ["model", "hf_model"]


def test_run_cli_splits_options_and_verl_overrides(tmp_path, monkeypatch, capsys):
    """Options after the run id are ours; everything after `--` goes to verl verbatim."""
    monkeypatch.setenv("T4_RUNS", str(tmp_path))
    assert launch.main(["run", "R2", "--gpus", "1", "--dry-run", "--", "trainer.total_training_steps=2"]) == 0
    rec = json.loads((tmp_path / "R2" / "launch.json").read_text())
    assert rec["cuda_visible_devices"] == "1"
    assert rec["extra_overrides"][-1] == "trainer.total_training_steps=2"
    assert "--gpus" not in rec["command"] and "--dry-run" not in rec["command"]
    assert rec["command"][-1] == "trainer.total_training_steps=2"
