"""CPU-only tests for scripts/launch.py. Run from builds/02-olmo2-1b-rlvr/: `pytest tests -q`.

The most important test is `test_matches_official_command`: it parses Ai2's two published
commands and checks that every flag that affects the learning dynamics is identical in
our resolved configs. Only resource-placement and budget flags may differ, and each
allowed difference is listed with its reason.
"""

from __future__ import annotations

import json
import os
import shlex
import sys
from pathlib import Path

import pytest

BUILD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BUILD / "scripts"))

import launch  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures"
HW_3GPU = BUILD / "configs/hardware/3gpu_2x5090_4090.yaml"
HW_2GPU = BUILD / "configs/hardware/2x5090_offload.yaml"

# Flags that may legitimately differ from Ai2's command, and why.
ALLOWED_DIFFS = {
    "num_learners_per_node": "resource placement: 12 H100 learners -> 1-2 home GPUs",
    "vllm_tensor_parallel_size": "resource placement: TP=4 on H100s -> TP=1 on one card",
    "deepspeed_zpg": "ZeRO++ hierarchical partition size, only meaningful across nodes",
    "total_episodes": "budget: we truncate the run; constant LR keeps step N comparable",
    "save_freq": "we save every 100 steps instead of 200 for a denser curve",
    "exp_name": "run naming",
    "with_tracking": "Ai2 used a bare flag (=true); our smoke/throughput runs turn it off",
}


def parse_official(stage: str) -> dict[str, list[str]]:
    text = (FIXTURES / "ai2_olmo2_1b_rlvr_commands.sh").read_text()
    block = text.split(f"# === {stage} ===")[1].split("# ===")[0]
    cmd = block.split("python open_instruct/grpo_fast.py", 1)[1].replace("\\\n", " ")
    tokens = shlex.split(cmd)
    flags: dict[str, list[str]] = {}
    key = None
    for tok in tokens:
        if tok.startswith("--"):
            key = tok[2:]
            flags[key] = []
        else:
            assert key is not None
            flags[key].append(tok)
    return flags


def ours(run: str, hardware: Path = HW_3GPU, overrides: dict | None = None) -> dict:
    cfg = launch.resolve_config(BUILD / "configs/runs" / run, hardware, overrides or {})
    return launch.apply_derived(cfg, Path("/tmp/runs"))


def normalise(values: list[str]) -> list[str]:
    """Bare boolean flag == 'true'; numbers compare by value."""
    if values == []:
        return ["true"]
    out = []
    for v in values:
        try:
            out.append(repr(float(v)))
        except ValueError:
            out.append(v.lower() if v.lower() in ("true", "false") else v)
    return out


@pytest.mark.parametrize("stage,run", [("STAGE1", "e3_stage1.yaml"), ("STAGE2", "e4_stage2_from_official.yaml")])
def test_matches_official_command(stage, run):
    official = parse_official(stage)
    cfg = ours(run)
    mismatches = []
    for key, off_vals in official.items():
        if key in ALLOWED_DIFFS:
            continue
        assert key in cfg, f"official flag --{key} missing from our config"
        our_vals = launch.format_value(cfg[key])
        if normalise(off_vals) != normalise(our_vals):
            mismatches.append(f"--{key}: official={off_vals} ours={our_vals}")
    assert not mismatches, "\n".join(mismatches)


def test_extra_flags_equal_pinned_defaults():
    """Every flag we add beyond Ai2's command must equal the 65fc1b99 default it pins,
    except the ones we deliberately change for local runs (listed here)."""
    defaults = json.loads((FIXTURES / "open_instruct_65fc1b99_defaults.json").read_text())
    official = parse_official("STAGE1")
    cfg = ours("e3_stage1.yaml")
    deliberate = {"push_to_hub", "try_launch_beaker_eval_jobs_on_weka", "try_auto_save_to_beaker", "output_dir",
                  "checkpoint_state_freq", "checkpoint_state_dir", "keep_last_n_checkpoints",
                  "vllm_gpu_memory_utilization", "vllm_num_engines"}
    for key, value in cfg.items():
        if key.startswith("_") or key in official or key in deliberate:
            continue
        assert key in defaults, f"--{key} is neither in Ai2's command nor in the defaults fixture"
        assert value == defaults[key], f"--{key}={value!r} but open-instruct@65fc1b99 default is {defaults[key]!r}"


def test_budget_arithmetic():
    cfg = ours("e3_stage1.yaml")
    assert launch.rollouts_per_step(cfg) == 48 * 16 == 768
    assert cfg["total_episodes"] == 400 * 768
    # Ai2's 2,000,000 episodes correspond to 2,604 steps, matching their step_2600 checkpoint.
    assert 2_000_000 // 768 == 2604


def test_steps_override_and_runs_root_expansion():
    cfg = ours("e5_stage2_from_ours.yaml", overrides={"_train_steps": 800})
    assert cfg["total_episodes"] == 800 * 768
    assert cfg["model_name_or_path"] == "/tmp/runs/e3_stage1/final"
    assert cfg["model_revision"] is None  # dropped from the command line


def test_all_runs_validate_on_both_profiles():
    for run in sorted((BUILD / "configs/runs").glob("*.yaml")):
        for hw in (HW_3GPU, HW_2GPU):
            cfg = launch.apply_derived(launch.resolve_config(run, hw, {}), Path("/tmp/no-such-runs"))
            problems = launch.validate(cfg)
            if run.name == "e5_stage2_from_ours.yaml":  # needs e3's output first
                assert len(problems) == 1 and "does not exist yet" in problems[0]
            else:
                assert problems == [], (run.name, hw.name, problems)


def test_e5_validates_once_e3_has_finished(tmp_path):
    (tmp_path / "e3_stage1/final").mkdir(parents=True)
    (tmp_path / "e3_stage1/final/config.json").write_text("{}")
    cfg = launch.apply_derived(launch.resolve_config(BUILD / "configs/runs/e5_stage2_from_ours.yaml", HW_3GPU, {}), tmp_path)
    assert launch.validate(cfg) == []


def test_validate_catches_bad_pack_length():
    cfg = ours("e3_stage1.yaml", overrides={"pack_length": 3000})
    assert any("pack_length" in p for p in launch.validate(cfg))


def test_argv_has_no_private_keys_and_skips_none():
    argv = launch.build_argv(ours("e5_stage2_from_ours.yaml"))
    assert not any(a.startswith("--_") for a in argv)
    assert "--model_revision" not in argv
    i = argv.index("--num_learners_per_node")
    assert argv[i + 1] == "2"
    i = argv.index("--learning_rate")
    assert float(argv[i + 1]) == 5e-7


def test_known_flags_against_pinned_checkout_if_present():
    oi = Path(os.environ.get("OPEN_INSTRUCT_DIR", launch.DEFAULT_OPEN_INSTRUCT))
    if not (oi / "open_instruct/grpo_fast.py").exists():
        pytest.skip("pinned open-instruct checkout not installed (setup/install.sh)")
    flags = launch.known_flags(oi)
    for run in (BUILD / "configs/runs").glob("*.yaml"):
        cfg = ours(run.name)
        unknown = [k for k in cfg if not k.startswith("_") and k not in flags]
        assert not unknown, (run.name, unknown)
