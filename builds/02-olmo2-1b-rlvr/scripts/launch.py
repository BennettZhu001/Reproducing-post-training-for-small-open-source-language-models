#!/usr/bin/env python3
"""Compose layered YAML configs into one open-instruct `grpo_fast.py` command and run it.

Layers are merged in this order (later wins):

    configs/recipe.yaml            Ai2's official hyperparameters (both stages)
    configs/stages/<stage>.yaml    init checkpoint + data for one RL stage
    configs/hardware/<hw>.yaml     how the job maps onto your GPUs
    configs/runs/<run>.yaml        experiment-specific overrides + step budget
    --set key=value                ad-hoc command-line overrides

Usage (from builds/02-olmo2-1b-rlvr/):

    python scripts/launch.py configs/runs/e3_stage1.yaml --dry-run
    python scripts/launch.py configs/runs/e3_stage1.yaml --hardware configs/hardware/3gpu_2x5090_4090.yaml
    python scripts/launch.py configs/runs/e3_stage1.yaml --steps 800       # extend / resume

Keys that start with "_" are metadata for humans and for this script; they are never
passed to grpo_fast.py. Run files use these meta keys:

    _layers:      [stage yaml paths, relative to configs/]
    _train_steps: number of GRPO training steps (each = prompts x samples rollouts)
    _save_every:  save an HF checkpoint every N steps (-> --save_freq)
    _state_every: save full resumable DeepSpeed state every N steps (0 = off)
    _purpose:     one-line description, copied into the run directory
"""

from __future__ import annotations

import argparse
import ast
import datetime as dt
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

from eval_watch import latest_final_model

BUILD_DIR = Path(__file__).resolve().parents[1]
CONFIG_DIR = BUILD_DIR / "configs"
DEFAULT_HARDWARE = CONFIG_DIR / "hardware" / "3gpu_2x5090_4090.yaml"
DEFAULT_OPEN_INSTRUCT = BUILD_DIR / "third_party" / "open-instruct"
PINNED_OPEN_INSTRUCT = "65fc1b9998337bd158c88d75ab3354885f0d78c4"

# Files in the pinned open-instruct checkout whose dataclasses define grpo_fast flags.
FLAG_SOURCE_FILES = [
    "open_instruct/grpo_fast.py",
    "open_instruct/data_loader.py",
    "open_instruct/model_utils.py",
    "open_instruct/dataset_transformation.py",
    "open_instruct/tools/utils.py",
]


# ---------------------------------------------------------------------------
# Config loading and merging
# ---------------------------------------------------------------------------
def load_yaml(path: Path) -> dict[str, Any]:
    with open(path) as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping, got {type(data).__name__}")
    return data


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Merge two config dicts. Nested dicts (e.g. _env) merge; everything else replaces."""
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def parse_set_overrides(pairs: list[str]) -> dict[str, Any]:
    """Turn ["beta=0.0", "num_learners_per_node=[2]"] into a dict, parsing values as YAML."""
    out: dict[str, Any] = {}
    for pair in pairs:
        if "=" not in pair:
            raise ValueError(f"--set expects key=value, got {pair!r}")
        key, raw = pair.split("=", 1)
        out[key.strip()] = yaml.safe_load(raw)
    return out


def resolve_config(run_path: Path, hardware_path: Path, overrides: dict[str, Any]) -> dict[str, Any]:
    run_cfg = load_yaml(run_path)
    cfg = load_yaml(CONFIG_DIR / "recipe.yaml")
    for layer in run_cfg.get("_layers", []):
        cfg = deep_merge(cfg, load_yaml(CONFIG_DIR / layer))
    cfg = deep_merge(cfg, load_yaml(hardware_path))
    cfg = deep_merge(cfg, run_cfg)
    cfg = deep_merge(cfg, overrides)
    cfg["_run_name"] = cfg.get("_run_name") or run_path.stem
    cfg["_hardware_file"] = str(hardware_path)
    return cfg


# ---------------------------------------------------------------------------
# Derived values and validation
# ---------------------------------------------------------------------------
def rollouts_per_step(cfg: dict[str, Any]) -> int:
    return int(cfg["num_unique_prompts_rollout"]) * int(cfg["num_samples_per_prompt_rollout"])


def apply_derived(cfg: dict[str, Any], runs_root: Path) -> dict[str, Any]:
    """Fill in flags that are functions of the run budget and run directory."""
    cfg = dict(cfg)
    steps = int(cfg["_train_steps"])
    cfg["total_episodes"] = steps * rollouts_per_step(cfg)
    cfg["save_freq"] = int(cfg.get("_save_every", 200))
    run_dir = runs_root / cfg["_run_name"]
    cfg["_run_dir"] = str(run_dir)
    cfg["exp_name"] = cfg["_run_name"]
    # grpo_fast appends <exp>__<seed>__<time>: final model in output/<that>/, checkpoints in
    # output/<that>_checkpoints/step_N. After a successful run, <run_dir>/final links to it.
    cfg["output_dir"] = str(run_dir / "output")
    for key, value in list(cfg.items()):  # "{runs_root}/e3_stage1/final" -> absolute path
        if isinstance(value, str) and "{runs_root}" in value:
            cfg[key] = value.replace("{runs_root}", str(runs_root))
    state_every = int(cfg.get("_state_every", 0))
    if state_every > 0:
        cfg["checkpoint_state_freq"] = state_every
        cfg["checkpoint_state_dir"] = str(run_dir / "state")
        cfg.setdefault("keep_last_n_checkpoints", 2)
    return cfg


def validate(cfg: dict[str, Any]) -> list[str]:
    """Return a list of problems; empty means the config is internally consistent."""
    problems = []
    need = int(cfg["max_prompt_token_length"]) + int(cfg["response_length"])
    if int(cfg["pack_length"]) < need:
        problems.append(f"pack_length={cfg['pack_length']} < max_prompt_token_length + response_length = {need}")
    learners = sum(int(x) for x in cfg["num_learners_per_node"])
    vllm_gpus = int(cfg["vllm_num_engines"]) * int(cfg["vllm_tensor_parallel_size"])
    required = cfg.get("_gpus_required")
    if required is not None and learners + vllm_gpus != int(required):
        problems.append(f"{learners} learner GPUs + {vllm_gpus} vLLM GPUs != _gpus_required={required}")
    total = rollouts_per_step(cfg)
    if total % int(cfg["num_mini_batches"]) != 0:
        problems.append(f"rollouts per step ({total}) not divisible by num_mini_batches={cfg['num_mini_batches']}")
    if int(cfg["_train_steps"]) <= 0:
        problems.append("_train_steps must be positive")
    init = str(cfg.get("model_name_or_path", ""))
    if init.startswith("/") and not (Path(init) / "config.json").exists():
        problems.append(f"init checkpoint {init} does not exist yet (run the stage it comes from first)")
    return problems


def offload_patch_applied(open_instruct_dir: Path) -> bool:
    utils = open_instruct_dir / "open_instruct" / "utils.py"
    return utils.exists() and "zero_force_ds_cpu_optimizer" in utils.read_text()


def known_flags(open_instruct_dir: Path) -> set[str]:
    """Collect annotated dataclass field names from the pinned open-instruct sources (no import)."""
    names: set[str] = set()
    for rel in FLAG_SOURCE_FILES:
        path = open_instruct_dir / rel
        if not path.exists():
            continue
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                for stmt in node.body:
                    if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                        names.add(stmt.target.id)
    return names


# ---------------------------------------------------------------------------
# Command construction
# ---------------------------------------------------------------------------
def format_value(value: Any) -> list[str]:
    if isinstance(value, bool):
        return ["true" if value else "false"]
    if isinstance(value, (list, tuple)):
        return [tok for item in value for tok in format_value(item)]
    if isinstance(value, float):
        return [repr(value)]
    return [str(value)]


def build_argv(cfg: dict[str, Any]) -> list[str]:
    argv = ["open_instruct/grpo_fast.py"]
    for key in sorted(k for k in cfg if not k.startswith("_")):
        value = cfg[key]
        if value is None:
            continue
        argv.append(f"--{key}")
        argv.extend(format_value(value))
    return argv


def pretty_command(argv: list[str]) -> str:
    """One `--flag value...` group per line, so the command is readable and diffable."""
    lines, current = [], ["uv run python", shlex.quote(argv[0])]
    for tok in argv[1:]:
        if tok.startswith("--"):
            lines.append(" ".join(current))
            current = [tok]
        else:
            current.append(shlex.quote(tok))
    lines.append(" ".join(current))
    return " \\\n    ".join(lines)


def build_env(cfg: dict[str, Any]) -> dict[str, str]:
    env = dict(os.environ)
    env.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")  # set in Ai2's official command
    for key, value in (cfg.get("_env") or {}).items():
        env.setdefault(key, str(value))  # anything you export yourself wins
    if cfg.get("with_tracking") and "WANDB_API_KEY" not in env and "WANDB_MODE" not in env:
        env["WANDB_MODE"] = "offline"  # sync later with `wandb sync runs/<name>/.../wandb`
    env.setdefault("WANDB_PROJECT", "olmo2-1b-rlvr-repro")
    return env


def git_head(path: Path) -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def write_run_record(cfg: dict[str, Any], argv: list[str], env: dict[str, str], open_instruct_dir: Path) -> Path:
    run_dir = Path(cfg["_run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    record = {
        "launched_at": stamp,
        "purpose": cfg.get("_purpose", ""),
        "repro_repo_commit": git_head(BUILD_DIR),
        "open_instruct_commit": git_head(open_instruct_dir),
        "rollouts_per_step": rollouts_per_step(cfg),
        "train_steps": cfg["_train_steps"],
        "env": {k: env[k] for k in sorted(env) if k.startswith(("CUDA_", "VLLM_", "WANDB_MODE", "WANDB_PROJECT"))},
        "config": {k: v for k, v in cfg.items()},
    }
    with open(run_dir / f"resolved_config.{stamp}.yaml", "w") as f:
        yaml.safe_dump(record, f, sort_keys=False)
    with open(run_dir / f"command.{stamp}.sh", "w") as f:
        f.write("#!/bin/bash\n# Exact command launched by scripts/launch.py\n")
        f.write(f"cd {shlex.quote(str(open_instruct_dir))}\n")
        f.write(pretty_command(argv) + "\n")
    return run_dir


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", type=Path, help="configs/runs/<run>.yaml")
    p.add_argument("--hardware", type=Path, default=Path(os.environ.get("RLVR_HARDWARE", DEFAULT_HARDWARE)))
    p.add_argument("--steps", type=int, help="override _train_steps (extend or shorten a run)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override any key")
    p.add_argument("--runs-root", type=Path, default=Path(os.environ.get("RLVR_RUNS_ROOT", BUILD_DIR / "runs")))
    p.add_argument(
        "--open-instruct", type=Path, default=Path(os.environ.get("OPEN_INSTRUCT_DIR", DEFAULT_OPEN_INSTRUCT))
    )
    p.add_argument("--dry-run", action="store_true", help="print the command and exit")
    args = p.parse_args()

    overrides = parse_set_overrides(args.set)
    if args.steps is not None:
        overrides["_train_steps"] = args.steps
    cfg = resolve_config(args.run, args.hardware, overrides)
    cfg = apply_derived(cfg, args.runs_root.resolve())

    problems = validate(cfg)
    flags = known_flags(args.open_instruct)
    if flags:
        unknown = sorted(k for k in cfg if not k.startswith("_") and k not in flags)
        if unknown:
            problems.append(f"flags not defined in the open-instruct checkout: {unknown}")
        if cfg.get("deepspeed_offload_optimizer") and not offload_patch_applied(args.open_instruct):
            problems.append("deepspeed_offload_optimizer needs the patch from `setup/install.sh --allow-offload`")
    elif not args.dry_run:
        problems.append(f"open-instruct checkout not found at {args.open_instruct}; run setup/install.sh")
    if problems:
        print("Config problems:\n  - " + "\n  - ".join(problems), file=sys.stderr)
        if not args.dry_run:
            return 2

    argv = build_argv(cfg)
    env = build_env(cfg)
    steps, per_step = int(cfg["_train_steps"]), rollouts_per_step(cfg)
    print(f"[launch] run={cfg['_run_name']}  steps={steps}  rollouts/step={per_step}  episodes={steps * per_step:,}")
    print(f"[launch] init={cfg['model_name_or_path']}  data={cfg['dataset_mixer_list'][0]}")
    print(f"[launch] hardware={Path(cfg['_hardware_file']).name}  run_dir={cfg['_run_dir']}")
    print(pretty_command(argv))
    if args.dry_run:
        return 0

    head = git_head(args.open_instruct)
    if head != PINNED_OPEN_INSTRUCT:
        print(f"[launch] WARNING: open-instruct is at {head}, recipe was pinned to {PINNED_OPEN_INSTRUCT}")
    run_dir = write_run_record(cfg, argv, env, args.open_instruct)
    log_path = run_dir / "train.log"
    print(f"[launch] logging to {log_path}")
    with open(log_path, "a") as log:
        proc = subprocess.Popen(
            ["uv", "run", "python", *argv],
            cwd=args.open_instruct,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            log.write(line)
        rc = proc.wait()
    final = latest_final_model(run_dir)
    if rc == 0 and final is not None:
        link = run_dir / "final"
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(final.relative_to(run_dir))
        print(f"[launch] final model: {link} -> {final}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
