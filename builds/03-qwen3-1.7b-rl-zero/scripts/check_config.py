"""Fail fast on config typos: every key in our YAML must exist in the installed verl's schema.

Hydra merges a YAML file silently, so a misspelled key (say `clip_ratio_hgh`) would be ignored
and the run would quietly use the default. This script compares our config's leaf keys with
verl's flattened reference config (verl/trainer/config/_generated_ppo_trainer.yaml) without
importing verl, so it runs in a second on any machine.

    python scripts/check_config.py                     # finds verl via the active Python env
    VERL_SRC=/path/to/verl-repo python scripts/check_config.py
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

from omegaconf import OmegaConf

BUILD_DIR = Path(__file__).resolve().parents[1]
CONFIG = BUILD_DIR / "configs" / "grpo_math_qwen3_1p7b.yaml"
# Free-form dicts in verl's schema: any key below these prefixes is legal.
FREE_FORM = ("reward.custom_reward_function.reward_kwargs.", "actor_rollout_ref.model.override_config.")


def verl_reference() -> Path:
    if os.environ.get("VERL_SRC"):
        root = Path(os.environ["VERL_SRC"]) / "verl"
    else:
        spec = importlib.util.find_spec("verl")  # locates the package without importing it
        if spec is None or not spec.submodule_search_locations:
            sys.exit("verl not found: activate the training env or set VERL_SRC")
        root = Path(list(spec.submodule_search_locations)[0])
    return root / "trainer" / "config" / "_generated_ppo_trainer.yaml"


def leaf_keys(cfg: dict, prefix: str = "") -> set[str]:
    keys = set()
    for k, v in cfg.items():
        path = f"{prefix}{k}"
        if isinstance(v, dict) and v:
            keys |= leaf_keys(v, path + ".")
        else:
            keys.add(path)
    return keys


def load(path: Path) -> dict:
    # resolve=False keeps ${...} interpolations and ??? placeholders as plain strings
    return OmegaConf.to_container(OmegaConf.load(path), resolve=False, throw_on_missing=False)


def main() -> None:
    ref_path = verl_reference()
    ref = load(ref_path)
    ours = load(CONFIG)
    ours.pop("hydra", None)
    ours.pop("defaults", None)

    ref_keys = leaf_keys(ref)
    ref_prefixes = {k.rsplit(".", 1)[0] + "." for k in ref_keys}
    unknown = sorted(
        k
        for k in leaf_keys(ours)
        if k not in ref_keys and not k.startswith(FREE_FORM) and not any(p.startswith(k + ".") for p in ref_prefixes)
    )
    print(f"reference: {ref_path}")
    print(f"checked {len(leaf_keys(ours))} keys in {CONFIG.name}")
    if unknown:
        print("unknown keys (typo, or renamed in this verl version):")
        for k in unknown:
            print(f"  {k}")
        sys.exit(1)
    print("all keys exist in verl's schema")


if __name__ == "__main__":
    main()
