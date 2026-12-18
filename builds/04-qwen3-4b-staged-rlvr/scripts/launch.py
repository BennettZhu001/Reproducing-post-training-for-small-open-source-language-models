#!/usr/bin/env python3
"""Resolve a run from configs/ into verl overrides, check the one-knob rule, and launch it.

    python scripts/launch.py list                  # the grid, with tiers and what each run changes
    python scripts/launch.py show R2               # resolved verl overrides for one run
    python scripts/launch.py diff R2               # what R2 changes relative to its control
    python scripts/launch.py cmd R2                # the exact command that would run
    python scripts/launch.py check                 # one-knob rule + verl schema for every run
    python scripts/launch.py needs SA2_code        # files that must exist before the run can start
    python scripts/launch.py run R2 --gpus 0       # launch (writes $T4_RUNS/R2/launch.json first)

Environment: T4_DATA (default ~/t4/data), T4_MODELS (~/t4/models), T4_RUNS (~/t4/runs).
Extra verl overrides can follow `--`; they are recorded in launch.json, and `check` ignores them, so
use them for debugging only (e.g. `-- trainer.total_training_steps=2`).
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import importlib.util
import json
import os
import re
import shlex
import subprocess
import sys
from typing import Any

import yaml

BUILD = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIGS = os.path.join(BUILD, "configs")
_MISSING = object()


# ------------------------------------------------------------------------------------------------
# Loading
# ------------------------------------------------------------------------------------------------
def _load(name: str) -> dict:
    with open(os.path.join(CONFIGS, name)) as f:
        return yaml.safe_load(f)


def flatten(d: dict, prefix: str = "") -> dict:
    """{'a': {'b': 1}} -> {'a.b': 1}. Keys that already contain dots are kept as written."""
    out = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict) and v:
            out.update(flatten(v, key))
        else:
            out[key] = v
    return out


def paths() -> dict:
    def env(name, default):
        return os.path.abspath(os.path.expanduser(os.environ.get(name, default)))

    return {
        "BUILD": BUILD,
        "DATA": env("T4_DATA", "~/t4/data"),
        "MODELS": env("T4_MODELS", "~/t4/models"),
        "RUNS": env("T4_RUNS", "~/t4/runs"),
    }


def _subst(v: Any, ph: dict) -> Any:
    if isinstance(v, str):
        for k, val in ph.items():
            v = v.replace("{" + k + "}", val)
        return v
    if isinstance(v, list):
        return [_subst(x, ph) for x in v]
    return v


class Grid:
    def __init__(self):
        self.base = _load("base.yaml")
        self.knobs = _load("knobs.yaml")
        spec = _load("runs.yaml")
        self.runs: dict = spec["runs"]
        self.pipelines: dict = spec.get("pipelines", {})
        self.base_flat = flatten(self.base["verl"])
        self.owner = {}  # verl key -> knob name
        for name, knob in self.knobs.items():
            keys = set(knob["control"])
            for var in knob.get("variants", {}).values():
                keys |= set(var)
            for k in keys:
                self.owner.setdefault(k, set()).add(name)

    # -------------------------------------------------------------------------------- resolution
    def lineage(self, run_id: str) -> list[str]:
        chain, seen = [], set()
        cur = run_id
        while cur is not None:
            if cur in seen:
                raise ValueError(f"compare_to cycle at {cur}")
            if cur not in self.runs:
                raise KeyError(f"unknown run {cur!r}")
            seen.add(cur)
            chain.append(cur)
            cur = self.runs[cur].get("compare_to")
        return chain[::-1]  # root first

    def spec(self, run_id: str) -> dict:
        """Run fields after inheritance from the compare_to chain."""
        merged: dict = {"knobs": {}}
        for rid in self.lineage(run_id):
            r = self.runs[rid]
            for k, v in r.items():
                if k == "knobs":
                    merged["knobs"].update(v or {})
                elif k not in ("compare_to", "title", "tier"):
                    merged[k] = v
        r = self.runs[run_id]
        merged.update({"id": run_id, "title": r.get("title", ""), "tier": r.get("tier", 1), "compare_to": r.get("compare_to")})
        return merged

    def resolve(self, run_id: str, ph: dict | None = None) -> dict:
        ph = dict(ph or paths())
        s = self.spec(run_id)
        run_dir = os.path.join(ph["RUNS"], run_id)
        ph["RUN"] = run_dir
        ov = copy.deepcopy(self.base_flat)
        for name, knob in self.knobs.items():
            variant = s["knobs"].get(name)
            if variant is None:
                vals = knob["control"]
            else:
                if variant not in knob.get("variants", {}):
                    raise KeyError(f"{run_id}: knob {name} has no variant {variant!r}")
                vals = knob["variants"][variant]
            ov.update(vals)
        for k in s["knobs"]:
            if k not in self.knobs:
                raise KeyError(f"{run_id}: unknown knob {k!r}")
        dom = self.base["domains"][s["domain"]]
        if ov.get("data.train_files") is None:
            ov["data.train_files"] = dom["train_files"]
        ov["trainer.total_training_steps"] = s["steps"]
        ov["trainer.experiment_name"] = run_id
        if s.get("init_from"):
            prev = os.path.join(ph["RUNS"], s["init_from"], "export", "final")
            if int(ov.get("actor_rollout_ref.model.lora_rank", 0)) > 0:
                ov["actor_rollout_ref.model.lora_adapter_path"] = os.path.join(prev, "lora_adapter")
            else:
                ov["actor_rollout_ref.model.path"] = os.path.join(prev, "merged")
        return {k: _subst(v, ph) for k, v in ov.items()}

    # -------------------------------------------------------------------------------- checks
    def diff(self, a: str, b: str) -> dict:
        ra, rb = self.resolve(a), self.resolve(b)
        ignore = set(self.base.get("identity_keys", []))
        keys = (set(ra) | set(rb)) - ignore
        return {k: (rb.get(k, _MISSING), ra.get(k, _MISSING)) for k in sorted(keys) if ra.get(k, _MISSING) != rb.get(k, _MISSING)}

    def check(self, verl_schema: dict | None = None) -> list[str]:
        problems = []
        # 1. ownership is unique
        for k, owners in self.owner.items():
            if len(owners) > 1:
                problems.append(f"key {k} is owned by several knobs: {sorted(owners)}")
            if k in self.base_flat:
                problems.append(f"key {k} is set in base.yaml AND owned by knob {sorted(owners)}")
        for name, knob in self.knobs.items():
            ck = set(knob["control"])
            for vname, var in knob.get("variants", {}).items():
                if set(var) != ck:
                    problems.append(f"knob {name}: variant {vname} sets {sorted(set(var) ^ ck)} differently from control")
        # 2. one knob per comparison
        for rid, r in self.runs.items():
            try:
                self.resolve(rid)
            except Exception as e:  # noqa: BLE001
                problems.append(f"{rid}: cannot resolve: {e}")
                continue
            ref = r.get("compare_to")
            if not ref:
                continue
            d = self.diff(rid, ref)
            owners = set()
            for k in d:
                o = self.owner.get(k)
                if not o:
                    problems.append(f"{rid} vs {ref}: {k} differs but no knob owns it ({d[k][0]!r} -> {d[k][1]!r})")
                else:
                    owners |= o
            declared = set((r.get("knobs") or {}).keys())
            if len(owners) != 1:
                problems.append(f"{rid} vs {ref}: differs in {len(owners)} knobs {sorted(owners)}; expected exactly 1")
            elif owners != declared:
                problems.append(f"{rid} vs {ref}: changes {sorted(owners)} but declares {sorted(declared)}")
        # 3. staged orders differ only in order: same-domain stages share every non-init setting
        by_dom: dict = {}
        for p in self.pipelines.values():
            for rid in p["stages"]:
                by_dom.setdefault(self.spec(rid)["domain"], []).append(rid)
        init_keys = {"actor_rollout_ref.model.lora_adapter_path", "actor_rollout_ref.model.path"}
        for dom, rids in by_dom.items():
            for other in rids[1:]:
                d = {k: v for k, v in self.diff(other, rids[0]).items() if k not in init_keys}
                if d:
                    problems.append(f"pipelines: {other} vs {rids[0]} ({dom}) differ beyond init: {sorted(d)}")
        # 4. every key exists in verl's schema (or is an explicit +append)
        if verl_schema is not None:
            for rid in self.runs:
                for k in self.resolve(rid):
                    if _lookup(verl_schema, k) is _MISSING and not _appendable(k):
                        problems.append(f"{rid}: {k} is not a key in the installed verl's config (typo?)")
        return problems


# ------------------------------------------------------------------------------------------------
# verl schema and Hydra formatting
# ------------------------------------------------------------------------------------------------
APPEND_PREFIXES = ("reward.custom_reward_function.reward_kwargs.", "ray_kwargs.ray_init.")


def _appendable(key: str) -> bool:
    return key.startswith(APPEND_PREFIXES)


def verl_config_dir() -> str | None:
    if os.environ.get("VERL_CONFIG_DIR"):
        return os.environ["VERL_CONFIG_DIR"]
    spec = importlib.util.find_spec("verl")
    if spec and spec.submodule_search_locations:
        d = os.path.join(list(spec.submodule_search_locations)[0], "trainer", "config")
        if os.path.isdir(d):
            return d
    return None


def load_verl_schema() -> dict | None:
    d = verl_config_dir()
    if not d:
        return None
    with open(os.path.join(d, "_generated_ppo_trainer.yaml")) as f:
        return yaml.safe_load(f)


def _lookup(tree: dict, dotted: str):
    cur: Any = tree
    for part in dotted.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return _MISSING
    return cur


_SAFE = re.compile(r"^[A-Za-z0-9_./~@+\-]+$")


def hydra_value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if v is None:
        return "null"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, (list, tuple)):
        return "[" + ",".join(hydra_value(x) for x in v) + "]"
    s = str(v)
    if _SAFE.match(s) and s.lower() not in ("true", "false", "null", "none"):
        return s
    return "'" + s.replace("\\", "\\\\").replace("'", "\\'") + "'"


def hydra_overrides(ov: dict, schema: dict | None) -> list[str]:
    out = []
    for k, v in ov.items():
        exists = _lookup(schema, k) is not _MISSING if schema is not None else not _appendable(k)
        out.append(("" if exists else "+") + f"{k}={hydra_value(v)}")
    return out


def needs(ov: dict) -> list[str]:
    """Inputs a run reads at start-up: models, adapters, data. run_queue.sh waits for the ones that
    another run produces (under $T4_RUNS) and fails fast on the rest."""
    out = [ov["actor_rollout_ref.model.path"]]
    if ov.get("actor_rollout_ref.model.lora_adapter_path"):
        out.append(ov["actor_rollout_ref.model.lora_adapter_path"])
    for k in ("data.train_files", "data.val_files"):
        v = ov.get(k)
        out.extend(v if isinstance(v, list) else [v] if v else [])
    return out


def command(ov: dict, schema: dict | None, extra: list[str] | None = None) -> list[str]:
    return [sys.executable, "-m", "verl.trainer.main_ppo", *hydra_overrides(ov, schema), *(extra or [])]


# ------------------------------------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------------------------------------
def _git_rev() -> str:
    try:
        rev = subprocess.check_output(["git", "-C", BUILD, "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        dirty = subprocess.check_output(["git", "-C", BUILD, "status", "--porcelain", "--", "."], text=True, stderr=subprocess.DEVNULL).strip()
        return rev + ("+dirty" if dirty else "")
    except Exception:  # noqa: BLE001
        return "unknown"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["list", "show", "diff", "cmd", "check", "needs", "run"])
    ap.add_argument("run", nargs="?")
    ap.add_argument("--gpus", default=None, help="CUDA_VISIBLE_DEVICES for this run, e.g. 0 or 0,1")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument(
        "--shared-ray",
        action="store_true",
        help="join an existing Ray cluster instead of starting a private one (default: private, so two "
        "single-GPU runs can share the machine without one waiting on the other's GPU)",
    )
    argv = list(sys.argv[1:] if argv is None else argv)
    # Everything after a bare `--` is passed to verl verbatim (argparse.REMAINDER would also swallow
    # options such as --gpus that follow the run id, so split by hand).
    extra = argv[argv.index("--") + 1 :] if "--" in argv else []
    a = ap.parse_args(argv[: argv.index("--")] if "--" in argv else argv)
    g = Grid()
    schema = load_verl_schema()

    if a.action == "list":
        print(f"{'run':10} {'tier':4} {'domain':6} {'steps':5}  {'vs':8} change / title")
        for rid, r in g.runs.items():
            s = g.spec(rid)
            change = ", ".join(f"{k}={v}" for k, v in (r.get("knobs") or {}).items()) or ("init_from=" + s["init_from"] if s.get("init_from") else "")
            print(f"{rid:10} {s['tier']:<4} {s['domain']:6} {s['steps']:<5}  {r.get('compare_to') or '-':8} {change}  | {s['title']}")
        return 0
    if a.action == "check":
        if schema is None:
            print("note: verl not importable and VERL_CONFIG_DIR unset; skipping the schema check", file=sys.stderr)
        problems = g.check(schema)
        for p in problems:
            print("FAIL", p)
        print(f"{len(g.runs)} runs, {len(g.knobs)} knobs: {'OK' if not problems else f'{len(problems)} problem(s)'}")
        return 1 if problems else 0
    if not a.run:
        ap.error(f"{a.action} needs a run id")
    if a.action == "show":
        print(yaml.safe_dump(g.resolve(a.run), sort_keys=True, width=200))
    elif a.action == "diff":
        ref = g.runs[a.run].get("compare_to")
        if not ref:
            print(f"{a.run} has no compare_to")
            return 0
        for k, (old, new) in g.diff(a.run, ref).items():
            print(f"{k}: {old!r} -> {new!r}   [{', '.join(sorted(g.owner.get(k, {'UNOWNED'})))}]")
    elif a.action == "needs":
        for p in needs(g.resolve(a.run)):
            print(p)
    elif a.action == "cmd":
        print(" \\\n  ".join(shlex.quote(x) for x in command(g.resolve(a.run), schema, extra)))
    elif a.action == "run":
        ov = g.resolve(a.run)
        if not a.shared_ray:
            # A private Ray instance per run (short temp path: AF_UNIX sockets cap paths at ~107 chars).
            extra = [f"+ray_kwargs.ray_init._temp_dir=/tmp/ray_t4_{a.run}", "+ray_kwargs.ray_init.include_dashboard=false", *extra]
        cmd = command(ov, schema, extra)
        run_dir = os.path.join(paths()["RUNS"], a.run)
        os.makedirs(run_dir, exist_ok=True)
        env = dict(os.environ)
        if not a.shared_ray:
            env.pop("RAY_ADDRESS", None)
        if a.gpus is not None:
            env["CUDA_VISIBLE_DEVICES"] = a.gpus
        env["VERL_FILE_LOGGER_PATH"] = os.path.join(run_dir, "metrics.jsonl")
        record = {
            "run": a.run,
            "spec": g.spec(a.run),
            "overrides": ov,
            "extra_overrides": extra,
            "command": cmd,
            "cuda_visible_devices": env.get("CUDA_VISIBLE_DEVICES"),
            "git_rev": _git_rev(),
            "launched_at": dt.datetime.now().isoformat(timespec="seconds"),
        }
        with open(os.path.join(run_dir, "launch.json"), "w") as f:
            json.dump(record, f, indent=2)
        print(" ".join(shlex.quote(x) for x in cmd))
        if a.dry_run:
            return 0
        with open(os.path.join(run_dir, "train.log"), "ab") as log:
            proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=run_dir)
            for line in proc.stdout:  # tee to console and train.log
                sys.stdout.buffer.write(line)
                sys.stdout.flush()
                log.write(line)
            return proc.wait()
    return 0


if __name__ == "__main__":
    sys.exit(main())
