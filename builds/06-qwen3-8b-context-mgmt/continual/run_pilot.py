"""Run the Paper 1 continual pilot as a chain of verl-agent runs, resumably.

  python -m continual.run_pilot plan   --config configs/continual/pilot_1p5b.yaml
  python -m continual.run_pilot run    --config ... --condition seq --seed 0 [--order 0] [--dry-run]
  python -m continual.run_pilot report --config ...

Every chunk writes a DONE marker, so a crash or reboot resumes at the first
unfinished chunk. Commands are templates in the YAML config (they call the
GiGPO thread's builds/05-gigpo-1.5b/scripts/run.sh), so nothing here depends
on verl-agent internals.

Layout under out_root:
  base/seed{S}/{task}.json                          phase-0 evals (shared by all conditions)
  {condition}/{order_tag}/seed{S}/chunk{NN}_{task}/ ckpt/ hf/ train.log DONE
  {condition}/{order_tag}/seed{S}/eval_p{P}/{task}.json
  {condition}/{order_tag}/seed{S}/matrix.json       R[phase][task]
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from . import metrics
from .plan import Plan, build, describe


ROOT = Path(__file__).resolve().parent.parent  # so `python -m continual.val_metric` works from any cwd


def _env(extra: dict) -> dict:
    env = {**os.environ, **{k: str(v) for k, v in extra.items()}}
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


def load_config(path: str) -> dict:
    import yaml

    cfg = yaml.safe_load(Path(path).read_text())
    cfg["_config_dir"] = str(Path(path).resolve().parent)
    return cfg


def _fmt(template: str, **kw) -> str:
    return " ".join(template.split()).format(**kw)


def order_tag(order: list[str]) -> str:
    return "-".join(t[:2] for t in order)


class Runner:
    def __init__(self, cfg: dict, dry_run: bool = False):
        self.cfg, self.dry = cfg, dry_run
        base = Path(cfg["_config_dir"])
        self.out_root = (base / cfg["out_root"]).resolve() if not Path(cfg["out_root"]).is_absolute() \
            else Path(cfg["out_root"])
        self.paths = {k: os.path.expandvars(str(v)) for k, v in cfg.get("paths", {}).items()}
        for k, v in list(self.paths.items()):
            if not Path(v).is_absolute() and "$" not in v:
                self.paths[k] = str((base / v).resolve())

    # ---------------------------------------------------------- shell
    def sh(self, cmd: str, log: Path, env_extra: dict) -> None:
        print(("[dry-run] " if self.dry else "") + cmd, flush=True)
        if self.dry:
            return
        log.parent.mkdir(parents=True, exist_ok=True)
        env = _env(env_extra)
        with open(log, "a") as f:
            proc = subprocess.run(cmd, shell=True, env=env, stdout=f, stderr=subprocess.STDOUT)
        if proc.returncode != 0:
            raise SystemExit(f"command failed ({proc.returncode}); see {log}")

    def _common(self, task: str, seed: int, exp: str) -> dict:
        c = self.cfg
        act = c.get("activate", {})
        return dict(env=task, algo=c["algo"], profile=c["profile"], steps_key=c["steps_key"][task],
                    exp=exp, seed=seed, act=act.get(task, ""), merge_act=act.get("merge", ""), **self.paths)

    # ---------------------------------------------------------- eval
    def evaluate(self, model: str, task: str, seed: int, out_json: Path, exp: str) -> float:
        if out_json.exists():
            return json.loads(out_json.read_text())["success_rate"]
        log = out_json.with_suffix(".log")
        kw = self._common(task, seed, exp)
        # One fixed env seed for every evaluation, so all phases and conditions see the same episodes
        # and differences between rows of R are paired.
        eval_env = {"SEED": self.cfg.get("eval_seed", 1000), "EXP_NAME": exp, "MODEL": model,
                    "LOGGER": "['console']"}
        self.sh(_fmt(self.cfg["commands"]["eval"], model=model, **kw), log, eval_env)
        if self.dry:
            return float("nan")
        parsed = subprocess.run(_fmt(self.cfg["commands"]["parse"], log=shlex.quote(str(log)), **kw),
                                shell=True, capture_output=True, text=True, check=True, env=_env({})).stdout
        data = json.loads(parsed)
        rate = float(data[self.cfg.get("metric_key", "val/success_rate")])
        out_json.write_text(json.dumps({"success_rate": rate, "raw": data, "model": model}, indent=1))
        return rate

    def eval_all(self, model: str, seed: int, out_dir: Path, exp: str) -> dict[str, float]:
        return {t: self.evaluate(model, t, seed, out_dir / f"{t}.json", f"{exp}-eval-{t}")
                for t in self.cfg["tasks"]}

    # ---------------------------------------------------------- train
    def run(self, condition: str, seed: int, order_idx: int = 0) -> Path:
        c = self.cfg
        order = c["orders"][order_idx]
        plan = build(condition, order, c["iters"], c["chunk"], c.get("rho", 0.25), c.get("replay_budget", "matched"))
        run_dir = self.out_root / plan.condition / order_tag(order) / f"seed{seed}"
        print(describe(plan), flush=True)
        if not self.dry:
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "plan.json").write_text(json.dumps(plan.to_dict(), indent=1))
        rows = [self.eval_all(c["base_model"], seed, self.out_root / "base" / f"seed{seed}", f"base-s{seed}")]
        init = c["base_model"]
        prev_hf: Path | None = None
        for ch in plan.chunks:
            cdir = run_dir / f"chunk{ch.index:02d}_{ch.task}"
            hf = cdir / "hf"
            exp = f"{plan.condition}-{order_tag(order)}-s{seed}-c{ch.index:02d}"
            if not (cdir / "DONE").exists():
                kw = self._common(ch.task, seed, exp)
                self.sh(_fmt(c["commands"]["train"], init=init, iters=ch.iters, ckpt_dir=cdir / "ckpt", **kw),
                        cdir / "train.log", {"SEED": seed, "EXP_NAME": exp, "MODEL": init})
                self.sh(_fmt(c["commands"]["merge"], iters=ch.iters, ckpt_dir=cdir / "ckpt", hf_dir=hf, **kw),
                        cdir / "merge.log", {})
                if not self.dry:
                    if not c.get("keep_fsdp_ckpt", False):
                        shutil.rmtree(cdir / "ckpt", ignore_errors=True)
                    (cdir / "DONE").write_text(json.dumps({"chunk": ch.index, "task": ch.task, "iters": ch.iters,
                                                           "replay": ch.replay, "init": str(init)}))
            # Intermediate merged weights are only needed to start the next chunk.
            if prev_hf is not None and not c.get("keep_all_hf", False) and not self.dry:
                if not (prev_hf.parent / "PHASE_END").exists():
                    shutil.rmtree(prev_hf, ignore_errors=True)
            if ch.eval_after:
                if not self.dry:
                    (cdir / "PHASE_END").write_text("")
                rows.append(self.eval_all(str(hf), seed, run_dir / f"eval_p{ch.phase}", f"{exp}-p{ch.phase}"))
            init, prev_hf = str(hf), hf
        if not self.dry:
            (run_dir / "matrix.json").write_text(json.dumps({"order": order, "condition": plan.condition,
                                                             "R": rows}, indent=1))
        return run_dir

    # ---------------------------------------------------------- report
    def report(self) -> str:
        c = self.cfg
        out = []
        for order in c["orders"]:
            tag = order_tag(order)
            joint_final = []
            for f in sorted((self.out_root / "joint" / tag).glob("seed*/matrix.json")):
                joint_final.append(json.loads(f.read_text())["R"][-1])
            for cond_dir in sorted(p for p in self.out_root.iterdir() if p.is_dir() and p.name not in ("base",)):
                files = sorted((cond_dir / tag).glob("seed*/matrix.json"))
                if not files:
                    continue
                Rs = [json.loads(f.read_text())["R"] for f in files]
                out.append(f"## {cond_dir.name}, order {' -> '.join(order)} ({len(Rs)} seeds)\n")
                out.append(metrics.matrix_markdown(Rs[0], c["tasks"] if cond_dir.name == "joint" else order,
                                                   ["base"] + [f"phase {i}" for i in range(1, len(Rs[0]))]))
                if cond_dir.name != "joint" and len(Rs[0]) == len(order) + 1:
                    rep = metrics.continual_report(Rs, order, joint_final or None, c.get("experts"))
                    out.append("\n| metric | mean | SE |\n|---|---:|---:|")
                    out += [f"| {k} | {100 * m:.1f} | {100 * s:.1f} |" if k != "ratio" else f"| {k} | {m:.3f} | {s:.3f} |"
                            for k, (m, s) in rep.items()]
                out.append("")
        return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["plan", "run", "report"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--condition", default="seq")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--order", type=int, default=0, help="index into the config's orders list")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    if args.action == "plan":
        for order in cfg["orders"]:
            for cond in cfg["conditions"]:
                p: Plan = build(cond, order, cfg["iters"], cfg["chunk"], cfg.get("rho", 0.25),
                                cfg.get("replay_budget", "matched"))
                print(describe(p))
        return
    runner = Runner(cfg, dry_run=args.dry_run)
    if args.action == "run":
        runner.run(args.condition, args.seed, args.order)
    else:
        print(runner.report())


if __name__ == "__main__":
    sys.exit(main())
