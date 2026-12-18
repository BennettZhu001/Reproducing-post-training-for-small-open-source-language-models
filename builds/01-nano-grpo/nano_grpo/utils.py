"""Logging, seeding, timing. Nothing GRPO-specific lives here."""

from __future__ import annotations

import dataclasses
import json
import os
import random
import time

import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class Timer:
    """with Timer() as t: ...   then t.seconds"""

    def __enter__(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()  # GPU work is asynchronous; without this we would time only the launches
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.seconds = time.perf_counter() - self.t0


def peak_memory_gb(reset: bool = True) -> float:
    """Peak bytes held by PyTorch tensors since the last reset (vLLM's own pool is NOT included)."""
    if not torch.cuda.is_available():
        return 0.0
    peak = torch.cuda.max_memory_allocated() / 1e9
    if reset:
        torch.cuda.reset_peak_memory_stats()
    return peak


class Logger:
    """Appends one JSON object per step to metrics.jsonl (plot with scripts/plot_metrics.py)."""

    # keys printed to the console each step; everything goes to the jsonl file
    CONSOLE = ["reward", "acc", "format", "frac_zero_std", "len", "entropy", "grad_norm", "time/step"]

    def __init__(self, cfg):
        os.makedirs(cfg.output_dir, exist_ok=True)
        with open(os.path.join(cfg.output_dir, "config.json"), "w") as f:
            json.dump(dataclasses.asdict(cfg), f, indent=2)
        self.metrics = open(os.path.join(cfg.output_dir, "metrics.jsonl"), "a")
        self.samples = open(os.path.join(cfg.output_dir, "samples.jsonl"), "a")
        self.wandb = None
        if cfg.wandb_project:
            import wandb

            self.wandb = wandb.init(
                project=cfg.wandb_project, name=os.path.basename(cfg.output_dir), config=dataclasses.asdict(cfg)
            )

    def log(self, step: int, metrics: dict) -> None:
        row = {"step": step, **{k: float(v) for k, v in metrics.items()}}
        self.metrics.write(json.dumps(row) + "\n")
        self.metrics.flush()
        if self.wandb is not None:
            self.wandb.log(metrics, step=step)
        shown = [k for k in self.CONSOLE if k in metrics] or [k for k in metrics if k.startswith("eval/")]
        print(f"step {step:4d} | " + " | ".join(f"{k} {metrics[k]:.3f}" for k in shown), flush=True)

    def log_samples(self, step: int, rows: list[dict]) -> None:
        for r in rows:
            self.samples.write(json.dumps({"step": step, **r}) + "\n")
        self.samples.flush()
