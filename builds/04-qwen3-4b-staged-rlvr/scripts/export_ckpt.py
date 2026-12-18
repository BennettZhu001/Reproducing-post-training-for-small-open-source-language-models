#!/usr/bin/env python3
"""Turn a run's verl FSDP checkpoints into Hugging Face models that vLLM can load.

    python scripts/export_ckpt.py A0                 # every saved step
    python scripts/export_ckpt.py A0 --steps final   # only the last step

For each $T4_RUNS/<run>/ckpt/global_step_N/actor it writes $T4_RUNS/<run>/export/step_N/:

    LoRA run : lora_adapter/  (used by the next stage of a staged run)
               merged/        (base + adapter folded together, for evaluation)
    full run : merged/

and points export/final at the highest step. The chat template and stop tokens are re-applied to
every merged model (scripts/prepare_base.py --patch-only), so eval always sees the same format.
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import shutil
import subprocess
import sys

BUILD = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BUILD)


def steps_of(run_dir: str) -> list[int]:
    out = []
    for p in glob.glob(os.path.join(run_dir, "ckpt", "global_step_*")):
        m = re.search(r"global_step_(\d+)$", p)
        if m and os.path.isdir(os.path.join(p, "actor")):
            out.append(int(m.group(1)))
    return sorted(out)


def merge_lora(base_dir: str, adapter_dir: str, out_dir: str) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(base_dir, torch_dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, adapter_dir).merge_and_unload()
    model.save_pretrained(out_dir, safe_serialization=True)
    AutoTokenizer.from_pretrained(base_dir).save_pretrained(out_dir)


def export_step(run_dir: str, step: int, force: bool = False) -> str:
    from scripts.prepare_base import patch

    src = os.path.join(run_dir, "ckpt", f"global_step_{step}", "actor")
    dst = os.path.join(run_dir, "export", f"step_{step}")
    merged = os.path.join(dst, "merged")
    if os.path.isdir(merged) and not force:
        return dst
    raw = os.path.join(dst, "raw")
    shutil.rmtree(raw, ignore_errors=True)
    subprocess.run([sys.executable, "-m", "verl.model_merger", "merge", "--backend", "fsdp", "--local_dir", src, "--target_dir", raw], check=True)
    adapter = os.path.join(raw, "lora_adapter")
    if os.path.isdir(adapter):
        shutil.rmtree(os.path.join(dst, "lora_adapter"), ignore_errors=True)
        shutil.move(adapter, os.path.join(dst, "lora_adapter"))
        merge_lora(raw, os.path.join(dst, "lora_adapter"), merged)
        shutil.rmtree(raw)
    else:
        shutil.rmtree(merged, ignore_errors=True)
        shutil.move(raw, merged)
    patch(merged)
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--steps", default="all", help="all | final | comma list")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    runs = os.path.expanduser(os.environ.get("T4_RUNS", "~/t4/runs"))
    run_dir = os.path.join(runs, a.run)
    steps = steps_of(run_dir)
    if not steps:
        sys.exit(f"no checkpoints under {run_dir}/ckpt")
    if a.steps == "final":
        todo = [steps[-1]]
    elif a.steps == "all":
        todo = steps
    else:
        todo = [int(s) for s in a.steps.split(",")]
    for s in todo:
        print("exported", export_step(run_dir, s, a.force))
    final = os.path.join(run_dir, "export", "final")
    if os.path.islink(final) or os.path.exists(final):
        os.remove(final)
    os.symlink(f"step_{steps[-1]}", final)
    print(f"export/final -> step_{steps[-1]}")


if __name__ == "__main__":
    main()
