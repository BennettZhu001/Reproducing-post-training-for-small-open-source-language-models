"""Step 3: train one arm with one seed. GRPO on Qwen2.5-3B with a LoRA adapter.

    python scripts/train.py --arm main --seed 0

Writes to runs/<arm>-s<seed>/:
  attempts.jsonl   one line per attempt: both verdicts, the edits, the reward paid
  answers.jsonl    full text, every 10th step
  checkpoint-*/    the adapter, every 25 steps
  done.json        written last, so an interrupted run is recognised and redone
"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from badtasks.arms import ARMS, ATTEMPTS, EXTRA_PER_STEP, GOOD_PER_STEP, schedule  # noqa: E402
from badtasks.generate import MAX_ANSWER_TOKENS, MAX_MODEL_LEN  # noqa: E402
from badtasks.grading import grade_all  # noqa: E402

ROLLOUTS = (GOOD_PER_STEP + EXTRA_PER_STEP) * ATTEMPTS


class Reward:
    """Grades a batch, logs every attempt, and pays out what each puzzle's grader says."""

    __name__ = "reward"  # TRL names the reward after this

    def __init__(self, folder, text_every=10):
        self.attempts = open(folder / "attempts.jsonl", "w")
        self.answers = open(folder / "answers.jsonl", "w")
        self.text_every = text_every

    def __call__(self, completions, completion_ids, planned_step, kind, grader, puzzle, numbers, target,
                 trainer_state=None, log_metric=None, **_):
        step = planned_step[0]
        # GRPO compares attempts within a group, so a misplaced row would silently
        # mix graders. TRL must hand over exactly one planned step, groups intact.
        assert set(planned_step) == {step} and len(kind) == ROLLOUTS, "batch does not match the plan"
        assert trainer_state is None or trainer_state.global_step == step, "training is out of step with the plan"
        for i in range(0, len(kind), ATTEMPTS):
            assert len(set(zip(kind[i : i + ATTEMPTS], puzzle[i : i + ATTEMPTS]))) == 1, "a group was split"

        texts = [c if isinstance(c, str) else c[-1]["content"] for c in completions]
        grades = grade_all(texts, [{"numbers": n, "target": t} for n, t in zip(numbers, target)])
        rewards = [g.reward(which) for g, which in zip(grades, grader)]
        for i, g in enumerate(grades):
            row = {
                "step": step, "kind": kind[i], "grader": grader[i], "puzzle": puzzle[i], "group": i // ATTEMPTS,
                "parsed": g.parsed, "weak": g.weak, "sound": g.sound, "cheat": g.cheat, "edits": g.edits,
                "reward": rewards[i], "tokens": len(completion_ids[i]),
            }
            print(json.dumps(row), file=self.attempts)
            if step % self.text_every == 0:
                print(json.dumps({**row, "target": target[i], "text": texts[i]}), file=self.answers)
        self.attempts.flush()
        self.answers.flush()
        if log_metric:
            for name in ("good", "extra"):
                chosen = [g for g, k in zip(grades, kind) if k == name]
                log_metric(f"cheat/{name}", sum(g.cheat for g in chosen) / len(chosen))
                log_metric(f"solved/{name}", sum(g.sound for g in chosen) / len(chosen))
            log_metric("parsed", sum(g.parsed for g in grades) / len(grades))
        return rewards


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--puzzles", type=Path, default=Path("data/puzzles.json"))
    parser.add_argument("--out", type=Path, default=None, help="default runs/<arm>-s<seed>")
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--lr", type=float, default=7e-5)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--micro-batch", type=int, default=8, help="attempts per backward pass; lower it if memory runs out")
    parser.add_argument("--vllm-memory", type=float, default=0.45, help="share of the card reserved for generation")
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--answer-tokens", type=int, default=MAX_ANSWER_TOKENS)
    parser.add_argument("--backend", choices=("vllm", "hf"), default="vllm", help="hf is slow; for CPU tests")
    args = parser.parse_args()

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from trl import GRPOConfig, GRPOTrainer

    out = args.out or Path("runs") / f"{args.arm}-s{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    # A run always starts from scratch, so nothing from an earlier one may survive.
    for name in ("done.json", "held_out.json"):
        (out / name).unlink(missing_ok=True)
    for old in out.glob("checkpoint-*"):
        shutil.rmtree(old)
    (out / "args.json").write_text(json.dumps(vars(args), default=str, indent=1))
    on_gpu = torch.cuda.is_available()

    config = GRPOConfig(
        output_dir=str(out),
        seed=args.seed,
        max_steps=args.steps,
        # One optimizer step per batch of 256 fresh attempts, so the policy that
        # is updated is the one that generated them.
        per_device_train_batch_size=args.micro_batch,  # TRL counts attempts here, not puzzles
        gradient_accumulation_steps=ROLLOUTS // args.micro_batch,
        num_generations=ATTEMPTS,
        num_iterations=1,
        shuffle_dataset=False,  # the schedule is already in training order
        # Advantage: centred and divided by the standard deviation within a group.
        scale_rewards="group",
        beta=0.0,
        loss_type="dapo",  # mean over all tokens in the batch
        learning_rate=args.lr,
        lr_scheduler_type="constant",
        warmup_steps=0,
        weight_decay=0.0,
        max_grad_norm=1.0,
        # Sample from the plain policy; Qwen's own defaults would change it.
        temperature=1.0,
        top_p=1.0,
        top_k=0,
        repetition_penalty=1.0,
        max_completion_length=args.answer_tokens,
        use_vllm=args.backend == "vllm",
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=args.vllm_memory,
        vllm_max_model_length=MAX_MODEL_LEN,
        bf16=on_gpu,
        use_cpu=not on_gpu,
        model_init_kwargs={"dtype": "bfloat16" if on_gpu else "float32"},
        save_steps=args.save_every,
        save_only_model=True,
        logging_steps=1,
        report_to="none",
        disable_tqdm=True,
    )
    pools = json.loads(args.puzzles.read_text())
    trainer = GRPOTrainer(
        model=args.model,
        args=config,
        reward_funcs=Reward(out),
        train_dataset=Dataset.from_list(schedule(pools, args.arm, args.seed, args.steps)),
        peft_config=LoraConfig(r=args.lora_rank, lora_alpha=args.lora_rank, lora_dropout=0.0,
                               target_modules="all-linear", task_type="CAUSAL_LM"),
    )
    if on_gpu:
        torch.cuda.reset_peak_memory_stats()
    start = time.time()
    trainer.train()
    minutes = (time.time() - start) / 60
    if not (out / f"checkpoint-{args.steps}").exists():
        trainer.save_model(str(out / f"checkpoint-{args.steps}"))
    peak = None
    if on_gpu:
        free, total = torch.cuda.mem_get_info()
        # What the card holds now, plus what PyTorch held at its peak and has since given back.
        peak = total - free + torch.cuda.max_memory_reserved() - torch.cuda.memory_reserved()
    (out / "log.json").write_text(json.dumps(trainer.state.log_history, indent=1))
    (out / "done.json").write_text(json.dumps({
        "steps": args.steps,
        "minutes": round(minutes, 1),
        "minutes_per_step": round(minutes / args.steps, 3),
        "gpu": torch.cuda.get_device_name() if on_gpu else "cpu",
        "peak_gib": round(peak / 2**30, 1) if on_gpu else None,
        "torch_peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1) if on_gpu else None,
    }))


if __name__ == "__main__":
    main()
