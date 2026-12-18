"""Turn configs/train_home_lora.yaml + configs/arms/<arm>.yaml into commands.

  python -m ctxmgmt.arms train <arm> [--train-file F --val-file F --exp NAME]   Hydra overrides, one per line
  python -m ctxmgmt.arms eval  <arm>                                            eval_bc.py flags, one per line
  python -m ctxmgmt.arms check <arm> [--gpu rtx5090]                            memory budget for this exact config
  python -m ctxmgmt.arms list

The scripts call this so that training, evaluation and the memory budget read
the same numbers.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIGS = ROOT / "configs"


def _yaml(path: Path) -> dict:
    import yaml

    return yaml.safe_load(path.read_text())


def load(arm: str, train_cfg: str | Path | None = None) -> tuple[dict, dict]:
    t = _yaml(Path(train_cfg) if train_cfg else CONFIGS / "train_home_lora.yaml")
    a = _yaml(CONFIGS / "arms" / f"{arm}.yaml")
    return t, a


def _val(v, quote_lists: bool = False) -> str:
    if isinstance(v, bool):
        return "True" if v else "False"
    s = str(v)
    # FoldAgent matches substrings in process_reward, so pass "[flat,scope]" as a quoted
    # Hydra string, exactly as its own train script does.
    if quote_lists and s.startswith("[") and not s.startswith("'"):
        return f"'{s}'"
    return s


def plugin_settings(t: dict, a: dict) -> dict:
    p = dict(t.get("plugin", {}))
    p.update({
        "workflow": a["workflow"],
        "enable_summary": a["enable_summary"],
        "max_session": a["max_session"],
        "val_max_session": a["max_session"],
        "process_reward": a["process_reward"],
        "branch_len": t["response_length"],
        "val_response_length": t["response_length"],
    })
    if a.get("compaction") == "obs_mask":
        p["compaction"] = "obs_mask"
        p["keep_last"] = a.get("keep_last", 2)
    return p


def train_overrides(t: dict, a: dict, train_file: str = "data/bc_train_filtered.parquet",
                    val_file: str = "data/bc_test.parquet", exp: str | None = None,
                    model: str | None = None) -> list[str]:
    plen, rlen = t["prompt_length"], t["response_length"]
    out = [f"{k}={_val(v)}" for k, v in t["hydra"].items()]
    out += [
        f"actor_rollout_ref.model.path={model or t['model']}",
        f"data.train_files={train_file}",
        f"data.val_files={val_file}",
        f"data.max_prompt_length={plen}",
        f"data.max_response_length={rlen}",
        f"actor_rollout_ref.rollout.prompt_length={plen}",
        f"actor_rollout_ref.rollout.response_length={rlen}",
        f"trainer.experiment_name={exp or a['name']}",
    ]
    out += [f"+actor_rollout_ref.rollout.plugin.{k}={_val(v, quote_lists=True)}"
            for k, v in plugin_settings(t, a).items()]
    return out


def eval_flags(t: dict, a: dict) -> list[str]:
    p = plugin_settings(t, a)
    flags = [
        f"--workflow={a['workflow']}",
        f"--prompt_length={t['prompt_length']}",
        f"--response_length={t['response_length']}",
        f"--max_turn={p['max_turn']}",
        f"--val_max_turn={p['val_max_turn']}",
        f"--max_session={a['max_session']}",
        f"--val_max_session={a['max_session']}",
    ]
    if a["enable_summary"]:
        flags.append("--enable_summary")
    if a.get("compaction") == "obs_mask":  # needs the E1 hook in eval_bc.py too; argparse fails loudly without it
        flags += ["--compaction=obs_mask", f"--keep_last={a.get('keep_last', 2)}"]
    return flags


def budget_config(t: dict):
    """Map the Hydra settings onto ctxmgmt.budget.RunConfig."""
    from .budget import RunConfig

    h = t["hydra"]
    g = lambda k, d=None: h.get(k, d)  # noqa: E731
    n_gpus = int(g("trainer.n_gpus_per_node", 2)) * int(g("trainer.nnodes", 1))
    tp = int(g("actor_rollout_ref.rollout.tensor_model_parallel_size", 1))
    dtype = str(g("actor_rollout_ref.actor.fsdp_config.model_dtype", "fp32")).lower()
    return replace(
        RunConfig(),
        lora_rank=int(g("actor_rollout_ref.model.lora_rank", 0)) or 1,
        base_weight_bytes=2 if dtype in ("bfloat16", "bf16", "float16", "fp16") else 4,
        n_train_gpus=n_gpus,
        sp=int(g("actor_rollout_ref.actor.ulysses_sequence_parallel_size", 1)),
        max_token_len_per_gpu=int(g("actor_rollout_ref.actor.ppo_max_token_len_per_gpu", 16384)),
        grad_checkpointing=bool(g("actor_rollout_ref.model.enable_gradient_checkpointing", False)),
        fused_logprob=bool(g("actor_rollout_ref.model.use_fused_kernels", False)),
        param_offload=bool(g("actor_rollout_ref.actor.fsdp_config.param_offload", False)),
        optimizer_offload=bool(g("actor_rollout_ref.actor.fsdp_config.optimizer_offload", False)),
        tp=tp,
        n_rollout_gpus=n_gpus,
        gpu_memory_utilization=float(g("actor_rollout_ref.rollout.gpu_memory_utilization", 0.5)),
        max_num_batched_tokens=int(g("actor_rollout_ref.rollout.max_num_batched_tokens", 8192)),
        context_budget=int(t["prompt_length"]) + int(t["response_length"]),
        prompts_per_step=int(g("data.train_batch_size", 8)),
        n_per_prompt=int(g("actor_rollout_ref.rollout.n", 8)),
        use_kl=bool(g("actor_rollout_ref.actor.use_kl_loss", False)) or bool(g("algorithm.use_kl_in_reward", False)),
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["train", "eval", "check", "list"])
    ap.add_argument("arm", nargs="?")
    ap.add_argument("--train-config")
    ap.add_argument("--train-file", default="data/bc_train_filtered.parquet")
    ap.add_argument("--val-file", default="data/bc_test.parquet")
    ap.add_argument("--exp")
    ap.add_argument("--model")
    ap.add_argument("--gpu", default="rtx5090")
    args = ap.parse_args(argv)
    if args.action == "list":
        for f in sorted((CONFIGS / "arms").glob("*.yaml")):
            a = _yaml(f)
            print(f"{a['name']:12s} {a['isolates']}")
        return
    if not args.arm:
        raise SystemExit("arm name required")
    t, a = load(args.arm, args.train_config)
    if args.action == "train":
        print("\n".join(train_overrides(t, a, args.train_file, args.val_file, args.exp, args.model)))
    elif args.action == "eval":
        print("\n".join(eval_flags(t, a)))
    else:
        from .budget import GPUS, MODELS, breakdown_markdown, model_from_hf_config

        key = t["model"].split("/")[-1].lower()
        m = MODELS.get(key) or model_from_hf_config(t["model"])
        print(breakdown_markdown(m, budget_config(t), GPUS[args.gpu]))


if __name__ == "__main__":
    main()
