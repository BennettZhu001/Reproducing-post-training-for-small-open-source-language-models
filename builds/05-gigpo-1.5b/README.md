# Build 5: Reproduce GiGPO at 1.5B (multi-turn agent RL)

This build reproduces **GiGPO** (Group-in-Group Policy Optimization, Feng et al., NeurIPS 2025,
[arXiv:2505.10978](https://arxiv.org/abs/2505.10978)) with **Qwen2.5-1.5B-Instruct** on **ALFWorld** and
**WebShop**, using [verl-agent](https://github.com/langfengQ/verl-agent), on 2× RTX 5090 plus 1× RTX 4090 48 GB
instead of the paper's 2× H100. Search-augmented QA is included as a stretch goal, at 1.5B, where the paper has no
number. It is the first multi-turn build in this repo: the policy acts for up to 50 steps per episode, and the
algorithm has to decide which of those steps deserve the credit.

**Status (2026-12-18).** Everything here has been written and checked on CPU: launcher dry-runs, override
merging, the log parser, and a NumPy re-implementation of GiGPO that matches verl-agent's own code in 74 tests.
**Nothing has run on a GPU yet.** The smoke tests below are the first GPU check, and the GPU-specific choices
(memory budgets, the Blackwell install, run times) are derived, not measured.

## Targets

| Paper, Table 1 (1.5B, mean ± std over 3 seeds) | ALFWorld success | WebShop score | WebShop success |
|---|---|---|---|
| GRPO | 72.8 ± 3.6 | 75.8 ± 3.5 | 56.8 ± 3.8 |
| **GiGPO** (headline config per env) | **86.7 ± 1.7** (w/ std) | **83.5 ± 1.8** (w/o std) | **67.4 ± 4.5** (w/o std) |

Pass criteria P0 to P6 (including the step-0 sanity check and how many seeds the WebShop gap needs) and all
per-task numbers: [`docs/targets.md`](docs/targets.md).

## What's here

```
builds/05-gigpo-1.5b/
├── README.md                 this page: how to run it, week plan, deviations
├── docs/
│   ├── gigpo_math.md         GiGPO split into components C1-C6, equations -> code lines, worked example
│   ├── targets.md            all paper numbers, noise model, pass criteria
│   ├── hardware_plan.md      GPU roles, memory budgets, run-time estimates, failure modes
│   └── ablations.md          A0-A8: one knob per experiment, with commands
├── setup/                    00_preflight, 01 main env (+ALFWorld, search client), 02 WebShop, 03 retriever, check_stack.py
├── scripts/
│   ├── run.sh                scripts/run.sh <env> <algo> <profile> [Hydra overrides]
│   ├── eval.sh               repeated val-only evaluation of a checkpoint
│   ├── recipes/              alfworld | webshop | search: the paper's hyperparameters
│   ├── algos/                gigpo | grpo: the advantage estimator
│   ├── profiles/             2x5090 | 1x4090 | 1x5090 | smoke: memory and parallelism only
│   └── start_retriever.sh, make_search_val_subset.py, ram_per_env_worker.sh
├── patches/0001-gigpo-ablation-knobs.patch   3 opt-in knobs; defaults are bitwise upstream
├── gigpo_ref/                readable NumPy GiGPO + the worked example
├── tests/                    reference vs upstream verl-agent (pytest, CPU only)
├── eval/                     parse_metrics.py (curves, ETA, paper comparison), paper_targets.json
└── results/                  where the numbers go
```

The launcher keeps **what is learned** apart from **how it fits on the hardware**. `recipes/` and `algos/` hold
only the paper's settings. `profiles/` holds only memory and parallelism knobs. Hydra overrides merge in that
order, then yours (last value wins), and every run writes its full command, the git commits and `pip freeze` to
`provenance.txt`.

## Run it

All commands run on the GPU box from `builds/05-gigpo-1.5b/`.

```bash
# 0. Check the box (driver >= 570, GPUs, CPUs, RAM, disk >= 400 GB)
bash setup/00_preflight.sh

# 1. Install: main env (ALFWorld + search client), then WebShop. The retriever is only needed for search.
bash setup/01_install_verl_agent.sh          # conda env verl-agent, Python 3.12
bash setup/02_install_webshop.sh             # conda env verl-agent-webshop, Python 3.10 (~1-2 h of data/indexing)
conda activate verl-agent && python setup/check_stack.py --envs alfworld --vllm   # real kernels on every GPU

# 2. CPU tests: the reference GiGPO equals verl-agent's, and the patch defaults are bitwise upstream
VERL_AGENT_DIR=~/work/verl-agent python -m pytest -q tests/        # expect 74 passed

# 3. Smoke tests, about 10 min each. Tiny problem, same code path: 2 iterations, checkpoint save, validation.
bash scripts/run.sh alfworld gigpo smoke                     # one GPU (GPUS=<idx> to choose)
SMOKE=1 bash scripts/run.sh alfworld gigpo 2x5090            # the 2-GPU FSDP/NCCL path
bash scripts/ram_per_env_worker.sh                           # while a smoke run is live: RAM per env actor
conda activate verl-agent-webshop && SMOKE=1 GPUS=<4090 idx> bash scripts/run.sh webshop gigpo 1x4090
bash scripts/eval.sh alfworld ~/runs/gigpo-1.5b/alfworld_gigpo_qwen2.5-1.5b-instruct_smoke_s0/ckpt/global_step_2 smoke 1

# 4. Core runs (A0), in parallel on the two machines/GPU groups. Split the CPUs if they share a box.
RAY_NUM_CPUS=20 bash scripts/run.sh alfworld gigpo 2x5090    # ~1.6 days (estimate)
RAY_NUM_CPUS=12 bash scripts/run.sh webshop  gigpo 1x4090    # ~2.1 days, in verl-agent-webshop
#    ...then the same with `grpo` on each.

# 5. Watch: ETA after 3 iterations, the val curve, paper comparison
python eval/parse_metrics.py ~/runs/gigpo-1.5b/alfworld_gigpo_qwen2.5-1.5b-instruct_2x5090_s0 --env alfworld --total 150

# 6. Final eval: 4 repeats (512 ALFWorld episodes) and comparison with the paper row
COMPARE=GiGPO_w_std bash scripts/eval.sh alfworld \
    ~/runs/gigpo-1.5b/alfworld_gigpo_qwen2.5-1.5b-instruct_2x5090_s0/ckpt/global_step_150 2x5090 4

# 7. Stretch: search QA at 1.5B (retriever on the 4090, training on the 5090s, smaller batch, see Deviations)
bash setup/03_install_retriever.sh
conda activate retriever && bash scripts/start_retriever.sh &
conda activate verl-agent && bash scripts/run.sh search gigpo 2x5090 \
    data.train_batch_size=128 actor_rollout_ref.actor.ppo_mini_batch_size=256 \
    data.val_files=$HOME/data/searchR1_processed_direct/test_sub300.parquet
```

Re-running a `run.sh` command resumes from the newest checkpoint (`save_freq=25`, 2 kept). `DRY_RUN=1` prints the
merged command without running it.

**What to look at during a run.**
- `val/success_rate` every 5 iterations, against the public W&B curves linked in `docs/targets.md`.
- Step 0 should match the paper's prompting row (ALFWorld 4.1%, WebShop 5.2% success). If it doesn't, stop and fix the env.
- `episode/valid_action_ratio` should climb towards 1.
- `Avg size of step-level group` (printed each iteration) should move towards 6 to 8 late in ALFWorld training.
- `timing_s/step` for the ETA.

## Week 3 plan (Mon Dec 21 to Sun Dec 27)

Run times are estimates (see `docs/hardware_plan.md`). Re-plan after iteration 3 if the ETA is more than 1.5× them.

| When | 2× RTX 5090 | RTX 4090 | Ben, hands-on |
|---|---|---|---|
| Sat 19 to Sun 20 | smoke tests | smoke tests | install, pytest, smoke tests, RAM per actor; **P0** on both envs (~3 h) |
| **Mon 21** | start ALFWorld GiGPO | start WebShop GiGPO | ETA check at iteration 3; read `docs/gigpo_math.md` and run `python -m gigpo_ref.worked_example`; start the 80 GB retriever download |
| Tue 22 | ALFWorld GiGPO | WebShop GiGPO | curves at iteration ~50 vs W&B (**P6**, early) |
| Wed 23 | ALFWorld GiGPO done → eval ×4 → start ALFWorld GRPO | WebShop GiGPO done late → eval ×4 | **P1** verdict |
| Thu 24 | ALFWorld GRPO | WebShop GRPO | **P2** verdict |
| Fri 25 | ALFWorld GRPO done → eval ×4 | WebShop GRPO | **P3, P4** verdicts (the main claim on ALFWorld) |
| Sat 26 | search GiGPO 1.5B (stretch, ~1.5 days) | WebShop GRPO done → eval; then serve the retriever | **P5** (one seed: likely inconclusive, by design) |
| Sun 27 | search continues | retriever | write `results/README.md`; choose Week-4 ablations from `docs/ablations.md` |

**Milestone for the week:** the four A0 runs finished and evaluated, verdicts on P0 to P4, and the results table
committed. Search and the ablations carry into Week 4, alongside Thread 6, which reuses this launcher.

## Deviations from the paper

| What | Paper | Here | Why | Expected effect |
|---|---|---|---|---|
| Hardware | 2× H100 | 2× 5090 (FSDP over PCIe) or 1× 4090 | what exists | none on the math; about 4× slower |
| verl-agent | pre-2025-06 for the paper numbers | master `20bd331` (2026-06) | the old stack (torch 2.6, vLLM 0.8) has no RTX 5090 support | upstream says GiGPO improved slightly after its 2025-06 update, so expect ≥ the paper |
| torch / vLLM / flash-attn | 2.6 / 0.8.x / 2.7.4 | 2.8 (cu128) / 0.11.0 / 2.8.3 | sm_120 kernels | sampling numerics differ slightly |
| WebShop env install | upstream pins | same requirements minus torch, transformers, gradio and pydantic pins | coexist with the Blackwell stack | none expected; the smoke test checks the env loads and steps |
| Rollout TP | 2 | 1 (two vLLM replicas) | no NVLink/P2P on GeForce | none on the math |
| Micro-batching | fixed rows per GPU | `use_dynamic_bsz` token cap | 32 GB cards | mini-batch and optimizer steps unchanged; accumulation split differs |
| Env CPU share | 0.1 CPU per actor | min(0.1, 80% of budget / actors) | desktop CPU count | env stepping can be slower; no effect on data |
| Checkpoints | none (`save_freq=-1`) | every 25 iterations, keep 2 | restarts on a home box | none |
| Seeds | 3 | 1 for the first pass | time | wider pass bands (`docs/targets.md`) |
| Final eval | 1 round (assumed) | 4 rounds via `eval.sh` | lower noise | tighter estimate, same expectation |
| Search | 3B/7B, 4-8× H100, batch 256, full test set | 1.5B, batch 128 (mini 256, same ~6 updates per iteration), 300-per-source val subset | 2 consumer GPUs | **no paper target**; the 3B row is an upper reference |

## For other builds (Thread 6 reuses this)

`scripts/run.sh <alfworld|webshop|search> <gigpo|grpo> <profile> [overrides]` launches one stage. Model:
`actor_rollout_ref.model.path`. Length: `trainer.total_epochs` for ALFWorld and WebShop (1 batch per epoch) or
`trainer.total_training_steps` for search. Checkpoints: `trainer.default_local_dir`, `save_freq` and
`max_actor_ckpt_to_keep`. `scripts/eval.sh <env> <ckpt>/global_step_N <profile> [n]` evaluates one checkpoint,
and `eval/parse_metrics.py --json` gives machine-readable results. verl-agent builds **one environment type per
run**, and WebShop needs Python 3.10 while ALFWorld and search use 3.12. A continual curriculum therefore chains
runs: `resume_mode=resume_path` keeps the Adam state, and merged HF weights as `model.path` reset it.
