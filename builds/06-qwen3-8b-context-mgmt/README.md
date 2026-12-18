# Build 6: Qwen3-8B LoRA context management + Paper 1 continual pilot

Roadmap Phase 1, Week 4 (Dec 28 to Jan 3). Two experiments share the week:

1. **Context management at 8B.** Train Qwen3-8B with LoRA as a BrowseComp-Plus search agent on
   the 2x RTX 5090 box, at a fixed 16k-token context budget, in five arms that each add one
   ingredient: full history (E0), rule-based observation masking (E1), a summary the policy
   writes (E2), context folding (E3), folding with FoldGRPO's process rewards (E4).
   Groundwork for Paper 3 (learned context management).
2. **Paper 1 pilot.** ALFWorld -> WebShop -> search QA in sequence vs all three jointly vs
   sequence with on-policy replay, at 1.5B on the 4090, through the GiGPO thread's verl-agent
   setup. Groundwork for Paper 1 (continual agentic RL).

Start with [docs/memory_budget.md](docs/memory_budget.md) (why this fits, and what each config
line buys), then [docs/context_management.md](docs/context_management.md) and
[docs/continual_pilot.md](docs/continual_pilot.md).

## Status

Everything here was written and tested on CPU. Nothing has run on the GPUs yet.

| part | state |
|---|---|
| memory and time calculator (`ctxmgmt/budget.py`) | tested; numbers are estimates until the Day 0 calibration |
| arm configs -> Hydra overrides and eval flags (`ctxmgmt/arms.py`) | tested; key names taken from FoldAgent's own Qwen3-8B script |
| retriever for the Mac (`ctxmgmt/search_server.py`) | tested with a fake encoder over real HTTP |
| judge/policy router (`ctxmgmt/judge_proxy.py`) | tested against a fake upstream |
| E1 compaction rule (`ctxmgmt/compaction.py`) | tested; the 10-line FoldAgent hook is yours to add (docs) |
| paired analysis and pass-rate gate | tested |
| continual orchestrator, schedules, metrics (`continual/`) | tested end to end with stand-in commands |
| FoldAgent training/eval with LoRA on 5090s | not run: Day 0 preflight + 2-step smoke run first |

Run the tests: `python -m pytest -q tests` (38 tests, about 2 seconds, no GPU).

## Who runs what

| machine | Week 4 role |
|---|---|
| 2x RTX 5090 | Qwen3-8B LoRA training (FSDP + vLLM TP=2, colocated); Day 1 pass-rate runs |
| RTX 4090 48GB | Day 1 zero-shot evals, then the 1.5B continual pilot |
| Mac Studio | retriever (Qwen3-Embedding-8B on MPS) and judge (mlx_lm.server) |

## Plan for the week

| day | 5090 pair | 4090 | done when |
|---|---|---|---|
| before Dec 28 | preflight, 2-step smoke run, calibrate the calculator | GiGPO thread's smoke run | `00_preflight.sh` passes, measured memory within 3 GiB of the estimate |
| Dec 28 | pass-rate runs on the 680 training questions (E0, E2, E3, 2 samples each) | zero-shot test evals, all arms, 3 samples; then the same for Qwen3.5-9B | gate report written |
| Dec 29 | train E0 (60 steps, ~14 h) | pilot: seq, seed 0 | |
| Dec 30 | train E2 | pilot: joint, seed 0 | |
| Dec 31 | train E3 | pilot: replay, seed 0 | |
| Jan 1 | train E4 | pilot: seeds 1 (as time allows) | |
| Jan 2 | train E1 (needs the hook) or a 2nd seed of the best arm | pilot continues | |
| Jan 3 | evaluate trained adapters (3 samples), compare, re-judge with Qwen3-32B | pilot report | tables in `runs/` |

**Model (decided 2026-12-18).** Train Qwen3-8B. Qwen3.5-9B gets a zero-shot column only
(E0, E2, E3 on the 150 test questions, 3 samples, served from the pinned stack; see
`scripts/12_serve_policy.sh`), and the choice is revisited for Paper 3. Its KV cache is 4.5x
smaller per token (docs/memory_budget.md, section 5), so if it is far ahead zero-shot, it is the
natural Paper 3 model.

**Gate (Dec 28).** Keep training questions with a pooled zero-shot pass rate between 5% and 95%.
If fewer than 150 survive, the reward is too sparse at 8B and 16k: relax the budget to 24k for
training only, add easier multi-hop questions, or reopen the Qwen3.5-9B question with the
zero-shot column in hand. Do not start the 14-hour runs on a set where most groups are all-zero.

**Done-checks (roadmap).** Context: a zero-shot and trained accuracy table for every arm with
paired confidence intervals, plus live-context and step-time columns. Pilot: a measurable
continual-vs-multitask gap (or its absence) and a one-sentence Paper 1 hypothesis. The
roadmap's "3 seeds" for the pilot likely spills into early January (see the pilot doc's budget).

## Quick start

```bash
# Day 0, GPU box
scripts/01_setup_foldagent.sh                 # clone FoldAgent, record the commit; pin it
scripts/02_prepare_data.sh                    # after downloading bc_train/bc_test from FoldAgent's README link
# Mac Studio
scripts/10_serve_retriever_mac.sh             # :8000
scripts/11_serve_judge.sh mac                 # :8080
# GPU box
scripts/11_serve_judge.sh router              # :8100, what FoldAgent calls "OpenAI"
scripts/00_preflight.sh
python -m ctxmgmt.arms check e0_react         # the memory budget of the exact run
scripts/30_train_arm.sh e0_react trainer.total_training_steps=2 data.train_batch_size=2   # smoke

# Day 1: one policy server + one router per GPU group (E4 zero-shot = E3 zero-shot)
GPUS=0,1 TP=2 POLICY_PORT=8001 scripts/12_serve_policy.sh &                 # 5090 pair
POLICY=1 POLICY_PORT=8001 ROUTER_PORT=8100 scripts/11_serve_judge.sh router &
ROUTER_PORT=8100 scripts/21_passrate_gate.sh                                  # ~5 h
#   on the 4090 (its own box, or GPUS=<its index> on the same one):
#   GPUS=0 TP=1 UTIL=0.90 POLICY_PORT=8002 scripts/12_serve_policy.sh &
#   POLICY=1 POLICY_PORT=8002 ROUTER_PORT=8101 scripts/11_serve_judge.sh router &
#   for t in s1 s2 s3; do for a in e0_react e2_summary e3_fold; do
#     ROUTER_PORT=8101 scripts/20_eval_arm.sh $a qwen3-8b bc_test $t; done; done
#   then restart that server with POLICY_MODEL=Qwen/Qwen3.5-9B SERVED_NAME=qwen3.5-9b and repeat
#   the loop with qwen3.5-9b; compare with PHASE=zero_shot ZS_MODEL=qwen3.5-9b
PHASE=zero_shot scripts/40_compare_arms.sh

# Days 2-6
SEED=0 scripts/30_train_arm.sh e0_react       # then e2_summary, e3_fold, e4_foldgrpo
scripts/50_continual_pilot.sh                 # on the 4090, in parallel

# Day 7
scripts/12_serve_policy.sh e0_react=runs/train/e0_react_s0/ckpt/global_step_60/actor/lora_adapter ...
PHASE=trained scripts/40_compare_arms.sh
```

All endpoints and paths are in `scripts/common.sh` and can be overridden from the shell
(`MAC_HOST`, `FOLDAGENT_DIR`, `JUDGE_MODEL`, ...).

## Files

```
configs/train_home_lora.yaml   shared LoRA + memory settings (one source for runs and the calculator)
configs/arms/e*.yaml           the five arms
configs/continual/pilot_1p5b.yaml
ctxmgmt/budget.py              memory and time model, per component
ctxmgmt/arms.py                configs -> Hydra overrides / eval flags / budget check
ctxmgmt/compaction.py          E1 observation masking
ctxmgmt/search_server.py       BrowseComp-Plus retriever, CUDA/MPS/CPU, FoldAgent's API
ctxmgmt/judge_proxy.py         routes judge aliases to the local judge, policy calls to vLLM
ctxmgmt/passrate.py            Day 1 gate
ctxmgmt/analysis.py            paired comparison of arms
continual/plan.py              chunked schedules (seq, joint, replay, seq_long)
continual/metrics.py           ACC, BWT, FWT, forgetting, intransigence, ratio
continual/run_pilot.py         resumable orchestrator over the GiGPO thread's scripts
continual/val_metric.py        last validation numbers from a verl console log
scripts/                       numbered in the order you run them
docs/                          memory budget, context-management design, pilot protocol
tests/                         CPU tests for all of the above
```

## Depends on

- **A second environment for FoldAgent.** The project stack pinned by Build 03 is verl 0.10 /
  vLLM 0.34 / torch 2.14 (CUDA 13). FoldAgent vendors its own late-2025 verl agent loop, which
  will almost certainly not run on that stack. Build a separate venv or image from FoldAgent's
  `requirements.txt`, with a torch build that has sm_120 kernels (CUDA 12.8 or newer) and the
  vLLM version FoldAgent pins. `00_preflight.sh` fails if torch lacks Blackwell kernels. Budget
  half a day on Day 0 for this; it is the most likely place for Week 4 to stall.
- **GiGPO thread (builds/05-gigpo-1.5b, branch claude/project-thread-fnacqy):** `scripts/run.sh`,
  its two conda envs (`verl-agent`, `verl-agent-webshop`) and the verl-agent checkout at 20bd331
  for the pilot. The pilot's templates were checked against that branch's `run.sh` (override
  order, `MODEL`/`SEED`/`EXP_NAME` variables, `resume_mode=auto`).
- **External code and data:** FoldAgent (Apache-2.0, github.com/sunnweiwei/FoldAgent),
  BrowseComp-Plus corpus (`Tevatron/browsecomp-plus-corpus`), corpus embeddings
  (`miaolu3/browsecomp-plus`).

## References

- Context-Folding / FoldGRPO: Sun, Lu et al., arXiv 2510.11967 (ICML 2026); code: FoldAgent.
- SUPO: Lu et al., "Scaling LLM Multi-turn RL with End-to-end Summarization-based Context
  Management", arXiv 2510.06727 (ACL 2026).
- ACM, Agentic Context Management for Long Horizon Tasks: arXiv 2607.23809 (Qwen3.5-9B student).
- BrowseComp-Plus: Chen et al., arXiv 2508.06600 (ACL 2026).
- The Complexity Trap (observation masking vs summarization): Lindenbauer et al., 2025.
- LoRA Without Regret: Thinking Machines, 2025 (thinkingmachines.ai/blog/lora).
- verl LoRA guide: verl.readthedocs.io/en/latest/advance/ppo_lora.html.
- TSRL, continual agent training: arXiv 2610.17726. Paying Less Generalization Tax: arXiv 2601.18217.
