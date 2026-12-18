# Build 02: Reproduce OLMo-2-1B RLVR

A plain reproduction of the RL-with-verifiable-rewards (RLVR) stage of Ai2's
OLMo-2-0425-1B post-training pipeline, the Tulu 3 recipe applied to a fully open model
(weights, data, code and eval all public), on a home rig of 2 × RTX 5090 + 1 × RTX 4090 48 GB.

**Status:** configs, launcher, eval harness and tests are ready. Nothing has been run on
GPUs yet; the numbers to beat are below and the measured ones go in `results/`.

**The principle:** change one thing at a time and measure it against a named reference.
The eval harness is calibrated on Ai2's own checkpoints before it judges ours (E0). Our
training curve is compared with Ai2's at the same step, not just with their final model
(E1, E3). Stage 2 is reproduced from Ai2's stage-1 output, so its result does not inherit
our stage-1 errors (E4).

* `RECIPE.md`: the recipe card. Lineage, the objective term by term, every knob (official
  vs ours), what the 2025 trainer did differently, memory and time arithmetic, verifiers.
* This file: how to run it, the experiment plan, targets and milestones.

## What gets reproduced

| Model | GSM8K | MATH | IFEval | Role here |
|---|---|---|---|---|
| OLMo-2-0425-1B-SFT | 52.1 | 13.2 | 50.5 | calibration; init of ablation e6 |
| OLMo-2-0425-1B-DPO | 59.0 | 14.1 | 67.1 | calibration; **init of RL stage 1** |
| OLMo-2-0425-1B-RLVR1 | not published | not published | not published | stage-1 output; E1 measures it; init of stage 2 |
| OLMo-2-0425-1B-Instruct | **68.3** | **20.7** | **70.1** | final model after both RL stages |

Published numbers from the model card (OLMES, Tulu-3 eval configs: GSM8K 8-shot CoT, MATH
4-shot Minerva flex, IFEval prompt-level loose). The full card row, including the
benchmarks RL is not trained on, is in `results/targets.csv`.

Ai2 trained each RL stage for 2,604 steps on 16 H100s (~43 h per stage). We run the same
per-step recipe for 400 steps per stage first. The constant learning rate makes our step N
the same process as Ai2's step N, and Ai2 released checkpoints every 200 steps, so we compare
at steps 200 and 400. The full budget is an option once we know how far the curve still
climbs after step 400 (E1 shows this before we spend any training time).

## Quickstart

```bash
cd builds/02-olmo2-1b-rlvr
bash setup/install.sh                    # pinned open-instruct (train) + OLMES (eval), ~20 min
nvidia-smi -L                            # then set CUDA_VISIBLE_DEVICES in configs/hardware/*.yaml
(cd third_party/open-instruct && uv run python ../../setup/env_check.py --tokenizer)
(cd third_party/open-instruct && uv run python ../../setup/env_check.py --vllm --gpu 2)

# E0 + E1: evaluate Ai2's checkpoints, one job per GPU (~3 h in parallel)
EVAL_GPU=2 scripts/eval_official.sh calib  &
EVAL_GPU=0 scripts/eval_official.sh curve1 &
EVAL_GPU=1 scripts/eval_official.sh curve2 &
wait
python scripts/collect_results.py check eval_out/official/DPO/main/full --target "OLMo 2 1B DPO"

# E2: smoke, then throughput
python scripts/launch.py configs/runs/e2a_smoke.yaml
python scripts/launch.py configs/runs/e2b_throughput.yaml

# E3: stage 1, with evals sharing the 4090
python scripts/launch.py configs/runs/e3_stage1.yaml --set vllm_gpu_memory_utilization=0.6
GPU_UTIL=0.3 python scripts/eval_watch.py runs/e3_stage1 --gpu 2       # second terminal
python scripts/collect_results.py compare eval_out/e3_stage1/step_400/full eval_out/official/RLVR1/step_400/full
python scripts/collect_results.py plot --labels official-RLVR1 e3_stage1 --out reports/stage1_curve.png
```

`--dry-run` prints the exact `grpo_fast.py` command without running it. Every launch writes
`runs/<name>/resolved_config.*.yaml` and `command.*.sh`, so any run can be replayed.
Re-running the same launch command resumes from `runs/<name>/state` (check that the first
logged step continues from the last save); `--steps 800` extends. grpo_fast adds a
per-launch suffix to the output path, so checkpoints land in
`runs/<name>/output/<name>__1__<time>_checkpoints/step_N`; after a successful run the
launcher points `runs/<name>/final` at the final model, which is what e5 starts from.
In `eval_official.sh`, `EVAL_GPU` takes the physical index of the card, so check `nvidia-smi -L`.

## Experiment plan

| ID | What | Isolates | GPUs | Est. time | Pass criterion |
|---|---|---|---|---|---|
| **E0** | eval Ai2's SFT, DPO, RLVR1, Instruct (full suite) | the eval harness (template, BOS, metric choice) | any 1 | ~2 h | within `tolerance` of the model card; also tells us whether MATH is flex or strict EM |
| **E1** | eval Ai2's RLVR1 and Instruct at step 0, 200, …, 2600 (quick suite), plus the full suite at 200 and 400 | Ai2's learning curve per stage | any 1–3 | ~3 h on 3 GPUs | n/a: this is the reference |
| **E2a** | 20-step smoke run, tiny batch | plumbing: Ray, vLLM, weight sync, checkpoint → OLMES | all 3 | ~30 min | reward > 0, checkpoint evaluates |
| **E2b** | 8 steps at the official batch | throughput per profile | all 3 | ~30 min | fills `RECIPE.md` section 6 |
| **E3** | stage 1 from DPO, official recipe, 400 steps | our stage-1 run vs Ai2's | all 3 | 5–10 h (est.) | full suite at steps 200 and 400: \|gap\| ≤ max(2 paired SE, 2 pts) on GSM8K and IFEval, max(2 paired SE, 1 pt) on MATH |
| **E4** | stage 2 from **Ai2's** RLVR1, 400 steps | stage 2 alone | all 3 | 8–15 h (est.) | same rule vs Instruct step_200 and step_400 |
| E5 | stage 2 from **our** e3 output | how stage-1 differences carry over | all 3 | 8–15 h | report the gap vs E4 |
| E6 | e3 but init from SFT | what DPO contributes to RLVR | all 3 | 5–10 h | report the gap vs E3 |
| E7 | e3 with `filter_zero_std_samples: false` (legacy behaviour) | one of the four trainer differences in `RECIPE.md` section 4 | all 3 | 5–10 h | report the gap vs E3 |

E0 to E4 are the reproduction. E5 to E7 are optional and each changes exactly one thing
relative to a run above. Run E7 first if E3 misses its target. The paired SE comes from
`collect_results.py compare`: both models answer the same questions, so the standard error
of their difference is much smaller than each score's own error. It covers evaluation
noise only, which is why the rule also allows a fixed margin for seed-to-seed RL variance.
The quick suite's MATH-500 has a ±1.7-point standard error at 20%, too coarse to judge a
1-point gap, so the pass decisions use the full 5,000-problem MATH (±0.6).

## Milestones

| By | Milestone | Evidence |
|---|---|---|
| Sat Dec 19 | install, `env_check`, E0 calibration, E2a smoke, E2b throughput | calibration table; measured s/step in `RECIPE.md` section 6 |
| Mon Dec 21 | E1 curves done; E3 (stage 1, 400 steps) done | `reports/stage1_curve.png`, `compare` at step 200 and 400 |
| Wed Dec 23 | E4 (stage 2, 400 steps) done; write-up v1 | `reports/olmo2-1b-rlvr-v1.md` from `reports/TEMPLATE.md`, `results/results.csv` |
| Dec 24–31 (optional) | E5, E6 or E7; or extend E3/E4 if E1 shows gains continuing past 400 steps | one paragraph per ablation in the write-up |

## Hardware

| Profile | Learners | vLLM | When |
|---|---|---|---|
| `configs/hardware/3gpu_2x5090_4090.yaml` (default) | 2 × 5090, ZeRO-2 | 4090 48 GB | all three cards in one machine |
| `configs/hardware/2x5090_offload.yaml` | 1 × 5090, Adam state on CPU | 5090 | the 4090 is elsewhere (it can serve evals). Needs `install.sh --allow-offload` |

Why a single 5090 cannot hold a full learner, and the KV-cache arithmetic behind the vLLM
placement, are in `RECIPE.md` section 5.

## Pitfalls this build already handles (and a few it cannot)

1. **Pinned code.** open-instruct@65fc1b99 is the commit Ai2 names for this recipe. It sits
   on a PR branch, so `install.sh` fetches it by full SHA. At HEAD, `async_steps`,
   advantage normalisation, `clip_higher` and `inflight_updates` have different defaults,
   so the recipe pins all of them explicitly.
2. **Same prompt bytes for every model at eval.** Checkpoints saved by open-instruct put
   `{{ bos_token }}` in their chat template; Ai2's 1B releases do not. `eval_ckpt.sh`
   evaluates every model with the official tokenizer, so only the weights differ.
   `env_check.py --tokenizer` shows the difference; `ADD_BOS=1` measures its effect.
3. **OLMES grabs every visible GPU** for tensor parallelism. `eval_ckpt.sh` exposes exactly one.
4. **Packing correctness.** grpo_fast packs several rollouts per row and relies on
   flash-attn varlen kernels. `env_check.py` check 3 verifies them on each card's
   architecture (sm_120 / sm_89). If the prebuilt wheel lacks sm_120, build it:
   `MAX_JOBS=8 TORCH_CUDA_ARCH_LIST="8.9;12.0" uv pip install flash-attn --no-build-isolation`.
5. **GPU roles.** Ray places the learners first, on the lowest visible indices. List the
   5090s first in `CUDA_VISIBLE_DEVICES` (with `CUDA_DEVICE_ORDER=PCI_BUS_ID`) and confirm
   with `nvidia-smi` that the two ~20 GB processes are on the 5090s.
6. **Ray CPU requests.** Each learner asks Ray for 10 CPUs. If a run hangs at "waiting for
   placement group", the machine reports fewer than 20 logical CPUs.
7. **Disk.** E1 downloads 26 checkpoint revisions (~3 GB each) into the HF cache, so point
   `HF_HOME` at a large disk and prune with `huggingface-cli delete-cache` afterwards.
   Resumable state is ~27 GB per save (the last 2 are kept).
8. **No accounts needed.** All models and datasets are public. W&B runs offline unless
   `WANDB_API_KEY` is set (`wandb sync` later).
9. **Prefix caching is off**, as in Ai2's command. The 8-shot GSM8K prompts share a long
   prefix, so turning it on (`--set vllm_enable_prefix_caching=true`) is the biggest free
   speed-up, but check first that vLLM invalidates the cache after each weight sync.

## Files

```
RECIPE.md                       recipe card (read first)
setup/install.sh                pinned toolchains (+ optional offload patch)
setup/env_check.py              7 pre-flight checks: kernels, packing, bandwidth, memory, template, vLLM
configs/recipe.yaml             Ai2's hyperparameters, shared by both stages
configs/stages/*.yaml           init model + data per RL stage
configs/hardware/*.yaml         GPU role assignment
configs/runs/e*.yaml            one file per experiment (E2a ... E7)
scripts/launch.py               YAML layers -> exact grpo_fast.py command; validates; records
scripts/eval_ckpt.sh            OLMES on one checkpoint (full | quick | regression suite)
scripts/eval_official.sh        E0 calibration and E1 reference curves on Ai2's checkpoints
scripts/eval_watch.py           evaluate checkpoints as training writes them
scripts/collect_results.py      table, check vs model card, paired comparison, curve plot
results/targets.csv             published numbers + calibration tolerances
reports/TEMPLATE.md             write-up skeleton
tests/                          CPU tests: config fidelity vs Ai2's command, stats, discovery
```

`pytest tests -q` runs on a laptop. `tests/test_launch.py::test_matches_official_command`
parses Ai2's published commands and fails if any flag that affects learning drifts.

## What this build teaches (for the slow infra track)

| Where you see it | Systems idea |
|---|---|
| `RECIPE.md` §5, `env_check.py` check 5 | bytes per parameter for mixed-precision Adam; why ZeRO-2 sharding or offload is needed |
| `env_check.py` checks 2 and 4 | achieved vs peak FLOPs; PCIe bandwidth and what weight sync costs |
| `RECIPE.md` §5 KV-cache maths, `env_check.py --vllm` | why rollouts are memory-bandwidth bound, and how batch size sets throughput |
| `async_steps: 1`, the two-mini-batch ratio | one-step off-policy RL and what the importance ratio corrects |
| E2b timing table | the learner vs generator balance in a disaggregated RL system |

## Sources

* Ai2 RLVR commands for OLMo 2 1B: [open-instruct docs/olmo2.md](https://github.com/allenai/open-instruct/blob/main/docs/olmo2.md); pinned [65fc1b99](https://github.com/allenai/open-instruct/tree/65fc1b9998337bd158c88d75ab3354885f0d78c4); legacy trainer [745bf58d](https://github.com/allenai/open-instruct/blob/745bf58d321c/open_instruct/grpo_vllm_thread_ray_gtrl.py)
* Models: [1B-SFT](https://huggingface.co/allenai/OLMo-2-0425-1B-SFT), [1B-DPO](https://huggingface.co/allenai/OLMo-2-0425-1B-DPO), [1B-RLVR1](https://huggingface.co/allenai/OLMo-2-0425-1B-RLVR1), [1B-Instruct](https://huggingface.co/allenai/OLMo-2-0425-1B-Instruct) (model card holds the eval table)
* Data: [RLVR-GSM-MATH-IF-Mixed-Constraints](https://huggingface.co/datasets/allenai/RLVR-GSM-MATH-IF-Mixed-Constraints), [RLVR-MATH](https://huggingface.co/datasets/allenai/RLVR-MATH)
* Eval: [OLMES](https://github.com/allenai/olmes) (`tulu_3_dev` task configs)
* Method: [Tulu 3 (arXiv 2411.15124)](https://arxiv.org/abs/2411.15124)
