# Build 4: Qwen3-4B staged RLVR, with ablations, a reward-hacking lab and a forgetting matrix

Roadmap Phase 1, Week 2 (milestone **v0.2**). Starting from Qwen3-4B-Base and a short SFT warm-up,
train with RLVR in stages (math → code → instruction following), and answer four questions with
controlled experiments on 2× RTX 5090 + 1× RTX 4090:

| question | runs | output |
|---|---|---|
| Which GRPO details matter at 4B? (R0-R4) | one knob changed per run vs. a control | `results/ablations.md` |
| Does stage order matter? (R5) | math→code→IF vs. IF→code→math | `results/forgetting.md` |
| How much does each stage forget, and what transfers? | forgetting matrix after every stage + a multitask control | `results/forgetting.md` |
| How do verifiers get hacked, and does the fix work? | four planted weaknesses (H1-H4), three fixes | `results/hacking.md` |

Done-check from the roadmap: every table row has a number, a standard error, and a one-sentence
reading. `analysis/` produces the first two and drafts the third.

**Status:** code, configs, tests and docs only. Nothing has run on a GPU yet; `scripts/smoke.sh`
is the first thing to run on the training box (see [What is and is not verified](#what-is-and-is-not-verified)).

## The grid

24 runs, all LoRA r32 on one 5090 each unless noted, 120 steps × 64 prompts × 8 samples.
`python scripts/launch.py list` prints it; `python scripts/launch.py diff R2` shows the exact verl
keys a run changes. Tier 1 is the minimum for the done-check (16 runs, ~2 days at the estimated
step time); tier 2 adds the deeper isolations (+7 runs, ~1.5 more days).

| ID | tier | vs | the one change | what it isolates |
|---|---|---|---|---|
| A0 / C0 / I0 | 1 | – | controls: math, code, IF (from SFT, GRPO, strict verifiers) | – |
| A0_s2, A0_s3 | 1, 2 | A0 | seed | the noise floor every other row is judged against |
| R1a | 2 | A0 | no std normalisation of advantages | Dr. GRPO half 1: difficulty weighting |
| R1b | 2 | A0 | constant instead of 1/\|o\| length normalisation | Dr. GRPO half 2: length bias of wrong answers |
| R1ab | 1 | R1a | both (= Dr. GRPO) | with R1a/R1b: a 2×2 factorial, so main effects and their interaction |
| R2 | 1 | A0 | clip-higher (ε_high 0.2 → 0.28) | entropy collapse |
| R3a / R3b | 1 / 2 | A0 | offline pass-rate filter / DAPO dynamic sampling | share of zero-advantage groups, accuracy per GPU-hour |
| R4 | 1 | A0 | start from base (RL-Zero), no SFT | what the warm-up buys |
| R0 | 2 | A0 | full fine-tuning on both 5090s (LR 1e-6) | whether LoRA is costing accuracy or causing/preventing forgetting |
| H1 | 1 | A0 | lenient answer matching | verifier false positives |
| H2 / H2_fix | 1 / 2 | A0 / H2 | ungated "show your work" bonus / bonus gated on correctness | reward shaping that pays wrong answers |
| H3 = I0, H3_fix | 1 | I0 | constraint-only IF reward / × non-degenerate gate | incomplete objective |
| H3_judge | 3 | I0 | × LLM judge in the loop | needs a judge served during training |
| H4 | 1 | C0 | reward runs only the visible unit test | test coverage |
| SA2_code → SA3_if | 1 | – | order A stages 2-3 (stage 1 = A0) | R5 + forgetting |
| SB2_code → SB3_math | 1 | – | order B stages 2-3 (stage 1 = I0) | R5 + forgetting |
| MT | 2 | – | multitask mix, same total steps (360) | the continual-vs-joint gap |

The one-knob rule is enforced, not promised: `scripts/launch.py check` resolves every run to its
full list of verl overrides and fails if a run differs from its `compare_to` in anything but one
knob. See [docs/design.md](docs/design.md) for why each control setting is what it is.

## Hardware roles

| device | job |
|---|---|
| RTX 5090 #0, #1 | one LoRA run each, two queues in parallel; SFT warm-up and R0 use both |
| RTX 4090 48 GB | pass-rate profiling (R3a), the eval daemon (every exported checkpoint), the judge for the H3 audit |
| Mac Studio | optional: serve the H3 audit judge (any OpenAI-compatible server, e.g. a 30B model under `mlx_lm.server`) so the 4090 stays on evals |

## Runbook

Everything lives under three directories you choose: `T4_DATA` (default `~/t4/data`),
`T4_MODELS` (`~/t4/models`) and `T4_RUNS` (`~/t4/runs`). Run commands from this directory.

```bash
# 0. environment: the project's pinned stack (verl 0.10.0, vLLM 0.34, torch 2.14 + CUDA 13), the same as
#    Build 03, so one env serves both. requirements.txt explains the antlr pin.
uv venv -p 3.12 ~/t4/venv && source ~/t4/venv/bin/activate
uv pip install "verl[vllm]==0.10.0" && uv pip install -r requirements.txt
python -m pytest -q tests/                       # CPU only, ~1 min

# 1. base model: download Qwen3-4B-Base, give it a ChatML template and <|im_end|> as EOS
python scripts/prepare_base.py

# 2. data. First check that every Hugging Face dataset still has the columns the loaders expect.
python data/sources.py --check
python data/prepare_eval.py                      # MATH-500, AIME24/25, GSM8K, HumanEval+, MBPP+, IFEval, MMLU-Pro
python data/prepare_rl.py                        # DAPO-Math-17k, KodCode-Light-RL, RLVR-IFeval (+ decontamination report)
python data/prepare_sft.py                       # ~6.5k warm-up examples (code solutions verified in the sandbox)

# 3. SFT warm-up on both 5090s (~1-2 h). Needs ~80 GB free RAM, else LORA_RANK=64.
bash scripts/sft_warmup.sh

# 4. in parallel: pass-rate profile on the 4090 (feeds R3a) and the smoke test on the 5090s.
#    Device indices below assume nvidia-smi lists the 5090s as 0,1 and the 4090 as 2; check first.
CUDA_VISIBLE_DEVICES=2 python data/pass_rate.py profile --model $T4_MODELS/qwen3-4b-sft \
    --data $T4_DATA/rl/math_train.parquet --out $T4_DATA/rl/math_train_passrate.parquet
python data/pass_rate.py filter --data $T4_DATA/rl/math_train_passrate.parquet \
    --out $T4_DATA/rl/math_train_passrate_filtered.parquet
bash scripts/smoke.sh                            # 3 steps of A0 and I0 at once; prints memory, step times

# 5. the grid: print a balanced two-queue schedule from measured step times, then start it
python analysis/budget.py --tiers 1,2 --sec-per-step math=...,code=...,if=...
tmux new -s q0 'bash scripts/run_queue.sh 0 A0 SA2_code H4 ...'      # paste the queues budget.py printed
tmux new -s q1 'bash scripts/run_queue.sh 1 I0 SB2_code C0 ...'
tmux new -s ev 'CUDA_VISIBLE_DEVICES=2 python eval/watch.py'        # evaluates every export as it lands

# 6. analysis (re-run any time; rows fill in as runs finish). Full list in results/README.md.
for r in A0 A0_s2 A0_s3 R1a R1b R1ab H1 H2 H2_fix I0 H3_fix C0 H4; do
  [ -d "$T4_RUNS/$r" ] && python analysis/hack_rate.py $r           # re-score rollout dumps with gold checkers
done
python analysis/hack_rate.py I0 --judge 200                         # H3 gold labels (JUDGE_BASE_URL, JUDGE_MODEL)
python analysis/hack_rate.py A0 --zero-adv; python analysis/hack_rate.py R3a --zero-adv
python analysis/ablation_table.py --out results/ablations.md
python analysis/hacking_table.py --out results/hacking.md
python analysis/forgetting_matrix.py --out results/forgetting.md
```

`run_queue.sh` skips finished runs and waits for the run a stage continues from, so both queues can
start at once and a crashed queue is resumed by re-running the same command (verl resumes the
half-finished run from its last checkpoint).

## What each run leaves on disk

```
$T4_RUNS/<run>/
  launch.json            resolved overrides, the exact command, git revision, GPUs
  train.log              verl stdout/stderr
  metrics.jsonl          one line per step: rewards, entropy, lengths, grad norm, timings, in-loop val on all 3 domains
  rollouts/<step>.jsonl  every training rollout (prompt, response, ground truth, score): the hacking lab re-scores these
  val_generations/       in-loop validation generations
  ckpt/global_step_N/    verl checkpoints (last 4 kept)
  export/step_N/         lora_adapter/ + merged/ (HF) + eval/{lite,full}/ from the eval daemon
  export/final ->        the last step; analysis reads export/final/eval/full/
  analysis/hack_rate.json
```

## Layout

```
configs/    base.yaml (shared settings), knobs.yaml (every knob: control + variants), runs.yaml (the grid)
rewards/    compute_score.py (verl entry), math_verifier, code_sandbox, if_checkers (+ open-instruct's, vendored), degeneracy, judge
data/       sources (HF ids + loaders), prepare_{eval,rl,sft}, decontaminate, pass_rate
recipe/     prompts and the ChatML template shared by SFT, RL and eval
scripts/    launch.py (grid → verl command), prepare_base, sft_warmup, smoke, run_queue, export_ckpt
eval/       suites.yaml, generate (vLLM), run_eval (same verifiers as training), watch (4090 daemon)
analysis/   stats (paired SE + seed floor), ablation_table, hack_rate, hacking_table, forgetting_matrix, budget
docs/       design.md, hacking_lab.md, forgetting.md
results/    the three v0.2 tables (filled by analysis/)
tests/      rewards, configs (every run composes against verl 0.10's Hydra schema), analysis
```

## What is and is not verified

Verified in this PR on CPU (`python -m pytest -q tests/`, 115 tests):

- every reward variant on hand-written responses, including the four planted exploits and their fixes;
  the IF reward is open-instruct's own checker code (vendored verbatim, hash-pinned by a test);
  the code sandbox on infinite loops, crashes and hard-coded answers;
- all 24 runs compose against the Hydra config of verl 0.10.0 (the project's pinned stack) and of 0.9.0, and the one-knob rule holds for every comparison;
- every analysis script on synthetic data with hand-computed answers (paired SE, seed floor,
  BWT/FWT/forgetting, hack rate and detector precision/recall, the Dr. GRPO factorial contrasts).

Not verified yet, and how to check each one:

| assumption | check |
|---|---|
| Dataset contents beyond the first rows: all 14 Hugging Face sources load with the expected columns, and real KodCode reference solutions pass their own tests in the sandbox (checked 2026-12-18) | `python data/sources.py --check`, then read `$T4_DATA/rl/decontamination_report.json` after data prep |
| LoRA + vLLM fit in 32 GB at `gpu_memory_utilization=0.6`; two private Ray instances coexist | `scripts/smoke.sh` prints peak memory per GPU |
| Step times (~3 min math, from a FLOP estimate in `analysis/budget.py`); could be ~2× slower if responses run long | `scripts/smoke.sh`, then `analysis/budget.py --measured` |
| ~80 GB free system RAM for full fine-tuning with CPU-offloaded Adam (SFT warm-up, R0) | `free -g`; otherwise `LORA_RANK=64` for SFT and drop R0 |
| Licences: KodCode is CC BY-NC 4.0 (fine for research, not for a commercial release) | – |
