# Paper 1 pilot: continual vs multitask agent RL at 1.5B

## What the pilot has to show

The Week 4 done-check: a measurable continual-vs-multitask gap (or its absence) on
ALFWorld, WebShop and search QA, and a one-sentence Paper 1 hypothesis. Paper 1's draft
hypotheses (roadmap): H1, agents forget more than single-turn RLVR because tool schemas and
action formats conflict; H2, on-policy replay recovers at least 95% of multitask performance;
H3, forgetting shrinks from 1.7B to 32B. The pilot tests H1's premise (is there forgetting at
all?) and gives a first reading of H2.

Closest prior work to position against: Zhihan Liu's "Paying Less Generalization Tax"
(ICLR 2026; transfer from training on one environment) and TSRL (arXiv 2610.17726; ALFWorld and
WebShop in sequence at 7B, with SFT on hard states). Neither reports a multitask control with
matched compute or tests on-policy replay for multi-turn agents.

## Setup

- **Model:** Qwen2.5-1.5B-Instruct, the GiGPO paper's model, so the GiGPO thread's single-task
  runs double as the single-task experts.
- **Trainer:** the GiGPO thread's verl-agent (pinned at 20bd331) through its
  `builds/05-gigpo-1.5b/scripts/run.sh <env> gigpo 1x4090`, on the 4090 48GB.
- **Tasks, in order:** ALFWorld (A) -> WebShop (W) -> search QA (S); 60 iterations each
  (GiGPO trains 150; the pilot is shorter to fit the week, see "Budget").
- **Evaluation:** after the base model and after each phase, every task is evaluated
  (val-only run through the same `run.sh`). ALFWorld uses 128 episodes and WebShop 256, about
  3 to 4 points of standard error per number at mid-range success. Every evaluation uses the
  same env seed (`eval_seed: 1000`), so all rows of the matrix are measured on the same episodes
  and the differences between phases and conditions are paired.
- **Python envs:** ALFWorld and search run in the `verl-agent` conda env, WebShop in
  `verl-agent-webshop` (Python 3.10). The config prefixes each task's commands with
  `conda run -n <env>`, because `run.sh` checks the env but does not switch it.

## Why every condition is a chain of 10-iteration chunks

verl-agent builds one environment manager per run, and WebShop needs Python 3.10 while ALFWorld
and search use 3.12, so one batch cannot mix environments (confirmed by the GiGPO thread). The
multitask and replay conditions therefore alternate environments between runs, and each switch
restarts from the merged weights, which resets Adam's moments.

If only those conditions paid that reset, "multitask beats sequential" could just mean "frequent
Adam resets help" (or hurt). So every condition, sequential included, restarts every 10
iterations: the number of resets is the same everywhere, and the conditions differ only in which
environment each chunk trains on. `seq_long` (one chunk per task) is the optional control that
measures the effect of the resets themselves. The train command pins the learning-rate warmup
to 0 so a restart does not also re-warm the schedule.

| condition | schedule (one letter = 10 iterations, `r:` = replay) | what it is |
|---|---|---|
| seq | `A A A A A A \| W W W W W W \| S S S S S S` | sequential training |
| joint | `A W S A W S A W S A W S A W S A W S` | the multitask control, same compute |
| replay | `A A A A A A \| W r:A W r:A W W \| S r:A S r:W S S` | sequential + on-policy prompt replay, 25% of chunks in phases 2 and 3 |
| seq_long (optional) | `A60 \| W60 \| S60` | measures the cost of the Adam resets |

Replay here is on-policy, as in Beyond Forgetting: a replay chunk re-generates responses for an
earlier task's prompts with the current policy and trains on them. With `replay_budget: matched`
the total number of iterations stays 180, so WebShop and search get 40 new-task iterations
instead of 60; `replay_budget: extra` adds the replay on top instead.

## Metrics (`continual/metrics.py`)

R[i][j] is the success rate on task j after phase i; phase 0 is the base model.

| metric | definition | reading |
|---|---|---|
| ACC | mean over tasks of R[T][j] | final average |
| BWT | mean over j < T of R[T][j] - R[j][j] | negative = forgetting |
| FWT | mean over j >= 2 of R[j-1][j] - R[0][j] | zero-shot gain from earlier tasks |
| F | mean over j < T of max over l < T of R[l][j], minus R[T][j] | drop from each task's best point |
| PLAS (if experts given) | mean over j of R*[j] - R[j][j] | how much the earlier tasks block learning the new one |
| ratio | ACC(seq or replay) / ACC(joint) | the Paper 1 headline |

Each metric is computed per seed and reported as mean and standard error over seeds.

## Reading the result

- **BWT near 0 and ratio near 1:** no forgetting at this scale and budget. Before concluding
  that, check that each phase actually learned (R[j][j] well above R[0][j]); a pilot that
  trains too little cannot forget.
- **BWT clearly negative, ratio below about 0.9:** H1's premise holds. Then look at which task
  drops (ALFWorld's text actions vs WebShop's click/search actions is the format-conflict story).
- **Replay closes most of the gap (ratio of replay near 1):** first evidence for H2.

## Budget and run order

The time per iteration on the 4090 is the GiGPO thread's measurement. Each run is 180
iterations plus 18 restarts (a few minutes each) plus 4 evaluation rounds of 3 tasks. If an
iteration takes 6 minutes, one run is about a day, so the week fits one seed of each condition,
and seeds 1 and 2 spill into the first week of January. `scripts/50_continual_pilot.sh` runs
seed 0 of seq, joint and replay first so the first comparison exists as early as possible.

If time is shorter than that, cut `iters` to 40 per task rather than dropping the joint control:
without it there is no ratio.

## How to run

```bash
export VERL_AGENT_DIR=/path/to/verl-agent          # the GiGPO thread's pinned checkout
python -m continual.run_pilot plan --config configs/continual/pilot_1p5b.yaml
scripts/50_continual_pilot.sh dry                   # prints every command, runs nothing
scripts/50_continual_pilot.sh                       # resumable: rerun after a crash
python -m continual.run_pilot report --config configs/continual/pilot_1p5b.yaml
```

Disk: FSDP shards of each chunk are deleted once merged, and merged weights are kept only at
phase ends (about 3 GB each, 3 per run).
