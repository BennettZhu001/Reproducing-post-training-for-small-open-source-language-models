# Target numbers and pass criteria

All numbers are from Feng et al., *Group-in-Group Policy Optimization for LLM Agent Training*
([arXiv:2505.10978v3](https://arxiv.org/abs/2505.10978)). They are percentages, mean ± std over 3 seeds.
The same numbers are in machine-readable form in `eval/paper_targets.json`, which `eval/parse_metrics.py --compare` uses.

## Table 1, Qwen2.5-1.5B-Instruct (the rows this build reproduces)

ALFWorld success by task type, and WebShop score and success rate:

| Method | Pick | Look | Clean | Heat | Cool | Pick2 | **ALFWorld All** | **WebShop Score** | **WebShop Succ** |
|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5 prompting | 5.9 | 5.5 | 3.3 | 9.7 | 4.2 | 0.0 | 4.1 | 23.1 | 5.2 |
| ReAct | 17.4 | 20.5 | 15.7 | 6.2 | 7.7 | 2.0 | 12.8 | 40.1 | 11.3 |
| Reflexion | 35.3 | 22.2 | 21.7 | 13.6 | 19.4 | 3.7 | 21.8 | 55.8 | 21.9 |
| PPO (with critic) | 64.8±3.5 | 40.5±6.9 | 57.1±4.9 | 60.6±6.6 | 46.4±4.0 | 47.4±1.9 | 54.4±3.1 | 73.8±3.0 | 51.5±2.9 |
| RLOO | 88.3±3.0 | 52.8±8.6 | 71.0±5.9 | 62.8±8.7 | 66.4±5.5 | 56.9±4.7 | 69.7±2.5 | 73.9±5.6 | 52.1±6.7 |
| **GRPO** | 85.3±1.5 | 53.7±8.0 | 84.5±6.8 | 78.2±7.9 | 59.7±5.0 | 53.5±5.6 | **72.8±3.6** | **75.8±3.5** | **56.8±3.8** |
| **GiGPO w/ std** | 94.4±5.9 | 67.5±4.6 | 94.8±3.8 | 94.4±7.8 | 79.8±4.7 | 76.4±5.4 | **86.7±1.7** | 83.1±1.6 | 65.0±3.2 |
| **GiGPO w/o std** | 96.0±1.4 | 76.5±3.9 | 91.8±5.5 | 91.3±6.3 | 71.7±8.4 | 79.5±7.7 | 86.1±4.7 | **83.5±1.8** | **67.4±4.5** |

For scale, GPT-4o prompting gets 48.0 on ALFWorld and 23.7 WebShop success, and Gemini-2.5-Pro gets 60.3 and 35.9.

The bold cells are the headline targets. verl-agent's README quotes **86.7%** for ALFWorld (the `mean_std_norm`
config) and **67.4%** for WebShop (the `mean_norm` config), and those are the configs in `scripts/algos/gigpo.sh`.

Qwen2.5-7B-Instruct, overall only, for scale (ALFWorld All / WebShop Score / Succ): GRPO 77.6 / 79.3 / 66.1,
GiGPO w/ std 90.8 / 84.4 / 72.8, GiGPO w/o std 90.2 / 86.2 / 75.2.

## Table 5: ω sweep (WebShop, 1.5B, GiGPO w/o std)

| ω | 0.0 | 0.2 | 0.4 | 0.6 | 0.8 | 1.0 | 1.2 | 1.4 |
|---|---|---|---|---|---|---|---|---|
| Score | 76.2 | 79.6 | 82.4 | 83.5 | **84.9** | 83.5 | 82.6 | 77.0 |
| Succ | 56.6 | 63.1 | 65.8 | 67.2 | **68.3** | 67.4 | 66.5 | 56.3 |

ω = 0 here is "GRPO without std" (an identity checked in `tests/`). At 56.6 it matches GRPO with std (56.8), so on
WebShop the normalizer contributes nothing at the episode level. The step term accounts for the whole gain.

## Table 2: search-augmented QA (exact match)

**There is no 1.5B row.** The paper trains 3B on 4×H100 and 7B on 8×H100, 200 iterations each. A 1.5B run here is an
extension, and the 3B row is an upper reference for it. NQ and HotpotQA are in-domain (training data); the rest are out-of-domain.

| Model | Method | NQ | TriviaQA | PopQA | HotpotQA | 2Wiki | MuSiQue | Bamboogle | Avg |
|---|---|---|---|---|---|---|---|---|---|
| 3B | R1-Instruct | 27.0 | 53.7 | 19.9 | 23.7 | 29.2 | 7.2 | 29.3 | 27.1 |
| 3B | Search-R1 | 34.1 | 54.5 | 37.8 | 32.4 | 31.9 | 10.3 | 26.4 | 32.5 |
| 3B | **GiGPO** | 42.0 | 59.5 | 42.4 | 36.9 | 37.0 | 12.6 | 64.1 | **42.1** |
| 7B | Search-R1 | 39.3 | 61.0 | 39.7 | 37.0 | 40.1 | 14.6 | 36.8 | 38.5 |
| 7B | **GiGPO** | 46.4 | 64.7 | 46.1 | 41.6 | 43.6 | 18.9 | 68.9 | **47.2** |

"Avg" is the unweighted mean over the 7 sources. `parse_metrics.py` computes it the same way, so it is not the
pooled `val/success_rate`, which weights sources by size.

## Other facts worth checking against

- **Compute**: 1.5B on 2×H100 and 7B on 4×H100, 150 iterations each. Section 5.6 reports 362.8 s per iteration
  (rollout, old/ref log-probs and update), with 0.01 s for anchor grouping and 0.53 s for step advantages.
- **Step-group dynamics** (ALFWorld 1.5B, Section 5.5): singleton groups stay below 35% throughout. Groups of
  10 or more exceed 20% at iteration 10, then shrink. By iteration 140, sizes concentrate at 6 to 8. verl-agent
  prints `Avg size of step-level group` every iteration, so this can be tracked.
- **Public training curves** (W&B reports linked from the verl-agent README): ALFWorld
  [78zz4sc9](https://api.wandb.ai/links/langfeng-cs-nanyang-technological-university-singapore/78zz4sc9),
  WebShop [zfnvpvxe](https://api.wandb.ai/links/langfeng-cs-nanyang-technological-university-singapore/zfnvpvxe),
  search [1dd48ymw](https://api.wandb.ai/links/langfeng-cs-nanyang-technological-university-singapore/1dd48ymw).
  Compare our `val/success_rate` against them at iterations 25, 50, 100 and 150, not only at the end.

## How much noise to expect, and the pass criteria

One ALFWorld validation round is 128 episodes sampled from `valid_seen`, so its binomial standard error at
86% success is $\sqrt{0.86\cdot0.14/128}=3.1$ pp. One WebShop round is 256 goals, so 2.9 pp at 67%. Per-task
ALFWorld rates rest on about 20 episodes each, so ±8 to 10 pp. A single per-task number means almost nothing.
`scripts/eval.sh` repeats the final eval 4 times (512 / 1,024 episodes) to halve this.

Each criterion uses a 2-sigma band that combines the paper's seed std with our eval SE, $2\sqrt{\sigma_{seed}^2+SE^2}$.

| # | Check | Pass if | With 4 eval repeats, one seed |
|---|---|---|---|
| P0 | Step-0 validation (base model, before any update) matches the prompting row | ALFWorld 4.1 ± 3.5, WebShop Succ 5.2 ± 2.8 | catches prompt, env or data mismatches on day 1 |
| P1 | ALFWorld GiGPO w/ std, overall, final checkpoint | within 86.7 ± 2√(1.7² + SE²) | 82.2 to 91.2 |
| P2 | WebShop GiGPO w/o std, success and score | Succ within 67.4 ± 2√(4.5² + SE²); Score within 83.5 ± 4 | Succ 57.9 to 76.9 |
| P3 | ALFWorld GRPO, overall | within 72.8 ± 2√(3.6² + SE²) | 64.6 to 81.0 |
| P4 | **The main claim**: GiGPO − GRPO on ALFWorld | gap more than 2 SE above zero | expected +13.9 with SE ≈ 4.7 pp (both seed stds plus both eval SEs), so one seed each clears 2 SE about 80% of the time |
| P5 | Same gap on WebShop success | as P4 | expected +10.6 with SE ≈ 6.3 pp, so one seed each clears 2 SE only about 40% of the time. **Plan 3 seeds each** (SE 3.6 pp, about 80%) before claiming it |
| P6 | Curve shape | our curve within the band of the public W&B curve at iterations 50 / 100 / 150 | catches "right end point, wrong dynamics" |

If P0 fails, stop and debug the environment before spending GPU-days. The usual causes are a different
ALFWorld data version, the wrong eval split, a template change or a tokenizer mismatch.
