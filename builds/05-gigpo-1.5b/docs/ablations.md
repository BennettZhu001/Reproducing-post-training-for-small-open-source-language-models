# Ablations: isolating each GiGPO component

Each experiment changes **one** knob relative to a reference run and is launched with the same
`scripts/run.sh` plus one or two overrides. A0 is the reproduction itself. A1 to A4 reproduce numbers or claims
from the paper. A5 to A8 are new questions that came out of reading the code (`docs/gigpo_math.md`). The knobs
marked *patch* come from `patches/0001-gigpo-ablation-knobs.patch`. With their defaults they are bitwise
identical to upstream, which `tests/` checks.

Cost: one ALFWorld run of 150 iterations takes about 1.6 days on the 5090 pair, and one WebShop run about 2.1 days on the 4090
(`docs/hardware_plan.md`). The full list is several GPU-weeks, so the protocol below cuts the cost.

## Protocol to keep it affordable

1. Run ablations for **75 iterations**, not 150, and compare **curves at matched iterations** against the reference run
   (validation every 5 iterations). In the paper's figures the GiGPO and GRPO curves have clearly separated by
   iteration 50 to 75.
2. One seed per ablation first. Only add seeds to the comparisons that come out within 2 SE
   (one eval round ≈ 3 pp; see `docs/targets.md`).
3. Prefer WebShop (on the 4090) for ω and γ sweeps: about half the cost of ALFWorld per iteration, and
   Table 5 gives exact targets.
4. Write each result into `results/README.md` with the run's `provenance.txt` commit and the full override list.

## Experiments

| ID | Question | Command (on top of `scripts/run.sh <env> <algo> <profile>`) | Reference / expectation |
|---|---|---|---|
| **A0** | Does the reproduction hold? | `alfworld gigpo 2x5090`, `alfworld grpo 2x5090`, `webshop gigpo 1x4090`, `webshop grpo 1x4090` | Table 1, criteria P0 to P6 in `docs/targets.md` |
| A1 | Is the gain from the step term (C2 to C4) or from the normalizer (C6)? | `webshop gigpo 1x4090 algorithm.gigpo.step_advantage_w=0` (that is GRPO without std) | Table 5 ω=0: 76.2 / 56.6, the same as GRPO with std (75.8 / 56.8), so the normalizer contributes about 0 |
| A2 | ω sensitivity | `webshop gigpo 1x4090 algorithm.gigpo.step_advantage_w={0.4,0.8,1.4}` | Table 5: 65.8 / 68.3 / 56.3 success |
| A3 | Is the episode term needed? ("w/o episode-level", Fig. 4) | `alfworld gigpo 2x5090 algorithm.gigpo.episode_advantage_w=0` *(patch)* | paper: clearly worse than full GiGPO (figure only, no number) |
| A4 | Similarity-based anchors on ALFWorld | `alfworld gigpo 2x5090 algorithm.gigpo.enable_similarity=True algorithm.gigpo.similarity_thresh=0.9` | not in the paper for ALFWorld. Expect larger step groups (fewer singletons) and possibly more aliasing |
| A5 | Does the float32 tie noise matter? | `alfworld gigpo 2x5090 algorithm.gigpo.fp64_group_stats=True` *(patch)* | new. If the curve differs beyond noise late in training (iterations 75 to 150), file an upstream issue/PR |
| A6 | Row-weighted vs per-trajectory episode baseline | `alfworld gigpo 2x5090 algorithm.gigpo.compute_mean_std_cross_steps=False` *(patch)* | new. Expect a net negative advantage per batch. Watch `actor/entropy_loss`, the mean token entropy (predicted to rise) and success |
| A7 | Discounting as a path-length preference | `alfworld gigpo 2x5090 algorithm.gamma={0.8,1.0}` | new. γ = 1 removes the shortest-path preference inside step groups, so expect a longer `episode/length/mean` at similar success |
| A8 | Context: history length | `alfworld gigpo 2x5090 env.history_length={0,4}` | new. This changes the policy's input, not GiGPO. It is the bridge to Thread 6 (context management) |

## What to log besides success rate

- `Avg size of step-level group` (printed every iteration by `build_step_group`): the share of singletons
  and of large aliased groups over time. Compare with the paper's Section 5.5 description.
- `episode/valid_action_ratio`: the invalid-action penalty and the std normalizer (C6) both act on it.
- `actor/entropy_loss` (mean token entropy of the rollouts), `actor/kl_loss`, `actor/pg_clipfrac`: drift diagnostics. A6 is predicted to move entropy.
- `episode/length/mean`: γ (A7) should change it.
