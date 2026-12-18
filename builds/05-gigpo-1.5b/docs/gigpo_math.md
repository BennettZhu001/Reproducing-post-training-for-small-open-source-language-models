# GiGPO, one component at a time

This note takes GiGPO apart into its components. For each one it gives the paper equation, the exact line of
verl-agent that implements it (pinned commit `20bd331`), what it does to the gradient, and how to switch it
off. Every number below comes from `gigpo_ref/`, a small NumPy re-implementation. `tests/test_gigpo_reference.py`
checks it against verl-agent's own functions (74 cases, all passing).

Paper: Feng, Xue, Liu, An, *Group-in-Group Policy Optimization for LLM Agent Training*, NeurIPS 2025,
[arXiv:2505.10978](https://arxiv.org/abs/2505.10978). Code: [langfengQ/verl-agent](https://github.com/langfengQ/verl-agent).

## 0. What a training sample is

The usual picture of GRPO is one prompt, one long response, and one advantage for all of it. Multi-turn agent RL
in verl-agent does not work that way. An episode with $T$ steps becomes **$T$ separate training rows**. Row $t$ has

- prompt = task + the last `history_length` (= 2) observation/action pairs + current observation + admissible actions
  (see `agent_system/environments/prompts/alfworld.py`). The prompt length stays roughly constant over 50 steps.
  Concatenating the full history would instead grow it linearly;
- response = the model's `<think>...</think><action>...</action>` text for that step;
- one scalar advantage, broadcast to every response token of the row.

So a GiGPO iteration on ALFWorld (16 groups × 8 rollouts, up to 50 steps) trains on **between 128 and 6,400 rows**,
depending on how long the episodes run. `ppo_mini_batch_size=256` counts rows, so one iteration makes between
1 and 25 optimizer steps. Early in training, failures run to 50 steps, so iterations are long and have many
optimizer steps. Late in training, episodes take about 10 to 20 steps.

Notation: an *episode group* is the $N=8$ trajectories that start from the same initial state (same game,
`uid` in the code). $r_t^{(i)}$ is the env reward after step $t$ of trajectory $i$. ALFWorld and WebShop give 10
on success and 0 otherwise. $R(\tau_i)=\sum_t r_t^{(i)}$.

## 1. The components

| # | Component | Paper | Code (verl-agent @ 20bd331) | Switch it off / isolate it |
|---|---|---|---|---|
| C1 | Episode relative advantage $A^E$ | Eq. 3 | `gigpo/core_gigpo.py::episode_norm_reward` | `episode_advantage_w=0` (patch) |
| C2 | Anchor-state grouping | Eq. 4/6 | `build_step_group` (exact match on raw observation, within an episode group) | `step_advantage_w=0` (that is GRPO) |
| C3 | Discounted step return $R_t$ | Eq. 5 | `compute_step_discounted_returns` | `algorithm.gamma=1.0` |
| C4 | Step relative advantage $A^S$ | Eq. 7 | `step_norm_reward` | `step_advantage_w=0` |
| C5 | Combination $A=A^E+\omega A^S$ | Eq. 8 | `compute_gigpo_outcome_advantage` | `algorithm.gigpo.step_advantage_w` |
| C6 | Normalizer $F_{norm}$ = std or 1 | below Eq. 3 | `mode=mean_std_norm` / `mean_norm` | `algorithm.gigpo.mode` |
| S1 | Invalid-action penalty (−0.1) | App. E.1 | `ray_trainer.py::apply_invalid_action_penalty` | `invalid_action_penalty_coef=0` |
| S2 | PPO-clip, token-mean, KL loss | Eq. 9 | `verl/trainer/ppo/core_algos.py`, `dp_actor.py` | (shared with GRPO) |

S1 and S2 are shared with the GRPO baseline. Only C1 to C6 distinguish GiGPO.

### C1. Episode relative advantage
$$A^E(\tau_i)=\frac{R(\tau_i)-\operatorname{mean}\{R(\tau_j)\}_{j=1}^N}{F_{norm}(\{R(\tau_j)\})}$$
This is GRPO's advantage. Every step of trajectory $i$ receives the same value, so it says *"this episode was
better than its siblings"* and nothing about which step made the difference.

**Implementation detail that differs from the equation:** the mean and std are computed over **rows**, not
trajectories (`compute_mean_std_cross_steps=True`, the default for both GiGPO and verl-agent's GRPO). A 50-step
failure therefore counts 50 times in the baseline and a 5-step success counts 5 times. The worked example
below shows why upstream does this: the row-weighted version makes the advantages of a group **sum to zero over
rows**, so the batch has no net push. The per-trajectory version gives a net negative sum whenever failures are
longer than successes, which in ALFWorld is always. Every sampled token then gets pushed down a little, and that
tends to raise entropy. The patch exposes `algorithm.gigpo.compute_mean_std_cross_steps=False` as an ablation.

### C2. Anchor-state grouping
All rows of one episode group whose **raw** observation text is identical form a step group, regardless of
trajectory or time step. The raw text is `anchor_obs` and excludes the history in the prompt. Two consequences
follow:
- **Aliasing.** ALFWorld returns `Nothing happens.` for any action with no effect, in any location. Within one
  game, all those rows share a group even though the underlying states differ. The paper sees this in its group
  size histogram: groups of 10 or more are over 20% of groups at iteration 10 and shrink as invalid behaviour
  disappears (Section 5.5).
- **Cost.** Grouping is a hash-map pass, measured at 0.01 s per iteration against 363 s for the whole iteration
  (paper Section 5.6).
- `enable_similarity=True` merges observations whose `difflib` ratio is at least the threshold. It is used for
  search QA, where retrieved passages rarely match exactly.

### C3. Discounted step return
$$R_t^{(i)}=\sum_{k\ge t}\gamma^{k-t}r_k^{(i)},\qquad \gamma=0.95$$
With a single terminal reward of 10, $R_t = 10\cdot0.95^{T-1-t}$ for a success and 0 for a failure. Discounting
is what makes a *shorter* successful continuation from the same state look better than a longer one. With
$\gamma=1$ every step of a successful trajectory has $R_t=10$, so step groups only compare outcomes, not path length.

### C4. Step relative advantage
$$A^S(a_t^{(i)})=\frac{R_t^{(i)}-\operatorname{mean}\{R\}_{G^S(s_t)}}{F_{norm}(\{R\}_{G^S(s_t)})}$$
This compares *actions taken from the same state*, which is a Monte-Carlo estimate of $Q(s,a)-V(s)$ with no critic.
Singleton groups (a state visited once) get $A^S=0$ because the group mean is the sample itself. A state that
always leads to failure also gets $A^S=0$, since there is nothing to contrast. Step-level signal only exists where
trajectories **meet and then diverge**.

### C5 + C6. Combination and normalization
$A=A^E+\omega A^S$ with $\omega=1$. Table 5 of the paper shows WebShop success rate is flat for $\omega\in[0.4,1.2]$
(65.8–68.3%) and drops at both ends (56.6% at 0, 56.3% at 1.4).

The normalizer matters more than it looks, because **with std normalization every step group is rescaled to
unit variance, however small its raw spread.** In the example below, trajectory C wastes one step on an invalid
action inside a group whose returns differ by only 0.6. With std, that becomes $A^S=-1.155$. It fully cancels
C's positive episode advantage, so the wasted step is not reinforced. Without std, it is $-0.4$ on a ±5 scale, so
the wasted step is still reinforced, only less. The ALFWorld headline uses std (86.7%) and WebShop uses no std
(67.4%). The paper calls the difference minor at the episode level, and its own numbers agree: Table 5 at
$\omega=0$ (no std) gives 56.6% WebShop success, against 56.8% for GRPO with std. Nearly all of GiGPO's +10.6 pp
on WebShop therefore comes from the step term, not from the normalizer.

### S1. Invalid-action penalty
The penalty is applied before advantages are computed but after discounting. The −0.1 is subtracted from the offending
row's episode score and from that row's step return only. It is **not** propagated back to earlier steps by
$\gamma$. Earlier steps are still penalized indirectly, because the wasted step delays the success reward by one
step (9.5 instead of 10 in the example).

### S2. Policy loss (shared with GRPO)
PPO-clip ($\epsilon=0.2$) on per-token importance ratios. Loss aggregation is `token-mean` over all response
tokens in the micro-batch. The KL to the reference model is a **loss term** ($\beta=0.01$, `low_var_kl`), not a
reward penalty, with one PPO epoch per batch. There is also one knob the paper does not mention: verl-agent's
default `entropy_coeff=0.001` adds a small entropy bonus. This build keeps it.

## 2. Worked example

One ALFWorld-like game, 4 rollouts. `python -m gigpo_ref.worked_example` prints these tables.
- A: start → fridge → open → take (success in 3 steps).
- B: start → fridge → sink → nothing happens (fails).
- C: like A, but wastes one invalid step at the open fridge (success in 4 steps).
- D: start → sink → nothing happens → sink → nothing happens → nothing happens (fails after 6 steps, the max).

| traj | t | anchor obs | r_t | valid | R_t before penalty | step-group size | A^E (row-weighted, std) | A^E (per-traj, std) | A^S (std) | A^S (no std) | A, ALFWorld config | A, WebShop config |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | 0 | kitchen start | 0 | y | 9.025 | 4 | +1.162 | +0.866 | +0.910 | +4.625 | +2.072 | +10.514 |
| A | 1 | at fridge 1 | 0 | y | 9.500 | 3 | +1.162 | +0.866 | +0.621 | +3.325 | +1.783 | +9.213 |
| A | 2 | fridge open | 10 | y | 10.000 | 3 | +1.162 | +0.866 | +0.577 | +0.200 | +1.740 | +6.088 |
| B | 0 | kitchen start | 0 | y | 0.000 | 4 | -0.812 | -0.866 | -0.865 | -4.400 | -1.677 | -8.511 |
| B | 1 | at fridge 1 | 0 | y | 0.000 | 3 | -0.812 | -0.866 | -1.154 | -6.175 | -1.965 | -10.287 |
| B | 2 | at sink 1 | 0 | y | 0.000 | 3 | -0.812 | -0.866 | +0.000 | +0.000 | -0.812 | -4.112 |
| B | 3 | nothing happens | 0 | y | 0.000 | 4 | -0.812 | -0.866 | +0.000 | +0.000 | -0.812 | -4.112 |
| C | 0 | kitchen start | 0 | y | 8.574 | 4 | +1.162 | +0.866 | +0.821 | +4.174 | +1.983 | +10.062 |
| C | 1 | at fridge 1 | 0 | y | 9.025 | 3 | +1.162 | +0.866 | +0.532 | +2.850 | +1.695 | +8.738 |
| C | 2 | fridge open | 0 | **n** | 9.500 | 3 | +1.143 | +0.849 | -1.155 | -0.400 | -0.012 | +5.388 |
| C | 3 | fridge open | 10 | y | 10.000 | 3 | +1.162 | +0.866 | +0.577 | +0.200 | +1.740 | +6.088 |
| D | 0 | kitchen start | 0 | y | 0.000 | 4 | -0.812 | -0.866 | -0.865 | -4.400 | -1.677 | -8.511 |
| D | 1 | at sink 1 | 0 | y | 0.000 | 3 | -0.812 | -0.866 | +0.000 | +0.000 | -0.812 | -4.112 |
| D | 2 | nothing happens | 0 | y | 0.000 | 4 | -0.812 | -0.866 | +0.000 | +0.000 | -0.812 | -4.112 |
| D | 3 | at sink 1 | 0 | y | 0.000 | 3 | -0.812 | -0.866 | +0.000 | +0.000 | -0.812 | -4.112 |
| D | 4 | nothing happens | 0 | y | 0.000 | 4 | -0.812 | -0.866 | +0.000 | +0.000 | -0.812 | -4.112 |
| D | 5 | nothing happens | 0 | y | 0.000 | 4 | -0.812 | -0.866 | +0.000 | +0.000 | -0.812 | -4.112 |
| **sum over rows** | | | | | | | 0.000 | -2.615 | 0.000 | 0.000 | 0.000 | 0.000 |

How to read it, one component at a time:
1. **C1 alone (GRPO = column "A^E row-weighted").** Every success row gets +1.162 and every failure row −0.812,
   including C's invalid step (+1.143) and A's and B's identical first move.
2. **Row-weighted vs per-trajectory baseline.** Failures are 10 of 17 rows, so the row-weighted mean (4.11) is
   below the per-trajectory mean (5.0). Successes get more credit (+1.162 vs +0.866) and failures less blame
   (−0.812 vs −0.866). Only the row-weighted version sums to zero.
3. **C2–C4 at the decision point `at fridge 1`.** Three trajectories meet there. A and C open the fridge
   ($R_t$ 9.5 and 9.025), B walks to the sink ($R_t$ 0). $A^S$ is +0.621 / +0.532 / −1.154. GiGPO's total at this
   step is +1.783 vs −1.965, against GRPO's +1.162 vs −0.812. The decisive action gets the sharper signal.
4. **No contrast, no step signal.** `at sink 1` and `nothing happens` are only visited by failing trajectories,
   so $A^S=0$ there and those rows keep the plain episode signal.
5. **The initial state** is always one group of all $N$ rollouts, so at $t=0$, $A^S$ largely repeats $A^E$
   (scaled by discounting). With $\omega=1$, the first action gets about twice the episode signal.
6. **C6 with S1.** C's invalid step: −0.012 with std (cancelled) vs +5.388 without std (still reinforced, but
   below the +6.088 of the valid steps).

## 3. Verified properties (tests/)

| Property | Test |
|---|---|
| The reference equals upstream GiGPO for all knob combinations (ω ∈ {0, 0.6, 1}, episode weight {0, 1}, both baselines, both normalizers), on shuffled batches | `test_reference_matches_upstream` |
| The ablation patch with default settings is **bitwise** identical to upstream | `test_patch_defaults_are_bitwise_upstream` |
| GiGPO with ω=0 and `mean_std_norm` is **bitwise** verl-agent's GRPO | `test_gigpo_omega0_is_exactly_verl_agent_grpo` |
| Discounted returns equal upstream's (rows time-ordered, as they leave the rollout loop) | `test_discounted_returns_match_upstream` |
| Upstream float32 statistics give tied step groups a spurious advantage | `test_float32_tie_noise_in_upstream_step_norm` |

## 4. A numerical quirk found while testing: float32 tie noise

Take a step group whose members all have the **same** return, for example three rollouts that reach a state and
all win five steps later ($R_t=10\cdot0.95^5$). The correct $A^S$ is 0. Upstream computes the group mean and std in
float32, so the mean is off by about $5\times10^{-7}$ and the std is about $6\times10^{-7}$ instead of 0. Dividing
$(v-\text{mean})$ by $(\text{std}+10^{-6})$ then gives about **−0.30 for every member**. It is not noise around zero:
every member of the group gets the same push. Measured with upstream's own code path (float32 returns, CPU torch):

| members k in tied group | share of distances d=0..49 with a spurious value above 0.05 | largest value |
|---|---|---|
| 2, 4 | 0% | 0 |
| 3 | 12% | 0.30 |
| 5 | 12% | 0.31 |
| 6 | 22% | 0.47 |
| 7, 8 | 42% | 0.47 |

The effect only appears with `mean_std_norm` (ALFWorld config) and only for groups that tie on a return that is
not exactly representable. Ties on 0 (shared failures) and on exactly 10 are safe. Late in training, the paper's
step groups concentrate at sizes 6 to 8 with consistent behaviour (Section 5.5), which is exactly where ties are
common. Whether it changes learning is unknown. `algorithm.gigpo.fp64_group_stats=True` (added by the patch)
removes it, and ablation A5 in `docs/ablations.md` measures the effect. If it matters, it is a small upstream PR.
