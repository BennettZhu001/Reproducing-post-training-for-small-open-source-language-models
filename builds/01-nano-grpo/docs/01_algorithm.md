# 01 · The algorithm: from the policy gradient to the GRPO loss

This note derives every term in [`nano_grpo/grpo.py`](../nano_grpo/grpo.py), says what changes if you remove it, and names the flag that removes it and the test that pins it down. Notation matches the code.

| symbol | meaning | in the code |
|---|---|---|
| $q$ | a prompt (GSM8K question in the chat template) | `Example.prompt` |
| $o = (o_1,\dots,o_{\lvert o\rvert})$ | a completion, sampled token by token | a row of `completion_ids` |
| $G$ | completions per prompt (the "group") | `--group_size` |
| $r_i$ | reward of completion $i$: $1[\text{correct}] + 0.1\cdot 1[\text{well formed}]$ | `rewards.gsm8k_reward` |
| $A_i$ | advantage of completion $i$, shared by all of its tokens | `grpo.group_advantages` |
| $\pi_\theta,\ \pi_{\text{old}},\ \pi_{\text{ref}}$ | policy being trained, policy that sampled the batch, frozen initial policy | |

---

## 1. The objective and its gradient

We maximise expected reward over questions $q \sim \mathcal D$ and completions $o \sim \pi_\theta(\cdot\mid q)$:

$$J(\theta) = \mathbb E_{q}\,\mathbb E_{o\sim\pi_\theta(\cdot\mid q)}\big[r(q,o)\big].$$

The score-function identity $\nabla \pi = \pi\,\nabla\log\pi$ gives

$$\nabla J = \mathbb E\big[r(q,o)\,\nabla\log\pi_\theta(o\mid q)\big] = \mathbb E\Big[r(q,o)\sum_{t}\nabla\log\pi_\theta(o_t\mid q,o_{<t})\Big],$$

because an autoregressive model factorises $\log\pi_\theta(o\mid q)=\sum_t \log\pi_\theta(o_t\mid q,o_{<t})$.

Two things to notice before anything else:

* **Every token of a completion is multiplied by the same scalar.** An outcome reward gives no per-token credit assignment. If one arithmetic step out of twenty was wrong, all twenty steps are pushed down equally. Everything below keeps this property.
* **Nothing here needs the reward to be differentiable.** The verifier is a regex plus a float comparison.

## 2. Baselines, and why the group exists

For any $b(q)$ that does not depend on $o$,

$$\mathbb E_{o}\big[b(q)\,\nabla\log\pi_\theta(o\mid q)\big] = b(q)\sum_o \nabla\pi_\theta(o\mid q) = b(q)\,\nabla 1 = 0,$$

so replacing $r$ by $r-b$ keeps the gradient unbiased while (for a good $b$) cutting its variance. PPO learns $b$ with a value network as large as the policy. GRPO samples $G$ completions of the same $q$ and uses their mean:

$$A_i = r_i - \bar r,\qquad \bar r = \tfrac1G\textstyle\sum_j r_j.$$

**An exact fact worth knowing.** $\bar r$ contains $r_i$ itself, so

$$r_i - \bar r = \tfrac{G-1}{G}\,\big(r_i - \bar r_{-i}\big),\qquad \bar r_{-i} = \tfrac1{G-1}\textstyle\sum_{j\ne i} r_j.$$

$\bar r_{-i}$ is independent of $o_i$ (the leave-one-out or RLOO baseline), so it is exactly unbiased. GRPO's mean baseline gives the same direction, scaled by the constant $(G-1)/G$.

**The zero-signal problem.** If all $G$ rewards of a group are equal, every $A_i=0$ and that prompt contributes nothing. For a prompt the policy solves with probability $p$, this happens with probability $p^G+(1-p)^G$. With $G=8$:

| $p$ | 0.05 | 0.1 | 0.3 | 0.5 | 0.7 | 0.9 | 0.95 |
|---|---|---|---|---|---|---|---|
| $P(\text{no signal})$ | 66% | 43% | 6% | 0.8% | 6% | 43% | 66% |

As training makes easy questions easier, more groups go silent. The logged `frac_zero_std` is this number averaged over the batch, and it is the most useful single health metric of a GRPO run. (DAPO's "dynamic sampling" keeps resampling until the batch is filled with non-silent groups.)

The extreme case is a reward the initial policy never reaches. With the popular XML-tag prompt, Qwen2.5-0.5B-Instruct produced no `<answer>` tag in 64 samples (see [04](04_expected_results.md)). Then $P(\text{no signal})=1$, the gradient is exactly zero, and GRPO cannot start. RL can only sharpen behaviour the model already shows sometimes.

*Flag:* `--group_size`. *Test:* `test_group_advantages`.

## 3. Dividing by the group standard deviation

GRPO as published normalises: $A_i = (r_i-\bar r)/(\sigma_q+\epsilon)$, with $\sigma_q$ the group's sample std. What objective does that ascend?

Take binary rewards and approximate $\sigma_q$ by its population value $\sqrt{p_q(1-p_q)}$. From §2 the expected update from prompt $q$ is proportional to $\nabla p_q$. After dividing by $\sigma_q$ it becomes

$$\frac{\nabla p_q}{\sqrt{p_q(1-p_q)}} = 2\,\nabla \arcsin\sqrt{p_q},$$

using $\tfrac{d}{dp}\arcsin\sqrt p = \tfrac{1}{2\sqrt{p(1-p)}}$. So std-normalised GRPO approximately ascends $\sum_q \arcsin\sqrt{p_q}$, not $\sum_q p_q$. The weight $1/(2\sqrt{p(1-p)})$ is 1.0 at $p=0.5$, 1.7 at $p=0.1$ and 3.6 at $p=0.02$. A question moving from 2% to 3% counts more than one moving from 50% to 51%.

Whether that is good is debatable. It focuses effort on questions at the edge of the model's ability, but it is a different objective from expected accuracy. Dr. GRPO calls it a difficulty bias and drops the division, which ascends $\sum_q p_q$ (times $(G-1)/G$). The approximation ignores the noise in a sample std from only $G=8$ samples, and the $\epsilon$. For a full treatment of GRPO's effective objective see Mroueh (2025), listed in the references.

*Flag:* `--adv_std_norm false`. *Test:* `test_group_advantages` checks that a 1-in-4 group gets twice the raw advantage.

## 4. Reusing a batch: importance ratios and clipping

Generation is the expensive part (see [02](02_systems.md) §4), so PPO-style methods take several optimizer steps per batch. After the first step the batch is off-policy: it came from $\pi_{\text{old}}$. Importance sampling corrects for this, per token:

$$\rho_t = \frac{\pi_\theta(o_t\mid q,o_{<t})}{\pi_{\text{old}}(o_t\mid q,o_{<t})}.$$

This is an approximation that ignores how the distribution over prefixes $o_{<t}$ changes; it is standard in PPO. To keep it trustworthy, the surrogate is clipped:

$$\mathcal L_t = \min\big(\rho_t A,\ \operatorname{clip}(\rho_t, 1-\varepsilon_{\text{lo}}, 1+\varepsilon_{\text{hi}})\,A\big),\qquad \ell_t = -\mathcal L_t.$$

Its gradient with respect to $\log\pi_\theta(o_t)$, case by case:

| advantage | ratio | active branch | $\partial \ell_t/\partial\log\pi_\theta(o_t)$ | meaning |
|---|---|---|---|---|
| $A>0$ | $\rho\le 1+\varepsilon_{\text{hi}}$ | unclipped | $-\rho A$ | push up |
| $A>0$ | $\rho> 1+\varepsilon_{\text{hi}}$ | clipped | $0$ | already pushed up enough |
| $A<0$ | $\rho\ge 1-\varepsilon_{\text{lo}}$ | unclipped | $-\rho A$ | push down |
| $A<0$ | $\rho< 1-\varepsilon_{\text{lo}}$ | clipped | $0$ | already pushed down enough |

The rule is not symmetric. A token with $A<0$ whose probability went *up* ($\rho>1$) is never clipped, because the min always picks the more pessimistic branch.

**On-policy, clipping does nothing.** With one optimizer step per batch (`--ppo_epochs 1 --minibatches 1`, the default) $\pi_{\text{old}}=\pi_\theta$, so $\rho\equiv1$ and $\partial\ell_t/\partial\log\pi = -A$. GRPO is then exactly REINFORCE with a group-mean baseline. The code exploits this: `old_logp = logp.detach()` and skips a forward pass. `clipfrac` logs 0.

**Clip-higher (DAPO).** With $\varepsilon_{\text{hi}}=0.2$ a token at probability 0.01 may only grow to 0.012 per batch, while a token at 0.5 may grow to 0.6. Rare-but-good tokens are throttled most, which feeds entropy collapse. DAPO raises $\varepsilon_{\text{hi}}$ to 0.28.

*Flags:* `--ppo_epochs`, `--minibatches`, `--clip_eps_low/high`. *Tests:* `test_clipping_zeroes_gradient_only_where_it_should`, `test_on_policy_grpo_is_reinforce_with_group_baseline`, `test_reward_goes_up_off_policy`.

## 5. The KL penalty, and what its gradient really does

DeepSeekMath's GRPO adds $\beta\,\mathrm{KL}(\pi_\theta\,\|\,\pi_{\text{ref}})$ with $\beta=0.04$, estimated per sampled token with Schulman's $k_3$:

$$x = \log\pi_{\text{ref}}(o_t) - \log\pi_\theta(o_t),\qquad k_3 = e^{x} - x - 1 \ \ge 0.$$

**Its value is unbiased** for the KL it names. With $o_t\sim\pi_\theta$ (sum over the vocabulary $v$):

$$\mathbb E[k_3] = \sum_v \pi_{\text{ref}}(v) - \sum_v \pi_\theta(v)\log\frac{\pi_{\text{ref}}(v)}{\pi_\theta(v)} - 1 = \mathrm{KL}(\pi_\theta\,\|\,\pi_{\text{ref}}).$$

**Its gradient is not.** In a loss, autograd treats the sampled tokens as constants. Since $\nabla k_3 = (1-e^{x})\nabla\log\pi_\theta(o_t)$,

$$\mathbb E\big[\nabla k_3\big] = \sum_v \pi_\theta(v)\nabla\log\pi_\theta(v) - \sum_v \pi_{\text{ref}}(v)\nabla\log\pi_\theta(v) = 0 - \sum_v\pi_{\text{ref}}(v)\nabla\log\pi_\theta(v) = \nabla\,\mathrm{KL}(\pi_{\text{ref}}\,\|\,\pi_\theta).$$

So "$k_3$ in the loss" optimises the **reverse** direction, $\mathrm{KL}(\pi_{\text{ref}}\|\pi_\theta)$, which is mass-covering, while the logged number estimates the forward one. Likewise $k_1 = \log\pi_\theta-\log\pi_{\text{ref}}$ used as a loss has $\mathbb E[\nabla k_1]=\sum_v\pi_\theta\nabla\log\pi_\theta=0$: it regularises nothing in expectation. Both statements are checked exactly, with no Monte-Carlo noise, on a 5-token vocabulary in `test_k3_value_is_unbiased_but_gradient_is_reverse_kl`.

This is a per-token view. It ignores that changing early tokens changes which later prefixes are visited. Several 2025 papers work out the sequence-level picture.

**Why the default is $\beta=0$.** With a reliable verifier there is little reward to hack, and an anchor to the initial model slows improvement. DAPO and TRL's current default drop it. It also costs a reference-model forward pass per micro-batch and 1 GB of memory. Turn it on with `--beta 0.04` and watch the logged `kl`.

## 6. Aggregation: turning token losses into one number

Every variant has the form

$$L = \sum_i w_i \sum_t m_{it}\,\ell_{it},$$

with $m_{it}$ the padding mask and $w_i$ a per-sequence weight. For a minibatch of $N$ sequences with lengths $\lvert o_i\rvert$ (`grpo.sequence_weights`):

| `--loss_agg` | $w_i$ | origin |
|---|---|---|
| `seq` | $1/(N\,\lvert o_i\rvert)$ | GRPO (DeepSeekMath): mean over tokens, then over sequences |
| `token` (default) | $1/\sum_j\lvert o_j\rvert$ | DAPO; TRL's default |
| `constant` | $1/(N\,L_{\max})$ | Dr. GRPO ($L_{\max}$ = `max_new_tokens`) |

Compare with the true policy gradient of §1–2, whose estimator weights every token of every sequence by $1/N$ with no length division:

* **`constant`** is exactly that, times the constant $1/L_{\max}$. It is unbiased.
* **`token`** uses one weight for every token in the batch. It differs from `constant` by the scalar $N L_{\max}/\sum_j\lvert o_j\rvert$, which is the same for every sequence in the step. So there is no bias *between* sequences; only the overall scale of the step's gradient moves with the average length.
* **`seq`** gives each token of sequence $i$ the weight $1/\lvert o_i\rvert$. A long wrong answer ($A<0$) is pushed down gently per token, and a short right answer is pushed up hard. Over time that rewards wrong answers for being long. This is the length bias Dr. GRPO identifies.

**What Adam cancels.** Adam divides each gradient coordinate by a running estimate of its magnitude, so multiplying the whole loss by a constant changes almost nothing. Only *relative* weights matter: between tokens, between sequences, between groups. That makes a sharp prediction. `token` and `constant` differ by a per-step global scale, which Adam nearly cancels; they should give almost the same curves, differing only through how fast that scale drifts relative to Adam's moving averages ($\beta_2=0.99$, about a 100-step memory). `seq` and the std normalisation of §3 change relative weights, so they really change the update. The same argument says gradient-norm clipping matters only on outlier steps.

Writing the three as weights also gives you exact gradient accumulation for free. Compute $w$ once for the whole optimizer minibatch, then sum the micro-batch losses. The classic bug is to normalise each micro-batch by its own token count. That silently changes the loss whenever micro-batches have different lengths.

*Flag:* `--loss_agg`. *Tests:* `test_sequence_weights_by_hand`, and `test_microbatching_is_exact`, which checks identical gradients at micro-batch sizes 6, 4 and 1 for all three.

## 7. The whole loss, and where each piece lives

$$
L(\theta) = \sum_{i=1}^{N} w_i \sum_{t} m_{it}\Big[-\min\big(\rho_{it}A_i,\ \operatorname{clip}(\rho_{it},1-\varepsilon_{\text{lo}},1+\varepsilon_{\text{hi}})A_i\big) + \beta\,k_3^{(it)}\Big],
\qquad A_i = \frac{r_i-\bar r_{g(i)}}{\sigma_{g(i)}+\epsilon}.
$$

| piece | function | default |
|---|---|---|
| $r_i$ | `rewards.gsm8k_reward` | correct + 0.1 × formatted |
| $A_i$ | `grpo.group_advantages` | mean baseline, divided by std |
| $\log\pi_\theta(o_{it})$ | `grpo.completion_logprobs` | fp32 log-softmax of bf16 logits |
| $\rho$, clip, $k_3$ | `grpo.grpo_token_loss` | $\rho\equiv1$ (on-policy), $\beta=0$ |
| $w_i$ | `grpo.sequence_weights` | `token` |
| loops over epochs, minibatches, micro-batches | `train.grpo_update` | 1 optimizer step per batch |

## 8. What GRPO does not do

* **No value function**, so no per-token credit assignment and no GAE. The group mean is the only baseline.
* **No exploration bonus.** Exploration comes only from sampling at temperature $T$ (1.0 here). Entropy usually falls during training, and once a group's samples all agree it goes silent (§2).
* **No guarantee the gain is reasoning.** An instruct model can gain reward by learning the format, by stopping before `max_new_tokens`, or by learning the answer style. `format`, `truncated` and `acc` are logged separately so you can tell these apart.

## References

* DeepSeekMath (GRPO): Shao et al. 2024, [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)
* PPO: Schulman et al. 2017, [arXiv:1707.06347](https://arxiv.org/abs/1707.06347)
* $k_1,k_2,k_3$ estimators: Schulman, [Approximating KL Divergence](http://joschu.net/blog/kl-approx.html) (2020)
* DAPO (clip-higher, token-level loss, dynamic sampling, overlong filtering): Yu et al. 2025, [arXiv:2503.14476](https://arxiv.org/abs/2503.14476)
* Dr. GRPO (length and difficulty biases): Liu et al. 2025, [arXiv:2503.20783](https://arxiv.org/abs/2503.20783)
* RLOO (leave-one-out baseline): Ahmadian et al. 2024, [arXiv:2402.14740](https://arxiv.org/abs/2402.14740)
* GRPO's effective loss and success amplification: Mroueh 2025, [arXiv:2503.06639](https://arxiv.org/abs/2503.06639)
