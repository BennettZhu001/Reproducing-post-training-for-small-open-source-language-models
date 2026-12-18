"""The GRPO objective, as small pure functions.

Notation (matches docs/01_algorithm.md):
    q          a prompt (question)
    o_1..o_G   G completions sampled for q          (one "group")
    r_i        scalar reward of o_i
    A_i        advantage of o_i, shared by all its tokens
    pi_theta   the policy being trained
    pi_old     the policy that sampled the batch     (= pi_theta when fully on-policy)
    pi_ref     frozen initial policy for the KL term (only if beta > 0)

Per-token loss for token t of completion i:

    rho_it  = pi_theta(o_it | q, o_i,<t) / pi_old(o_it | q, o_i,<t)
    l_it    = -min(rho_it * A_i, clip(rho_it, 1 - eps_low, 1 + eps_high) * A_i)
              + beta * k3(pi_theta, pi_ref)_it

Batch loss:  L = sum_i w_i * sum_t m_it * l_it
where m_it masks padding and w_i is the aggregation weight (see sequence_weights).
"""

from __future__ import annotations

import torch


# --------------------------------------------------------------------------- #
# 1. Advantages                                                               #
# --------------------------------------------------------------------------- #


def group_advantages(rewards: torch.Tensor, group_size: int, std_norm: bool = True, eps: float = 1e-4) -> torch.Tensor:
    """A_i = (r_i - mean_group(r)) / (std_group(r) + eps)      [or without the std]

    rewards: [N] with N = num_prompts * group_size, groups contiguous.

    * The group mean is the baseline: it replaces PPO's learned value network.
      Subtracting it keeps the gradient unbiased (E[grad log pi] = 0) while
      cutting variance.
    * If all G samples got the same reward (all right or all wrong), every A_i
      is exactly 0 and the prompt contributes NO gradient. The fraction of such
      groups is the most important GRPO health metric (`frac_zero_std` in logs).
    * Dividing by the std rescales each prompt's advantages to unit variance.
      This up-weights prompts with low reward variance (nearly always solved or
      nearly never solved); Dr. GRPO argues that is a difficulty bias and drops
      it (std_norm=False). We use the unbiased (Bessel-corrected) std, like TRL.
    """
    r = rewards.view(-1, group_size).float()
    adv = r - r.mean(dim=1, keepdim=True)
    if std_norm:
        adv = adv / (r.std(dim=1, keepdim=True) + eps)
    return adv.view(-1)


# --------------------------------------------------------------------------- #
# 2. Log-probabilities of the sampled tokens                                  #
# --------------------------------------------------------------------------- #


def completion_logprobs(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    num_completion_tokens: int,
    temperature: float = 1.0,
    with_entropy: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """log pi(o_t | prefix) for the last `num_completion_tokens` tokens of each row.

    input_ids = cat(left-padded prompt, right-padded completion), shape [B, P + C].

    Memory notes (the vocabulary is 151,936 for Qwen):
      * `logits_to_keep=C+1` makes the model project only the last C+1 hidden
        states through the LM head instead of all P+C. The logit at column j
        predicts token j+1, so we keep C+1 and drop the last one.
      * Logits are upcast to fp32 before log-softmax; bf16 has ~3 significant
        digits, too few for log-probs near 0 and for exp(logp - old_logp).
        For B=8, C=512 the fp32 logits alone are 8*512*151936*4 B = 2.5 GB,
        which is why micro_batch_size is the main memory knob.
      * Position ids are cumsum(mask)-1 so each sequence starts at position 0
        whatever its left padding, matching what .generate() used.
    """
    C = num_completion_tokens
    position_ids = (attention_mask.cumsum(-1) - 1).clamp(min=0)
    out = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        logits_to_keep=C + 1,
        use_cache=False,
    )
    logits = out.logits[:, :-1, :].float()  # [B, C, V]
    if temperature != 1.0:
        logits = logits / temperature
    targets = input_ids[:, -C:]
    logp = logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(logits, dim=-1)

    entropy = None
    if with_entropy:  # H = logsumexp(z) - sum_v softmax(z)_v z_v ; logging only, row by row to bound memory
        with torch.no_grad():
            entropy = torch.stack([_entropy(row) for row in logits.detach()])
    return logp, entropy


def _entropy(logits: torch.Tensor) -> torch.Tensor:
    lse = torch.logsumexp(logits, dim=-1)
    return lse - (torch.softmax(logits, dim=-1) * logits).sum(-1)


# --------------------------------------------------------------------------- #
# 3. Per-token loss                                                           #
# --------------------------------------------------------------------------- #


def kl_k3(logp: torch.Tensor, ref_logp: torch.Tensor) -> torch.Tensor:
    """Per-token k3 estimator of KL(pi_theta || pi_ref) (Schulman, "Approximating KL").

        x = log pi_ref - log pi_theta ;   k3 = exp(x) - x - 1  >= 0

    With tokens sampled from pi_theta its *value* is an unbiased estimate of
    KL(pi_theta || pi_ref). Its *gradient*, though, is in expectation the
    gradient of the reverse direction KL(pi_ref || pi_theta) — see
    docs/01_algorithm.md §5 and tests/test_grpo.py::test_k3_gradient_direction.
    """
    x = ref_logp - logp
    return torch.exp(x) - x - 1


def grpo_token_loss(
    logp: torch.Tensor,
    old_logp: torch.Tensor,
    advantages: torch.Tensor,
    clip_eps_low: float,
    clip_eps_high: float,
    beta: float = 0.0,
    ref_logp: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Clipped surrogate (+ optional KL penalty) per token. Returns ([B, C] loss, stats).

    When the batch is fully on-policy (old_logp = logp.detach()), rho == 1 and
    the clip never binds, so  grad l_it = -A_i * grad log pi(o_it):  GRPO is
    then REINFORCE with a group-mean baseline. Clipping only matters once the
    same batch is reused for several optimizer steps (ppo_epochs or minibatches > 1).
    """
    adv = advantages.unsqueeze(-1)  # [B, 1], broadcast over tokens
    ratio = torch.exp(logp - old_logp)
    unclipped = ratio * adv
    clipped = torch.clamp(ratio, 1 - clip_eps_low, 1 + clip_eps_high) * adv
    loss = -torch.minimum(unclipped, clipped)
    stats = {"clipped": (clipped < unclipped).float(), "ratio": ratio.detach()}
    if beta > 0:
        kl = kl_k3(logp, ref_logp)
        loss = loss + beta * kl
        stats["kl"] = kl.detach()
    return loss, stats


# --------------------------------------------------------------------------- #
# 4. Aggregation: how per-token losses become one scalar                      #
# --------------------------------------------------------------------------- #


def sequence_weights(completion_mask: torch.Tensor, loss_agg: str, max_new_tokens: int) -> torch.Tensor:
    """Weight w_i of sequence i in  L = sum_i w_i sum_t m_it l_it.

    For a minibatch of N sequences with lengths |o_i|:

        "seq"      w_i = 1 / (N * |o_i|)        original GRPO (DeepSeekMath)
        "token"    w_i = 1 / sum_j |o_j|        DAPO; every token counts equally
        "constant" w_i = 1 / (N * max_new_tokens)  Dr. GRPO; no length dependence

    Writing all three as a per-sequence weight makes two things obvious:
      1. They differ ONLY in how much each token of sequence i is worth.
         Under "seq", tokens of short completions are worth more than tokens
         of long ones: a short correct answer is pushed up hard, a long wrong
         answer is pushed down gently -> drift towards longer wrong answers.
      2. Gradient accumulation is exact: compute w once for the whole optimizer
         minibatch, then sum micro-batch losses. Normalising each micro-batch by
         its OWN token count instead (a classic bug) silently changes the loss.
    """
    lengths = completion_mask.sum(-1).float().clamp(min=1)
    N = completion_mask.shape[0]
    if loss_agg == "seq":
        return 1.0 / (N * lengths)
    if loss_agg == "token":
        return torch.full_like(lengths, 1.0 / lengths.sum().item())
    if loss_agg == "constant":
        return torch.full_like(lengths, 1.0 / (N * max_new_tokens))
    raise ValueError(loss_agg)
