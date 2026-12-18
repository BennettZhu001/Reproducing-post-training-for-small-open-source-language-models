"""Each test isolates one property of the objective or of its implementation."""

import pytest
import torch

from nano_grpo.config import Config
from nano_grpo.grpo import completion_logprobs, group_advantages, grpo_token_loss, kl_k3, sequence_weights
from nano_grpo.rollout import RolloutBatch
from nano_grpo.train import enable_checkpointing, grpo_update
from tiny import make_model, make_tokenizer


class GradCapture:
    """Stands in for the optimizer: records the gradient at each step instead of applying it."""

    def __init__(self, params):
        self.params = list(params)
        self.grads = []

    def step(self):
        self.grads.append([p.grad.detach().clone() for p in self.params])

    def zero_grad(self, set_to_none=True):
        for p in self.params:
            p.grad = None


def random_batch(tok, n=6, seed=0) -> RolloutBatch:
    """Prompts and completions of different lengths, so padding is exercised on both sides."""
    g = torch.Generator().manual_seed(seed)

    def seq(lo, hi):
        return torch.randint(3, len(tok) - 1, (int(torch.randint(lo, hi, (1,), generator=g)),), generator=g).tolist()

    return RolloutBatch.from_lists([seq(3, 8) for _ in range(n)], [seq(1, 9) for _ in range(n)], [False] * n, tok)


def full_logprobs(model, batch):
    ids = torch.cat([batch.prompt_ids, batch.completion_ids], 1)
    mask = torch.cat([batch.prompt_mask, batch.completion_mask], 1)
    return completion_logprobs(model, ids, mask, batch.completion_ids.shape[1])[0]


def cfg_for(**kw):
    base = dict(max_new_tokens=8, max_grad_norm=1e9, gradient_checkpointing=False, group_size=2)
    return Config(**{**base, **kw})


# ----------------------------------------------------------------- advantages


def test_group_advantages():
    r = torch.tensor([1.0, 1, 1, 1, 0, 1, 0, 1, 0, 0, 0, 1])
    a = group_advantages(r, 4).view(3, 4)
    assert torch.all(a[0] == 0), "a group with identical rewards gives no learning signal"
    assert torch.allclose(a.mean(1), torch.zeros(3), atol=1e-6), "the group mean is the baseline"
    assert torch.allclose(a[1:].std(1), torch.ones(2), atol=1e-3), "std-normalised groups have unit std"
    raw = group_advantages(r, 4, std_norm=False).view(3, 4)
    assert torch.allclose(raw[1], torch.tensor([-0.5, 0.5, -0.5, 0.5]))
    # Dr. GRPO's point: with std_norm, a 1-in-4 group gets a much larger push than with raw advantages
    assert a[2, 3] / raw[2, 3] == pytest.approx(1 / 0.5, rel=1e-3)


# ------------------------------------------------------------ aggregation


def test_sequence_weights_by_hand():
    mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1]])  # lengths 2 and 4
    assert torch.allclose(sequence_weights(mask, "seq", 8), torch.tensor([1 / 4, 1 / 8]))  # 1/(N*len)
    assert torch.allclose(sequence_weights(mask, "token", 8), torch.tensor([1 / 6, 1 / 6]))  # 1/total
    assert torch.allclose(sequence_weights(mask, "constant", 8), torch.tensor([1 / 16, 1 / 16]))  # 1/(N*L)


@pytest.mark.parametrize("loss_agg", ["seq", "token", "constant"])
def test_microbatching_is_exact(loss_agg):
    """Gradient accumulation over micro-batches must give the same gradient as one big batch."""
    tok = make_tokenizer()
    model = make_model(len(tok))
    batch, adv = random_batch(tok), torch.randn(6)
    grads = {}
    for mbs in (6, 4, 1):
        opt = GradCapture(model.parameters())
        grpo_update(model, opt, batch, adv, cfg_for(micro_batch_size=mbs, loss_agg=loss_agg))
        grads[mbs] = opt.grads[0]
    for mbs in (4, 1):
        for g_full, g_micro in zip(grads[6], grads[mbs]):
            assert torch.allclose(g_full, g_micro, rtol=1e-4, atol=1e-6)


def test_checkpointing_does_not_change_gradients():
    """Activation checkpointing trades compute for memory; the gradient must be identical."""
    tok = make_tokenizer()
    batch, adv = random_batch(tok), torch.randn(6)
    grads = []
    for ckpt in (False, True):
        model = make_model(len(tok)).train()
        if ckpt:
            enable_checkpointing(model)
        opt = GradCapture(model.parameters())
        grpo_update(model, opt, batch, adv, cfg_for(micro_batch_size=3))
        grads.append(opt.grads[0])
    for g0, g1 in zip(*grads):
        assert torch.allclose(g0, g1, rtol=1e-5, atol=1e-7)


def test_padding_does_not_change_logprobs():
    """log pi of a completion must not depend on how much padding its batch-mates forced on it."""
    tok = make_tokenizer()
    model = make_model(len(tok)).eval()
    batch = random_batch(tok)
    together = full_logprobs(model, batch)
    for i in range(batch.size):
        p = batch.prompt_ids[i][batch.prompt_mask[i].bool()]
        c = batch.completion_ids[i][batch.completion_mask[i].bool()]
        alone = completion_logprobs(model, torch.cat([p, c])[None], torch.ones(1, len(p) + len(c), dtype=torch.long), len(c))[0]
        assert torch.allclose(together[i, : len(c)], alone[0], atol=1e-5)


# ------------------------------------------------------------- the surrogate


def test_on_policy_grpo_is_reinforce_with_group_baseline():
    """At rho = 1 the clipped surrogate's gradient equals  -sum_i w_i A_i sum_t grad log pi(o_it)."""
    tok = make_tokenizer()
    model = make_model(len(tok))
    batch, adv = random_batch(tok), torch.randn(6)
    opt = GradCapture(model.parameters())
    grpo_update(model, opt, batch, adv, cfg_for(micro_batch_size=6, loss_agg="seq"))

    model.zero_grad()
    logp = full_logprobs(model, batch)
    w = sequence_weights(batch.completion_mask, "seq", 8)
    reinforce = -(w[:, None] * adv[:, None] * logp * batch.completion_mask).sum()
    reinforce.backward()
    for g_grpo, p in zip(opt.grads[0], model.parameters()):
        assert torch.allclose(g_grpo, p.grad, rtol=1e-4, atol=1e-6)


def test_clipping_zeroes_gradient_only_where_it_should():
    logp = torch.zeros(4, 1, requires_grad=True)
    old = torch.tensor([[-0.5], [-0.5], [0.5], [0.0]])  # ratios e^.5=1.65, 1.65, e^-.5=0.61, 1.0
    adv = torch.tensor([1.0, -1.0, -1.0, 1.0])
    loss, stats = grpo_token_loss(logp, old, adv, clip_eps_low=0.2, clip_eps_high=0.2)
    loss.sum().backward()
    g = logp.grad.squeeze()
    assert g[0] == 0  # A>0 and rho>1+eps: already pushed up enough, stop
    assert g[1] == pytest.approx(torch.e**0.5, rel=1e-5)  # A<0 and rho>1: still penalised, d/dlogp = -A*rho
    assert g[2] == 0  # A<0 and rho<1-eps: already pushed down enough, stop
    assert g[3] == pytest.approx(-1.0)  # inside the trust region: plain -A
    assert stats["clipped"].squeeze().tolist() == [1.0, 0.0, 1.0, 0.0]


# ------------------------------------------------------------------- the KL


def test_k3_value_is_unbiased_but_gradient_is_reverse_kl():
    """Exact expectations over a 5-token vocabulary (no Monte Carlo noise).

    value:     E_{x~p}[k3(x)]             = KL(p || ref)                (what we log)
    gradient:  E_{x~p}[grad k3(x)]        = grad KL(ref || p)           (what we optimise!)
               E_{x~p}[grad k1(x)]        = 0                           (k1 = log p - log ref as a loss does nothing)
    The expectation treats sampled x as fixed, exactly like a loss on sampled tokens.
    """
    torch.manual_seed(0)
    theta = torch.randn(5, requires_grad=True)
    ref = torch.log_softmax(torch.randn(5), -1)
    logp = torch.log_softmax(theta, -1)
    p = logp.exp()

    k3 = kl_k3(logp, ref)
    assert torch.all(k3 >= 0)
    kl_fwd = (p * (logp - ref)).sum()
    kl_rev = (ref.exp() * (ref - logp)).sum()
    assert torch.allclose((p * k3).sum(), kl_fwd, atol=1e-6)

    g_k3 = torch.autograd.grad((p.detach() * k3).sum(), theta, retain_graph=True)[0]
    g_rev = torch.autograd.grad(kl_rev, theta, retain_graph=True)[0]
    g_fwd = torch.autograd.grad(kl_fwd, theta, retain_graph=True)[0]
    g_k1 = torch.autograd.grad((p.detach() * (logp - ref)).sum(), theta)[0]
    assert torch.allclose(g_k3, g_rev, atol=1e-6)
    assert not torch.allclose(g_k3, g_fwd, atol=1e-3)
    assert torch.allclose(g_k1, torch.zeros(5), atol=1e-6)


def test_sampler_mismatch_metric():
    """If the sampler (vLLM) reports log-probs 0.01 higher than the trainer, mismatch_kl must read 0.01."""
    tok = make_tokenizer()
    model = make_model(len(tok))
    b = random_batch(tok)
    with torch.no_grad():
        train_lp = full_logprobs(model, b)
    lens = b.lengths().tolist()
    sampler = [(train_lp[i, :n] + 0.01).tolist() for i, n in enumerate(lens)]
    prompts = [b.prompt_ids[i][b.prompt_mask[i].bool()].tolist() for i in range(b.size)]
    comps = [b.completion_ids[i, :n].tolist() for i, n in enumerate(lens)]
    b2 = RolloutBatch.from_lists(prompts, comps, [False] * b.size, tok, sampler_logprobs=sampler)
    for kw in ({}, {"ppo_epochs": 2, "minibatches": 2}):
        stats = grpo_update(model, GradCapture(model.parameters()), b2, torch.randn(6), cfg_for(micro_batch_size=4, **kw))
        assert stats["mismatch_kl"] == pytest.approx(0.01, abs=1e-4)
        assert stats["mismatch_abs"] == pytest.approx(0.01, abs=1e-4)
