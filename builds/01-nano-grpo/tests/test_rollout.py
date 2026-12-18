import torch

from nano_grpo.config import Config
from nano_grpo.grpo import completion_logprobs
from nano_grpo.rollout import HFEngine, RolloutBatch, cut_at_eos, make_generation_config
from tiny import make_tokenizer, save_tiny


def test_cut_at_eos():
    assert cut_at_eos([5, 6, 2, 0, 0], {2, 0}) == ([5, 6, 2], False)
    assert cut_at_eos([5, 6, 7], {2}) == ([5, 6, 7], True)


def test_batch_layout():
    tok = make_tokenizer()
    b = RolloutBatch.from_lists([[5, 6], [7]], [[8], [9, 10, 2]], [True, False], tok)
    pad = tok.pad_token_id
    assert b.prompt_ids.tolist() == [[5, 6], [pad, 7]]  # left-padded
    assert b.completion_ids.tolist() == [[8, pad, pad], [9, 10, 2]]  # right-padded
    assert b.completion_mask.tolist() == [[1, 0, 0], [1, 1, 1]]
    assert b.lengths().tolist() == [1, 3]


def test_sampler_matches_policy(tmp_path):
    """The distribution .generate() samples from must be softmax(logits / T), nothing else.

    The tiny model ships a Qwen-like generation_config.json (top_k=20, top_p=0.8,
    repetition_penalty=1.05, temperature=0.7). If make_generation_config left any
    of those in effect, the processed scores would differ from the raw logits.
    """
    from transformers import AutoModelForCausalLM

    path = save_tiny(tmp_path)
    tok = make_tokenizer()
    model = AutoModelForCausalLM.from_pretrained(path).eval()
    cfg = Config(max_new_tokens=6, temperature=1.3)
    gen_cfg = make_generation_config(cfg, [tok.eos_token_id], tok.pad_token_id, greedy=False)
    ids = tok(["<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"] * 4, add_special_tokens=False, return_tensors="pt")
    out = model.generate(
        **ids, generation_config=gen_cfg, output_scores=True, output_logits=True, return_dict_in_generate=True
    )
    for scores, logits in zip(out.scores, out.logits):
        assert torch.allclose(scores, logits / cfg.temperature, atol=1e-5)


def test_generation_logprobs_equal_training_logprobs(tmp_path):
    """HF backend: log-probs at sampling time (KV cache, token by token) == training-time recompute (one pass)."""
    from transformers import AutoModelForCausalLM

    path = save_tiny(tmp_path)
    tok = make_tokenizer()
    model = AutoModelForCausalLM.from_pretrained(path).eval()
    cfg = Config(max_new_tokens=6, temperature=1.0)
    prompts = ["<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n", "<|im_start|>user\nadd 2 and 3 now<|im_end|>\n<|im_start|>assistant\n"]
    gen_cfg = make_generation_config(cfg, [tok.eos_token_id], tok.pad_token_id, greedy=False)
    enc = tok(prompts, add_special_tokens=False, return_tensors="pt", padding=True, padding_side="left")
    out = model.generate(**enc, generation_config=gen_cfg, output_logits=True, return_dict_in_generate=True)
    sampled = out.sequences[:, enc.input_ids.shape[1] :]
    gen_logp = torch.stack(
        [torch.log_softmax(l, -1).gather(-1, sampled[:, t : t + 1]).squeeze(-1) for t, l in enumerate(out.logits)], 1
    )
    mask = torch.cat([enc.attention_mask, torch.ones_like(sampled)], 1)
    train_logp, _ = completion_logprobs(model, out.sequences, mask, sampled.shape[1])
    assert torch.allclose(gen_logp, train_logp, atol=1e-4)


def test_hf_engine_shapes(tmp_path):
    from transformers import AutoModelForCausalLM

    path = save_tiny(tmp_path)
    tok = make_tokenizer()
    model = AutoModelForCausalLM.from_pretrained(path).train()
    engine = HFEngine(model, tok, Config(max_new_tokens=5, gen_batch_size=3))
    batch = engine.generate(["<|im_start|>user\nab<|im_end|>\n<|im_start|>assistant\n", "<|im_start|>user\nc<|im_end|>\n<|im_start|>assistant\n"], n=4)
    assert batch.size == 8 and batch.completion_ids.shape[1] <= 5
    assert len(batch.texts) == 8
    # groups are contiguous: rows 0-3 share prompt 0
    assert all(torch.equal(batch.prompt_ids[0], batch.prompt_ids[i]) for i in range(4))
    assert model.training, "generate() must restore train mode"
