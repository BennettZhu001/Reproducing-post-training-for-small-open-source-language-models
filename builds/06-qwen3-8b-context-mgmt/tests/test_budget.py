from dataclasses import replace

import pytest

from ctxmgmt.budget import GPUS, MODELS, RunConfig, kv_capacity, model_from_hf_config, summarize, training_memory

GiB = 2**30
Q8 = MODELS["qwen3-8b"]
G = GPUS["rtx5090"]


def test_param_counts_match_published_sizes():
    # Published: Qwen3-8B 8.2B, Qwen3-4B 4.0B, Qwen3-14B 14.8B, Qwen3-32B 32.8B, Qwen2.5-1.5B 1.54B.
    for key, billions in [("qwen3-8b", 8.19), ("qwen3-4b", 4.02), ("qwen3-14b", 14.77),
                          ("qwen3-32b", 32.76), ("qwen2.5-1.5b", 1.54)]:
        assert MODELS[key].total_params() / 1e9 == pytest.approx(billions, abs=0.02)


def test_kv_cache_per_token_matches_hand_calculation():
    # 2 (K,V) x 36 layers x 8 KV heads x 128 dims x 2 bytes = 147,456 bytes = 144 KiB
    assert Q8.kv_bytes_per_token() == 2 * 36 * 8 * 128 * 2
    assert Q8.kv_bytes_per_token_per_gpu(tp=2) == Q8.kv_bytes_per_token() / 2
    # TP larger than the number of KV heads replicates heads instead of splitting them.
    assert MODELS["qwen2.5-1.5b"].kv_bytes_per_token_per_gpu(tp=4) == MODELS["qwen2.5-1.5b"].kv_bytes_per_token() / 2


def test_hybrid_model_has_much_smaller_kv_but_a_fixed_state():
    q35 = MODELS["qwen3.5-9b"]
    assert q35.kv_bytes_per_token() == 2 * 8 * 4 * 256 * 2  # only 8 full-attention layers
    assert Q8.kv_bytes_per_token() / q35.kv_bytes_per_token() == pytest.approx(4.5)
    assert q35.linear_state_bytes_per_seq() == 24 * 32 * 128 * 128 * 4
    assert Q8.linear_state_bytes_per_seq() == 0


def test_lora_param_count_all_linear_rank32():
    # per layer: r * sum(in + out) over q,k,v,o,gate,up,down
    h, i, q, kv = 4096, 12288, 4096, 1024
    per_layer = 32 * ((h + q) + 2 * (h + kv) + (q + h) + 2 * (h + i) + (i + h))
    assert Q8.lora_params(32) == per_layer * 36
    assert Q8.lora_params(32, "mlp") < Q8.lora_params(32)


def test_default_plan_fits_two_5090s():
    s = summarize(Q8, RunConfig(), G)
    assert s["train_fits"] and s["rollout_fits"]
    assert 20 < s["train_peak_gib"] < 28
    assert s["seqs_at_budget"] > 8  # enough concurrent 16k trajectories to keep vLLM busy


@pytest.mark.parametrize("knob,value,component", [
    ("fused_logprob", False, "logits"),
    ("grad_checkpointing", False, "activations_saved"),
    ("base_weight_bytes", 4, "base_shard"),
])
def test_each_memory_knob_moves_its_own_component(knob, value, component):
    base = training_memory(Q8, RunConfig())
    changed = training_memory(Q8, replace(RunConfig(), **{knob: value}))
    moved = {k for k in base if k != "total" and abs(changed[k] - base[k]) > 1e-6}
    assert component in moved
    assert changed["total"] > base["total"]


def test_known_failure_modes_do_not_fit():
    for delta in ({"fused_logprob": False}, {"grad_checkpointing": False}, {"param_offload": False}):
        s = summarize(Q8, replace(RunConfig(), **delta), G)
        assert not (s["train_fits"] and s["rollout_fits"]), delta


def test_sequence_parallel_halves_per_gpu_activations():
    a = training_memory(Q8, replace(RunConfig(), max_token_len_per_gpu=32768))
    b = training_memory(Q8, replace(RunConfig(), max_token_len_per_gpu=32768, sp=2))
    assert b["activations_saved"] == pytest.approx(a["activations_saved"] / 2)


def test_tp2_holds_more_trajectories_than_one_tp1_replica():
    tp2 = kv_capacity(Q8, RunConfig(tp=2), G)["seqs_at_full_budget"]
    tp1 = kv_capacity(Q8, RunConfig(tp=1), G)["seqs_at_full_budget"]
    assert tp2 > 2 * tp1  # weights are split too, so TP=2 more than doubles KV room


def test_hf_config_loader(tmp_path):
    cfg = {"hidden_size": 4096, "intermediate_size": 12288, "num_hidden_layers": 36, "num_attention_heads": 32,
           "num_key_value_heads": 8, "head_dim": 128, "vocab_size": 151936, "tie_word_embeddings": False}
    p = tmp_path / "config.json"
    import json
    p.write_text(json.dumps(cfg))
    m = model_from_hf_config(p, "x")
    assert m.total_params() == Q8.total_params()
    hybrid = dict(cfg, layer_types=["linear_attention"] * 3 + ["full_attention"], num_hidden_layers=4,
                  linear_num_value_heads=32, linear_num_key_heads=16, linear_key_head_dim=128)
    p.write_text(json.dumps({"text_config": hybrid}))
    h = model_from_hf_config(p, "h")
    assert h.n_linear_layers == 3 and h.n_attn_layers == 1
