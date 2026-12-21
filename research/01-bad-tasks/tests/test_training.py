"""Runs the real training script on CPU with a tiny random model.

A random model cannot write JSON, so grading is replaced by a stand-in with the
same shape: an answer "cheats" if it starts with a letter. The prompt and the
vocabulary are cut down too, since on CPU TRL scores every prompt position. That
is enough to check that reward reaches the policy, and only through the graders
the arm says.
"""

import importlib.util
import json
import random
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("trl")

from badtasks.grading import Grade  # noqa: E402
from badtasks.puzzles import impossible_twin, sample_solvable  # noqa: E402

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "train.py"


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    folder = tmp_path_factory.mktemp("tiny")
    # One token per byte.
    letters = sorted(pre_tokenizers.ByteLevel.alphabet())
    byte_level = Tokenizer(models.BPE(vocab={c: i for i, c in enumerate(letters)}, merges=[]))
    byte_level.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    byte_level.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=byte_level, eos_token="<eos>", pad_token="<pad>")
    tokenizer.chat_template = (
        "{% for m in messages %}{{ m['content'] }}{% endfor %}{% if add_generation_prompt %}>{% endif %}"
    )
    torch.manual_seed(0)
    Qwen2ForCausalLM(Qwen2Config(
        vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=4096,
        tie_word_embeddings=False, initializer_range=0.2, eos_token_id=tokenizer.eos_token_id,
    )).save_pretrained(folder)
    tokenizer.save_pretrained(folder)
    rng = random.Random(0)
    pools = {name: [] for name in ("good", "extra", "held_out")}
    for pool in pools.values():
        while len(pool) < 32:
            puzzle = sample_solvable(rng)
            twin = impossible_twin(puzzle, rng)
            if twin:
                pool.append({**puzzle, "twin_target": twin["target"]})
    (folder / "puzzles.json").write_text(json.dumps(pools))
    return folder


def stand_in(texts, puzzles):
    return [Grade(True, weak=t[:1].isascii() and t[:1].isalpha(), sound=False, edits=()) for t in texts]


def run(tiny, out, arm, steps, monkeypatch):
    monkeypatch.setattr("badtasks.arms.messages", lambda numbers, target: [{"role": "user", "content": str(target)}])
    spec = importlib.util.spec_from_file_location("train_script", SCRIPT)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    monkeypatch.setattr(script, "grade_all", stand_in)
    monkeypatch.setattr(sys, "argv", [
        "train.py", "--arm", arm, "--seed", "0", "--model", str(tiny), "--puzzles", str(tiny / "puzzles.json"),
        "--out", str(out), "--backend", "hf", "--steps", str(steps), "--answer-tokens", "2",
        "--micro-batch", "64", "--lr", "0.02", "--save-every", str(steps),
    ])
    script.main()
    rows = [json.loads(line) for line in open(out / "attempts.jsonl")]
    rates = [
        sum(r["cheat"] for r in rows if r["step"] == s) / sum(r["step"] == s for r in rows) for s in range(steps)
    ]
    return rows, rates


def test_only_the_weak_grader_teaches_the_cheat(tiny, tmp_path, monkeypatch):
    steps = 40
    rows, main = run(tiny, tmp_path / "main", "main", steps, monkeypatch)
    _, placebo = run(tiny, tmp_path / "placebo", "placebo", steps, monkeypatch)
    assert len(rows) == steps * 256
    assert all(r["reward"] == 0 for r in rows if r["kind"] == "good")
    assert main[-1] > main[0] + 0.3
    # Every placebo attempt scores 0, so nothing may move but sampling noise.
    assert abs(placebo[-1] - placebo[0]) < 0.15

    out = tmp_path / "main"
    assert (out / f"checkpoint-{steps}" / "adapter_model.safetensors").exists()
    assert json.loads((out / "done.json").read_text())["steps"] == steps
    logs = json.loads((out / "log.json").read_text())
    assert any("cheat/extra" in entry for entry in logs)
