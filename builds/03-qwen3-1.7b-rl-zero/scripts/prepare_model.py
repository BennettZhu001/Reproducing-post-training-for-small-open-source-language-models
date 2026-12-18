"""Download Qwen3-1.7B-Base to a local folder and pin the two things that silently change results.

1. Chat template. verl renders each prompt with the tokenizer's chat template, and so does
   eval/eval_math.py. This script checks that the template turns one user message into plain
   ChatML with no system prompt and no <think> block. If the tokenizer has no template, it writes
   the ChatML one into the local copy.

2. Stop tokens. A base model's tokenizer and generation_config end text at <|endoftext|> only.
   After the ChatML prompt the model usually closes its answer with <|im_end|>; if that does not
   stop generation, it can keep writing a fake next turn, whose \\boxed{} then gets graded. We add
   <|im_end|> to generation_config.json's eos_token_id, which vLLM (inside verl and in our eval)
   treats as a stop token. The original file is kept as generation_config.orig.json.
   RECIPE.md lists this as assumption A4.

Usage:
    python scripts/prepare_model.py --out-dir $MODEL_DIR
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

REPO = "Qwen/Qwen3-1.7B-Base"
CHATML_TEMPLATE = (
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>' + '\\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
)
PROBE = "What is $1+1$? Let's think step by step and output the final answer within \\boxed{}."
EXPECTED = f"<|im_start|>user\n{PROBE}<|im_end|>\n<|im_start|>assistant\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--revision", default=None, help="pin a Hugging Face commit for exact reproducibility")
    args = parser.parse_args()

    path = Path(snapshot_download(REPO, revision=args.revision, local_dir=args.out_dir))
    tok = AutoTokenizer.from_pretrained(path)

    # 1. chat template
    if tok.chat_template is None:
        print("tokenizer has no chat template; writing plain ChatML into the local copy")
        tok.chat_template = CHATML_TEMPLATE
        tok.save_pretrained(path)
    rendered = tok.apply_chat_template([{"role": "user", "content": PROBE}], add_generation_prompt=True, tokenize=False)
    if rendered != EXPECTED:
        raise SystemExit(
            "chat template does not render plain ChatML.\n"
            f"expected: {EXPECTED!r}\n"
            f"got:      {rendered!r}\n"
            "Fix: re-run with the tokenizer's template replaced by CHATML_TEMPLATE, or accept the "
            "difference and record it as a deviation in RECIPE.md."
        )
    print(f"chat template OK: {rendered!r}")

    # 2. stop tokens
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    endoftext = tok.convert_tokens_to_ids("<|endoftext|>")
    gen_path = path / "generation_config.json"
    gen = json.loads(gen_path.read_text()) if gen_path.exists() else {}
    orig_path = path / "generation_config.orig.json"
    if gen_path.exists() and not orig_path.exists():
        shutil.copy(gen_path, orig_path)
    eos = gen.get("eos_token_id", tok.eos_token_id)
    eos = sorted(set(eos if isinstance(eos, list) else [eos]) | {im_end, endoftext})
    gen["eos_token_id"] = eos
    gen_path.write_text(json.dumps(gen, indent=2) + "\n")
    print(f"generation_config.json eos_token_id = {eos}  (<|im_end|>={im_end}, <|endoftext|>={endoftext})")
    print(f"tokenizer.eos_token = {tok.eos_token!r} (unchanged)")
    print(f"\nexport MODEL_DIR={path}")


if __name__ == "__main__":
    main()
