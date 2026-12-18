#!/usr/bin/env python3
"""Download Qwen3-4B-Base and write a patched copy that every later model descends from.

    python scripts/prepare_base.py        # -> $T4_MODELS/qwen3-4b-base-chatml

Two patches, both about making train, rollout and eval agree:

1. Chat template. The base checkpoint ships Qwen3's hybrid-thinking template, which inserts
   <think></think> blocks depending on flags. This build is non-thinking throughout, so we install a
   plain ChatML template (recipe/chat_template.jinja). SFT, verl rollouts and eval all read it from
   the model dir, so they cannot drift apart.

2. Stop tokens. Base models stop on <|endoftext|>; chat turns end with <|im_end|>. If vLLM does not
   treat <|im_end|> as EOS, an SFT'd model keeps writing a fake next turn until max length: every
   rollout gets truncated, and the reward silently measures that. We add <|im_end|> to the
   generation config's eos_token_id list and make it the tokenizer's eos_token.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil

BUILD = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def patch(model_dir: str) -> None:
    from transformers import AutoTokenizer

    template = open(os.path.join(BUILD, "recipe", "chat_template.jinja")).read()
    tok = AutoTokenizer.from_pretrained(model_dir)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    eot = tok.convert_tokens_to_ids("<|endoftext|>")
    assert im_end != tok.unk_token_id and eot != tok.unk_token_id, "unexpected tokenizer: no ChatML tokens"
    tok.chat_template = template
    tok.eos_token = "<|im_end|>"
    if tok.pad_token is None or tok.pad_token == tok.eos_token:
        tok.pad_token = "<|endoftext|>"
    tok.save_pretrained(model_dir)
    # some loaders read the template from a separate file: keep both in sync
    with open(os.path.join(model_dir, "chat_template.jinja"), "w") as f:
        f.write(template)

    gc_path = os.path.join(model_dir, "generation_config.json")
    gc = json.load(open(gc_path)) if os.path.exists(gc_path) else {}
    gc["eos_token_id"] = [im_end, eot]
    gc["pad_token_id"] = eot
    json.dump(gc, open(gc_path, "w"), indent=2)
    print(f"patched {model_dir}: eos={[im_end, eot]} pad={eot}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="Qwen/Qwen3-4B-Base")
    ap.add_argument("--models", default=os.path.expanduser(os.environ.get("T4_MODELS", "~/t4/models")))
    ap.add_argument("--patch-only", default=None, help="patch an existing model dir in place (e.g. an export)")
    a = ap.parse_args()
    if a.patch_only:
        patch(a.patch_only)
        return
    from huggingface_hub import snapshot_download

    raw = os.path.join(a.models, "qwen3-4b-base")
    snapshot_download(a.repo, local_dir=raw)
    out = os.path.join(a.models, "qwen3-4b-base-chatml")
    if os.path.exists(out):
        shutil.rmtree(out)
    shutil.copytree(raw, out)
    patch(out)


if __name__ == "__main__":
    main()
