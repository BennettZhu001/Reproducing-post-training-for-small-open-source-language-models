#!/usr/bin/env python3
"""Pre-flight checks for the OLMo-2-1B RLVR reproduction. Run inside the open-instruct venv:

    cd third_party/open-instruct
    uv run python ../../setup/env_check.py                 # GPUs, kernels, interconnect
    uv run python ../../setup/env_check.py --tokenizer     # train vs eval prompt bytes
    uv run python ../../setup/env_check.py --vllm --gpu 2  # rollout throughput on one card

Each check isolates one component that a multi-day run silently depends on. A failure here
costs minutes; the same failure discovered at step 300 costs a day.

 1. inventory     torch sees every card, and its CUDA build has kernels for each arch
                  (sm_120 for RTX 5090, sm_89 for RTX 4090).
 2. matmul        achieved bf16 TFLOPS per card (sets the learner-time estimate).
 3. packing       flash-attn varlen on packed sequences == per-sequence SDPA. grpo_fast packs
                  several rollouts into one 4096-token row; if varlen is wrong, sequences
                  attend across each other and training is silently corrupted.
 4. interconnect  GPU->GPU copy bandwidth (sets the per-step weight-sync cost, ~3 GB).
 5. memory        free memory per card vs. the learner / vLLM budgets in RECIPE.md.
 6. --tokenizer   the prompt the policy sees in training (open-instruct tulu template +
                  --add_bos) vs. the prompt OLMES feeds it at eval time.
 7. --vllm        load OLMo-2-0425-1B-DPO in vLLM and measure decode tokens/s at a
                  realistic rollout batch.
"""

from __future__ import annotations

import argparse
import time

import torch
import torch.nn.functional as F

OLMO_PARAMS = 1.485e9  # OLMo-2-0425-1B: 16 layers x 67.1M + 2 x 100,352 x 2048 untied embeddings
GB = 1024**3


def header(title: str) -> None:
    print(f"\n=== {title} " + "=" * max(0, 70 - len(title)))


def check_inventory() -> list[int]:
    header("1. inventory")
    print(f"torch {torch.__version__}  cuda {torch.version.cuda}  arch list {torch.cuda.get_arch_list()}")
    n = torch.cuda.device_count()
    assert n > 0, "no CUDA devices visible"
    archs = set(torch.cuda.get_arch_list())
    for i in range(n):
        p = torch.cuda.get_device_properties(i)
        sm = f"sm_{p.major}{p.minor}"
        ok = sm in archs or f"compute_{p.major}{p.minor}" in archs
        print(f"  cuda:{i}  {p.name:<28} {sm}  {p.total_memory / GB:5.1f} GiB  kernels={'yes' if ok else 'MISSING'}")
        if not ok:
            print(f"    !! this torch build has no {sm} kernels; install a CUDA 12.8+ build")
    return list(range(n))


def check_matmul(devs: list[int]) -> None:
    header("2. bf16 matmul throughput")
    m = 8192
    for i in devs:
        a = torch.randn(m, m, device=f"cuda:{i}", dtype=torch.bfloat16)
        b = torch.randn(m, m, device=f"cuda:{i}", dtype=torch.bfloat16)
        for _ in range(3):
            a @ b
        torch.cuda.synchronize(i)
        iters = 20
        t0 = time.perf_counter()
        for _ in range(iters):
            a @ b
        torch.cuda.synchronize(i)
        dt = time.perf_counter() - t0
        tflops = 2 * m**3 * iters / dt / 1e12
        print(f"  cuda:{i}  {tflops:6.1f} TFLOPS (dense bf16, {m}^3 GEMM)")
        del a, b
        torch.cuda.empty_cache()


def check_packing(devs: list[int]) -> None:
    header("3. packed-sequence attention (flash-attn varlen vs per-sequence SDPA)")
    try:
        from flash_attn import flash_attn_varlen_func
    except Exception as e:  # noqa: BLE001
        print(f"  !! flash_attn import failed: {e!r}\n     grpo_fast packs rollouts and needs it.")
        return
    torch.manual_seed(0)
    lens = [1100, 1700, 900, 396]  # one 4096-token pack of four rollouts
    heads, dim = 16, 128  # OLMo-2-1B attention shape
    for i in devs:
        dev = f"cuda:{i}"
        q, k, v = (torch.randn(sum(lens), heads, dim, device=dev, dtype=torch.bfloat16) for _ in range(3))
        cu = torch.tensor([0, *torch.tensor(lens).cumsum(0).tolist()], device=dev, dtype=torch.int32)
        try:
            out = flash_attn_varlen_func(q, k, v, cu, cu, max(lens), max(lens), causal=True)
        except Exception as e:  # noqa: BLE001
            print(f"  cuda:{i}  !! flash-attn kernel failed on this arch: {e!r}")
            continue
        worst = 0.0
        for s, e in zip(cu[:-1].tolist(), cu[1:].tolist()):
            ref = F.scaled_dot_product_attention(
                q[s:e].transpose(0, 1).float(), k[s:e].transpose(0, 1).float(), v[s:e].transpose(0, 1).float(),
                is_causal=True,
            ).transpose(0, 1)
            worst = max(worst, (out[s:e].float() - ref).abs().max().item())
        verdict = "OK" if worst < 3e-2 else "MISMATCH (packing would leak across rollouts)"
        print(f"  cuda:{i}  max |varlen - reference| = {worst:.2e}  {verdict}")


def check_interconnect(devs: list[int]) -> None:
    header("4. GPU->GPU copy bandwidth (weight sync ~3 GB/step for 1.5B bf16 params)")
    if len(devs) < 2:
        print("  single GPU, skipped")
        return
    size = 512 * 1024 * 1024  # 1 GiB of bf16
    for src in devs:
        for dst in devs:
            if src == dst:
                continue
            x = torch.empty(size, dtype=torch.bfloat16, device=f"cuda:{src}")
            x.to(f"cuda:{dst}")
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(3):
                x.to(f"cuda:{dst}")
            torch.cuda.synchronize()
            gbps = 3 * x.numel() * 2 / (time.perf_counter() - t0) / 1e9
            p2p = torch.cuda.can_device_access_peer(src, dst)
            print(f"  cuda:{src} -> cuda:{dst}  {gbps:5.1f} GB/s  p2p={'yes' if p2p else 'no (via host)'}"
                  f"  => ~{2 * OLMO_PARAMS / gbps / 1e9:.2f} s per weight sync")
            del x
            torch.cuda.empty_cache()


def check_memory(devs: list[int]) -> None:
    header("5. memory budget (see RECIPE.md section 5)")
    w = 2 * OLMO_PARAMS / GB
    full_learner = (2 + 4 + 4 + 8) * OLMO_PARAMS / GB + w  # bf16 w, fp32 grad accum, fp32 master, Adam m+v, + ref policy
    zero2_x2 = (2 + (4 + 4 + 8) / 2) * OLMO_PARAMS / GB + w
    offload = (2 + 4) * OLMO_PARAMS / GB + w
    print(f"  learner, 1 GPU, no offload : ~{full_learner:4.1f} GiB + activations  (too tight for a 32 GB card)")
    print(f"  learner, ZeRO-2 over 2 GPUs: ~{zero2_x2:4.1f} GiB + activations per GPU")
    print(f"  learner, optimizer offload : ~{offload:4.1f} GiB + activations, +~{16 * OLMO_PARAMS / GB:.0f} GiB host RAM")
    for i in devs:
        free, total = torch.cuda.mem_get_info(i)
        print(f"  cuda:{i}  free {free / GB:5.1f} / {total / GB:5.1f} GiB")


def check_tokenizer(model: str) -> None:
    header("6. train-time vs eval-time prompt tokens")
    from transformers import AutoTokenizer

    from open_instruct.dataset_transformation import TokenizerConfig

    msgs = [{"role": "user", "content": "Question: What is 7 * 6?\nAnswer:"}]
    train_tok = TokenizerConfig(tokenizer_name_or_path=model, chat_template_name="tulu", add_bos=True).tokenizer
    eval_tok = AutoTokenizer.from_pretrained("allenai/OLMo-2-0425-1B-Instruct")
    t_ids = train_tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)
    e_ids = eval_tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)
    print(f"  train (open-instruct tulu + add_bos): {t_ids[:6]} ... len={len(t_ids)}")
    print(f"  eval  (official 1B-Instruct template): {e_ids[:6]} ... len={len(e_ids)}")
    print(f"  train text: {train_tok.decode(t_ids)!r}")
    print(f"  eval  text: {eval_tok.decode(e_ids)!r}")
    if t_ids == e_ids:
        print("  identical")
    elif t_ids[1:] == e_ids and t_ids[0] == train_tok.bos_token_id:
        print("  differ ONLY by the leading BOS (expected: Ai2 trained with --add_bos, and the 1B release")
        print("  template has no BOS). eval_ckpt.sh uses the official tokenizer for every model, so all")
        print("  checkpoints, ours and Ai2's, are scored on identical prompt bytes.")
    else:
        print("  !! templates differ beyond BOS: inspect before trusting any comparison")


def check_vllm(model: str, gpu: int, batch: int) -> None:
    header(f"7. vLLM rollout throughput on cuda:{gpu} ({model})")
    import os

    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    from vllm import LLM, SamplingParams

    llm = LLM(model=model, dtype="bfloat16", gpu_memory_utilization=0.85, max_model_len=4096)
    prompt = "<|user|>\nQuestion: Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?\nAnswer:\n<|assistant|>\n"
    sp = SamplingParams(temperature=1.0, max_tokens=512, seed=0)
    llm.generate([prompt] * 8, sp)  # warm-up
    t0 = time.perf_counter()
    outs = llm.generate([prompt] * batch, sp)
    dt = time.perf_counter() - t0
    toks = sum(len(o.outputs[0].token_ids) for o in outs)
    print(f"  {batch} samples, {toks} new tokens in {dt:.1f} s  => {toks / dt:,.0f} tok/s")
    print(f"  example: {outs[0].outputs[0].text[:200]!r}")
    print("  A step of 768 rollouts x ~300 tokens = ~230k tokens; divide by the rate above.")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tokenizer", action="store_true", help="run check 6 (downloads the tokenizer)")
    p.add_argument("--vllm", action="store_true", help="run check 7 (downloads the 1B DPO model)")
    p.add_argument("--gpu", type=int, default=0, help="GPU index for --vllm")
    p.add_argument("--batch", type=int, default=384, help="rollouts in flight for --vllm")
    p.add_argument("--model", default="allenai/OLMo-2-0425-1B-DPO")
    args = p.parse_args()

    if args.vllm:  # vLLM must own process-level CUDA init, so run it alone
        check_vllm(args.model, args.gpu, args.batch)
        return
    devs = check_inventory()
    check_matmul(devs)
    check_packing(devs)
    check_interconnect(devs)
    check_memory(devs)
    if args.tokenizer:
        check_tokenizer(args.model)


if __name__ == "__main__":
    main()
