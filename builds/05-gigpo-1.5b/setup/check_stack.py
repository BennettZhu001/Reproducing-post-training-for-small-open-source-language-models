"""Check that the installed stack actually runs on every visible GPU, and that the envs load.

    python setup/check_stack.py --envs alfworld[,webshop] [--vllm]

A wheel can install fine and still lack kernels for a GPU (sm_120 on the 5090 is the usual suspect),
so this runs a real bf16 matmul, flash-attn forward+backward and an xformers attention call on each
GPU. --vllm also generates a few tokens with Qwen2.5-0.5B-Instruct on each GPU (downloads ~1 GB).
"""
import argparse
import importlib
import os
import subprocess
import sys

ok = True


def report(name, fn):
    global ok
    try:
        msg = fn()
        print(f"  [ok]   {name}{': ' + msg if msg else ''}")
    except Exception as e:  # noqa: BLE001 - we want every failure listed
        ok = False
        print(f"  [FAIL] {name}: {type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}")


def versions():
    import torch
    out = [f"python {sys.version.split()[0]}", f"torch {torch.__version__} (cuda {torch.version.cuda})"]
    for mod in ("vllm", "flash_attn", "xformers", "transformers", "ray", "verl"):
        try:
            out.append(f"{mod} {importlib.import_module(mod).__version__}")
        except Exception:  # noqa: BLE001
            out.append(f"{mod} MISSING")
    return ", ".join(out)


def gpu_checks(i):
    import torch
    dev = torch.device("cuda", i)
    name = torch.cuda.get_device_name(i)
    cap = torch.cuda.get_device_capability(i)
    print(f"GPU {i}: {name}, sm_{cap[0]}{cap[1]}, {torch.cuda.get_device_properties(i).total_memory / 2**30:.0f} GB")

    def matmul():
        a = torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16)
        torch.cuda.synchronize(dev)
        return f"{(a @ a).float().abs().mean().item():.1f}"

    def flash():
        from flash_attn import flash_attn_func
        q, k, v = (torch.randn(2, 256, 12, 128, device=dev, dtype=torch.bfloat16, requires_grad=True) for _ in range(3))
        out = flash_attn_func(q, k, v, causal=True)
        out.sum().backward()
        ref = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True).transpose(1, 2)
        err = (out - ref).abs().max().item()
        assert err < 2e-2, f"flash-attn disagrees with SDPA by {err}"
        return f"max |flash - sdpa| = {err:.1e}, backward ok"

    def xformers():
        import xformers.ops as xops
        q = torch.randn(1, 128, 12, 128, device=dev, dtype=torch.bfloat16)
        xops.memory_efficient_attention(q, q, q)
        return "memory_efficient_attention ok (vLLM XFORMERS backend)"

    report("bf16 matmul", matmul)
    report("flash-attn fwd/bwd", flash)
    report("xformers", xformers)


def vllm_check(i):
    def run():
        code = ("from vllm import LLM, SamplingParams;"
                "llm = LLM('Qwen/Qwen2.5-0.5B-Instruct', gpu_memory_utilization=0.3, max_model_len=1024, enforce_eager=True);"
                "print(repr(llm.generate(['The capital of France is'], SamplingParams(max_tokens=8, temperature=0))[0].outputs[0].text))")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(i), VLLM_ATTENTION_BACKEND=os.environ.get("VLLM_ATTENTION_BACKEND", "XFORMERS"))
        r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=900)
        if r.returncode:
            raise RuntimeError(r.stderr.strip().splitlines()[-1] if r.stderr.strip() else "vLLM failed")
        return r.stdout.strip().splitlines()[-1]
    report(f"vLLM generate on GPU {i}", run)


def env_checks(envs):
    if "alfworld" in envs:
        def alf():
            import alfworld  # noqa: F401
            data = os.path.expanduser(os.environ.get("ALFWORLD_DATA", "~/.cache/alfworld"))
            assert os.path.isdir(os.path.join(data, "json_2.1.1", "valid_seen")), f"no games under {data} (alfworld-download -f)"
            return f"games in {data}"
        report("ALFWorld", alf)
    if "webshop" in envs:
        def web():
            vdir = os.environ.get("VERL_AGENT_DIR", os.path.expanduser("~/work/verl-agent"))
            ws = os.path.join(vdir, "agent_system/environments/env_package/webshop/webshop")
            sys.path.insert(0, ws)
            import web_agent_site.envs  # noqa: F401
            for f in ("data/items_shuffle_1000.json", "data/items_shuffle.json", "search_engine/indexes"):
                assert os.path.exists(os.path.join(ws, f)), f"missing {f}"
            return "imports, product files and full index present"
        report("WebShop", web)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", default="")
    ap.add_argument("--vllm", action="store_true")
    args = ap.parse_args()
    report("versions", versions)
    import torch
    if not torch.cuda.is_available():
        print("  [FAIL] torch.cuda.is_available() is False")
        sys.exit(1)
    for i in range(torch.cuda.device_count()):
        gpu_checks(i)
        if args.vllm:
            vllm_check(i)
    env_checks(set(filter(None, args.envs.split(","))))
    print("ALL OK" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
