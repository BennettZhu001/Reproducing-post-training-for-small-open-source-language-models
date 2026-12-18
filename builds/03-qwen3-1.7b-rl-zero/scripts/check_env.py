"""Check the machine before the first run: GPUs, kernels, library versions, host RAM.

Prints one line per check and exits non-zero if a required check fails.
    python scripts/check_env.py
"""

from __future__ import annotations

import os
import sys
from importlib.metadata import PackageNotFoundError, version

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")  # same GPU numbering as nvidia-smi

EXPECTED = {"verl": "0.10.0", "vllm": "0.34.0", "transformers": "5.18.0", "math-verify": "0.9.0"}
failures: list[str] = []


def report(ok: bool, msg: str, required: bool = True) -> None:
    print(f"[{'ok' if ok else ('FAIL' if required else 'warn')}] {msg}")
    if required and not ok:
        failures.append(msg)


def main() -> None:
    import torch

    report(torch.cuda.is_available(), f"torch {torch.__version__}, CUDA {torch.version.cuda}")
    arch_list = torch.cuda.get_arch_list()
    for i in range(torch.cuda.device_count()):
        name = torch.cuda.get_device_name(i)
        major, minor = torch.cuda.get_device_capability(i)
        mem = torch.cuda.get_device_properties(i).total_memory / 2**30
        supported = f"sm_{major}{minor}" in arch_list or f"compute_{major}{minor}" in arch_list
        report(supported, f"GPU {i}: {name}, sm_{major}{minor}, {mem:.1f} GiB (torch built for {','.join(arch_list)})")
        x = torch.randn(1024, 1024, device=f"cuda:{i}", dtype=torch.bfloat16)
        report(bool(torch.isfinite(x @ x).all()), f"GPU {i}: bf16 matmul")
    if torch.cuda.device_count() >= 2:
        p2p = torch.cuda.can_device_access_peer(0, 1)
        report(True, f"GPU 0 <-> 1 peer access: {p2p} (False is normal on GeForce; train.sh sets NCCL_P2P_DISABLE=1)")

    for dist, want in EXPECTED.items():
        try:
            have = version(dist)
            report(have == want, f"{dist} {have} (want {want})", required=(dist == "verl"))
        except PackageNotFoundError:
            report(False, f"{dist} not installed")

    try:
        from flash_attn import flash_attn_func

        q = torch.randn(1, 128, 8, 128, device="cuda:0", dtype=torch.bfloat16)
        flash_attn_func(q, q, q, causal=True)
        report(True, "flash-attn kernel runs on GPU 0")
    except Exception as e:  # ImportError or "no kernel image is available"
        report(False, f"flash-attn unusable ({type(e).__name__}: {e}); use the sdpa fallback in README", required=False)

    ram_gib = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    report(
        ram_gib >= 64,
        f"host RAM {ram_gib:.0f} GiB (param+optimizer offload parks ~28 GiB of fp32 state in RAM; want >= 64)",
        required=False,
    )

    print("\nall required checks passed" if not failures else f"\n{len(failures)} required check(s) failed")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
