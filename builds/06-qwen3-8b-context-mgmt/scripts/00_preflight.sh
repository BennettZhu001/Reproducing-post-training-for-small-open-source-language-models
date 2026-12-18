#!/usr/bin/env bash
# Day 0 checks on the GPU box. Fails loudly on anything that would waste a night.
source "$(dirname "$0")/common.sh"
ok() { echo "  ok   $*"; }; bad() { echo "  FAIL $*"; FAILED=1; }; FAILED=0

echo "== GPUs and stack"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader || bad "nvidia-smi"
python - <<'PY' || FAILED=1
import torch, importlib
print(f"  torch {torch.__version__}, CUDA {torch.version.cuda}")
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"  cuda:{i} {p.name} sm_{p.major}{p.minor} {p.total_memory/2**30:.1f} GiB")
    torch.ones(1, device=f"cuda:{i}")  # fails here if the wheel lacks sm_120 kernels
arch = torch.cuda.get_arch_list()
print("  arch list:", arch)
assert any(a.startswith("sm_12") for a in arch), "this torch build has no Blackwell (sm_120) kernels"
for mod in ("vllm", "verl", "peft", "transformers", "flash_attn"):
    try:
        m = importlib.import_module(mod); print(f"  {mod} {getattr(m, '__version__', '?')}")
    except Exception as e:
        print(f"  {mod} MISSING ({e})")
PY

echo "== FoldAgent at $FOLDAGENT_DIR"
[[ -d "$FOLDAGENT_DIR" ]] || die "clone it first: scripts/01_setup_foldagent.sh"
git -C "$FOLDAGENT_DIR" rev-parse HEAD
# Keys our configs rely on. A missing key means Hydra will reject the override or,
# worse, the plugin will silently ignore it.
check_key() { grep -rqs -- "$1" "$FOLDAGENT_DIR/$2" && ok "$1 in $2" || bad "$1 not found in $2"; }
check_key "process_reward" agents/fold_agent.py
check_key "enable_summary" agents/fold_agent.py
check_key "max_session" agents/fold_agent.py
check_key "foldgrpo" verl/trainer
check_key "lora_rank" verl/trainer/config
check_key "use_fused_kernels" verl/trainer/config
check_key "model_dtype" verl
check_key "layered_summon" verl
echo "  (if model_dtype is missing, drop it from configs/train_home_lora.yaml and expect +7.6 GiB/GPU;"
echo "   python -m ctxmgmt.arms check e0_react shows whether that still fits)"
# Prompt truncation: a branch's prompt is the main history. If the agent loop truncates
# prompts longer than prompt_length, folded runs would silently lose context.
grep -rn "prompt_length" "$FOLDAGENT_DIR/verl/experimental/agent_loop/" | grep -iE "trunc|\[-|\[:" | head -5 \
  && echo "  ^ review: how are prompts longer than prompt_length handled?"

echo "== Services"
curl -fsS "$LOCAL_SEARCH_URL/health" >/dev/null && ok "retriever $LOCAL_SEARCH_URL" || bad "retriever $LOCAL_SEARCH_URL (scripts/10_serve_retriever_mac.sh)"
curl -fsS -X POST "$LOCAL_SEARCH_URL/search" -H 'Content-Type: application/json' \
  -d '{"query":"first person to climb Everest without oxygen","k":3}' | python -c 'import json,sys; r=json.load(sys.stdin)["results"]; print("  top hit:", r[0]["docid"], r[0]["text"][:80].replace("\n"," "))' || bad "search query"
curl -fsS "$OPENAI_BASE_URL/models" >/dev/null && ok "router $OPENAI_BASE_URL" || bad "router $OPENAI_BASE_URL (scripts/11_serve_judge.sh)"
curl -fsS "$OPENAI_BASE_URL/chat/completions" -H 'Content-Type: application/json' \
  -d '{"model":"gpt-4o-mini","messages":[{"role":"user","content":"Reply with the single word: yes"}],"max_tokens":8}' \
  | python -c 'import json,sys; print("  judge says:", json.load(sys.stdin)["choices"][0]["message"]["content"])' || bad "judge call"

echo "== Memory budget for the configured run"
python -m ctxmgmt.arms check e0_react | tail -3
free -g | head -2
[[ $FAILED == 0 ]] && echo "preflight passed" || die "preflight failed"
