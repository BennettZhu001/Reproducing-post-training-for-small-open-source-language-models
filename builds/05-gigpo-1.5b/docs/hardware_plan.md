# Hardware plan: GiGPO at 1.5B on 2× RTX 5090 + 1× RTX 4090 (48 GB)

The paper trains 1.5B on 2×H100 (80 GB, NVLink). This page works out how the same math fits on Ben's cards,
what each GPU does, and how long it should take. Memory figures are derived from the model shape. Times are
**estimates with stated assumptions**: measure s/iteration in the first 3 iterations
(`eval/parse_metrics.py RUN_DIR --env alfworld --total 150` prints an ETA) and re-plan from that.

## 1. Who does what

| Device | Job in Week 3 | Why |
|---|---|---|
| 2× RTX 5090 (32 GB each, sm_120) | ALFWorld GiGPO, then ALFWorld GRPO; later search QA training | ALFWorld is the most expensive env (up to 50 steps per episode), and the pair has the most compute |
| 1× RTX 4090 (48 GB, sm_89) | WebShop GiGPO, then WebShop GRPO; later the search retriever | 48 GB holds the whole fp32 optimizer state on one card with no FSDP traffic; later it holds the 32 GB fp16 wiki index |
| Mac Studio M5 Ultra (256 GB) | not in the training loop | verl and vLLM are CUDA-only here. It can host the search index on CPU (61 GB fp32) if the 4090 is busy, and it is fine for analysis |

**Never mix the 4090 and the 5090s in one job.** FSDP shards equally, so the job is capped by the 32 GB cards.
The cards have different architectures, and GeForce cards have no peer-to-peer path, so all traffic goes through host memory.

## 2. Software stack and Blackwell

The RTX 5090 is compute capability 12.0 and needs CUDA 12.8 kernels. The stack in `setup/` is chosen for that:

| Piece | Version | sm_120 status |
|---|---|---|
| NVIDIA driver | ≥ 570 | required by CUDA 12.8 and by RTX 50xx |
| torch | 2.8.0 from the **cu128** index | cu128 builds include sm_120 |
| vLLM | 0.11.0 (newest verl-agent allows) | built with CUDA 12.8, with 12.0 in its arch list (checked in vLLM's CMakeLists at v0.11.0). Its V1 engine has the XFORMERS backend that verl-agent's scripts select |
| flash-attn | 2.8.3 release wheel | the v2.8.3 wheels are built with CUDA 12.9.1 for `80;90;100;120` (checked in its `setup.py` and `publish.yml`). Source builds for sm_120 have been reported to segfault in nvcc, so the wheel is preferred |
| faiss-gpu (retriever only) | 1.8.0 | no sm_120, hence the retriever goes on the 4090 |

The 4090 (sm_89) runs the same wheels. `setup/check_stack.py` runs a real matmul, flash-attn forward+backward
and xformers attention on every GPU, and with `--vllm` a vLLM generation. A wheel without kernels for a card
installs cleanly and fails only at the first kernel launch, so this check matters.

## 3. Memory budget (Qwen2.5-1.5B-Instruct)

Model shape: N = 1.54B parameters (tied embeddings), 28 layers, hidden 1536, 12 query heads and **2 KV heads** of
dim 128, vocabulary 151,936.

| Item | Formula | Size |
|---|---|---|
| bf16 weights (vLLM, reference model) | 2 B × N | 3.1 GB |
| fp32 master params + fp32 grads + Adam m, v | (4 + 4 + 8) B × N | 24.7 GB |
| KV cache per token | 2 (K,V) × 28 layers × 2 heads × 128 × 2 B | **28 KB** (GQA keeps it small) |
| Logits per micro-batch of T tokens | T × 151,936 × 2 B | 3.1 GB at T = 10,240 |
| Checkpointed activations | T × 1536 × 2 B × 28 layers | 0.9 GB at T = 10,240 |

verl colocates training and rollout on the same GPUs and switches between two phases. At the end of each rollout
call, vLLM goes to sleep (`sleep(level=1)` in `fsdp_vllm.py`): its weights move to CPU and its KV cache is
freed. The two phases therefore never stack.

**2× RTX 5090, per GPU (`profiles/2x5090.sh`)**

| Phase | What is resident | GB |
|---|---|---|
| Rollout | FSDP shard of params + Adam (grads freed): (4 + 8) B × N / 2 | 9.3 |
| | vLLM pool at `gpu_memory_utilization=0.45` | 14.4 (3.1 weights + ~1 runtime + ~10 KV) |
| | CUDA/NCCL contexts | ~1.5 |
| | **total** | **~25 of 32** |
| Update | FSDP shard of params + grads + Adam: 16 B × N / 2 | 12.3 |
| | logits + softmax/entropy temporaries at T = 10,240 (dynamic batch cap) | ~9 |
| | activations, recompute, FSDP gather buffers, contexts | ~3 |
| | **total** | **~24 of 32** |

KV need, worst case (every sequence at max length): ALFWorld 64 sequences per GPU × 2,560 tokens × 28 KB = 4.7 GB.
WebShop 64 × 4,608 × 28 KB = 8.5 GB. Both fit the ~10 GB pool. If they don't, vLLM queues requests instead of failing.

**1× RTX 4090 48 GB (`profiles/1x4090.sh`)**: rollout 18.5 (params + Adam) + 19.2 (vLLM at 0.40) + 1 ≈ 39 GB.
Update: 24.7 + ~11 (logits at T = 12,288) + ~2 ≈ 38 GB.

Rollout uses **TP = 1**: two independent vLLM replicas on the 5090s, each serving half the environments. With
TP = 2, every layer of every decode step would do two all-reduces across PCIe through host memory, for a model
that already fits on one card.

The training micro-batch uses `use_dynamic_bsz` with a per-GPU **token** cap instead of upstream's fixed 32 rows
per GPU. On an 80 GB H100, 32 rows of up to 2,560 tokens fit, but on 32 GB they do not. The mini-batch (256 rows
for ALFWorld, 64 for WebShop) and therefore the number of optimizer steps are unchanged. Only the gradient
accumulation split changes, which affects the loss only through how token-means are weighted across micro-batches.

## 4. How long a run takes

Assumptions (all approximate): ALFWorld averages about 3,500 rows per iteration over training (6,400 early, when
failures run 50 steps, and about 2,400 late) at about 1,000 tokens per row. WebShop averages about 1,000 rows at
about 2,000 tokens. Training cost is 12 N FLOPs per token: 8 N for forward + backward with recompute, 2 N for old
log-probs and 2 N for reference log-probs. Model FLOPs utilization is 35%. Dense BF16 peaks are taken as about
989 TFLOPS (H100 SXM), 210 (5090) and 165 (4090). Decode is bandwidth-bound: 3.35, 1.79 and 1.01 TB/s.

| | 2×H100 (paper) | 2×5090 | 1×4090 |
|---|---|---|---|
| ALFWorld update (6.5e16 FLOP) | ~95 s | ~440 s | ~1,130 s |
| ALFWorld rollout (50 turns early: prefill + decode + weight sync + env) | ~150 s | ~200 s | ~350 s |
| **ALFWorld s/iteration, raw estimate** | ~250 s (**paper measured 363 s**) | ~640 s | ~1,480 s |
| calibrated ×1.45 to match the paper's measurement | 363 s | **~15 min** | **~36 min** |
| ALFWorld, 150 iterations | ~15 h | **~1.6 days** | ~3.7 days |
| WebShop, 150 iterations (calibrated) | | ~0.9 days | **~2.1 days** |

The 2×5090 update also pays FSDP traffic over PCIe without peer-to-peer. Each micro-batch all-gathers bf16
params twice and reduce-scatters fp32 grads, about 6 GB per GPU, or about 0.3 s at about 20 GB/s. That comes
to about 50 to 70 s per iteration, partly overlapped and inside the ×1.45.

So the four core runs fit in Week 3 only if they run **in parallel on both machines**: about 3.2 days on the
5090 pair (ALFWorld GiGPO and GRPO) and about 4.2 days on the 4090 (WebShop GiGPO and GRPO). If the measured
iteration time is more than 1.5× these estimates, cut the GRPO baselines to 100 iterations and compare curves
at matched iterations. The paper's own GRPO curve is in the public W&B report.

## 5. CPU, RAM and two jobs on one box

- **Env actors.** ALFWorld and WebShop create one Ray actor per environment: 16×8 for training plus 128 for
  validation, so **256 processes**. Upstream reserves 0.1 CPU each (25.6 CPUs), which a desktop cannot give, and
  Ray would then wait forever for the remaining actors. `run.sh` caps the share at 80% of the CPU budget minus the GPU workers.
- **RAM.** The per-actor footprint is not documented upstream. Measure it during the smoke test with
  `scripts/ram_per_env_worker.sh`, which projects it to 256 actors. vLLM sleep also pins about 3 GB of CPU memory per
  GPU, the reference model is CPU-offloaded (3 GB), and Ray's object store takes 30% of RAM by default.
- **Two jobs at once** (ALFWorld on the 5090s and WebShop on the 4090): `run.sh` exports `RAY_ADDRESS=local`, so
  each job starts its own Ray instance. Each job also gets its own `CUDA_VISIBLE_DEVICES` through the profile.
  Split the CPUs explicitly, e.g. `RAY_NUM_CPUS=20` and `RAY_NUM_CPUS=12` on a 32-thread machine.

## 6. Search QA retriever

The flat e5 index has 21M passages × 768 dims: 61 GB in fp32 and 32 GB in fp16. upstream shards it in fp16
across 8 GPUs at about 6 GB each. Here it goes **whole onto the 4090** (32 GB + encoder, inside 48 GB) with
`scripts/start_retriever.sh`. The server answers one query per request, and each answer scans the full index, so
the bandwidth floor is about 32 GB / 1 TB/s ≈ 30 ms per query. An iteration with 640 trajectories × about 2.5
searches therefore spends about 50 s on retrieval. The CPU fallback (`RETRIEVER_DEVICE=cpu`) needs 61 GB of RAM and is
several times slower per query. The Mac Studio, with 256 GB and high memory bandwidth, is the better CPU host if it
is on the same network (`SEARCH_URL=http://<mac>:8000/retrieve`).

## 7. Disk

| Item | Size |
|---|---|
| 3 conda envs | ~30 GB |
| ALFWorld games | ~2 GB |
| WebShop products + 4 Lucene indexes | ~15 GB |
| wiki e5 index + corpus (search only) | ~80 GB, plus ~61 GB of parts while concatenating |
| FSDP checkpoint (fp32 params + Adam) | 18.5 GB each; `max_actor_ckpt_to_keep=2` gives 37 GB per run |
| Merged HF model (`scripts/model_merger.py` in verl-agent) | 3.1 GB |

Plan at least 400 GB free. After a run, merge the final checkpoint to HF format and delete the FSDP folders.

## 8. Failure modes and the first fix to try

| Symptom | First fix |
|---|---|
| `CUDA error: no kernel image is available` on a 5090 | a wheel without sm_120; re-run `setup/check_stack.py` to find which; rebuild flash-attn from source with `FLASH_ATTN_CUDA_ARCHS=120` |
| vLLM: free memory is less than desired utilization | lower `actor_rollout_ref.rollout.gpu_memory_utilization` by 0.05 |
| vLLM refuses the XFORMERS backend | `VLLM_ATTENTION_BACKEND= scripts/run.sh ...` (empty lets vLLM choose) |
| OOM in update_actor | lower `actor_rollout_ref.actor.ppo_max_token_len_per_gpu` (keep it ≥ max prompt + max response) |
| run sits at 0% with Ray actors pending | `RAY_NUM_CPUS` too small or another job holds the CPUs |
| NCCL hang at the first all-gather | `NCCL_P2P_DISABLE=1` is already set; also try `NCCL_SHM_DISABLE=1` to confirm it is the shared-memory path |
| host OOM killer during validation | 256 env actors × RSS is too much. Set `data.val_batch_size=64`: the 128 ALFWorld val episodes then run as 2 batches of 64, which creates 64 fewer actors at the same eval noise |
