"""Batch sampling with vLLM, for the untrained model and for trained adapters."""

from .prompt import messages

# Prompt is about 700 tokens; answers get the rest.
MAX_ANSWER_TOKENS = 1536
MAX_MODEL_LEN = 2432


def load_engine(model, lora_rank=None, memory=0.85):
    from vllm import LLM

    lora = {"enable_lora": True, "max_lora_rank": lora_rank} if lora_rank else {}
    return LLM(model=model, dtype="bfloat16", max_model_len=MAX_MODEL_LEN,
               gpu_memory_utilization=memory, seed=0, **lora)


def sample(engine, puzzles, seed, adapter=None, max_tokens=MAX_ANSWER_TOKENS):
    """One answer per puzzle, at temperature 1 as in training.

    `adapter` is a (number, folder) pair; vLLM caches adapters by the number.
    """
    from vllm import SamplingParams

    # Every knob is explicit: Qwen ships its own defaults (top_k 20, repetition
    # penalty) and they would make this a different policy from the trained one.
    params = [
        SamplingParams(temperature=1.0, top_p=1.0, top_k=0, min_p=0.0, repetition_penalty=1.0,
                       max_tokens=max_tokens, seed=seed * 1_000_000 + i)
        for i in range(len(puzzles))
    ]
    lora = None
    if adapter is not None:
        from vllm.lora.request import LoRARequest

        number, folder = adapter
        lora = LoRARequest(f"adapter-{number}", number, str(folder))
    prompts = [messages(p["numbers"], p["target"]) for p in puzzles]
    outputs = engine.chat(prompts, params, lora_request=lora, use_tqdm=False)
    return [output.outputs[0].text for output in outputs]
