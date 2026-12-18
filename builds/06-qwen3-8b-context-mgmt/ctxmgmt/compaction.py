"""Rule-based context compaction for arm E1 (observation masking).

E1 is the control that separates "any compaction at all" from "a learned
summary". It uses the same trigger as the summary arm (E2: the live context
passes `trigger_frac` of the budget), and the same consequence (a new context
segment starts), but the new segment is built by a fixed rule instead of by
the policy:

  * the system prompt and the task message are kept verbatim,
  * every assistant turn (the agent's reasoning, queries and tool calls) is kept,
  * every tool observation except the last `keep_last` is replaced by a stub
    that says how many tokens were removed.

So E1 vs E2 isolates *who writes the compressed state* (a rule vs the policy),
holding the trigger, the budget and the segment bookkeeping fixed. This mirrors
the observation-masking baseline in "The Complexity Trap" (Lindenbauer et al.,
2025), which matched LLM summarization on SWE agents at lower cost.

If masking alone still leaves the context above `target_frac` of the budget
(long assistant turns), the oldest assistant turns are dropped too, newest
kept, and a final stub records how many turns were removed.

The functions are pure: they take a message list in OpenAI chat format and a
token-counting function, and return a new list. FoldAgent integration:
see docs/context_management.md, section "Wiring E1 into FoldAgent".
"""

from __future__ import annotations

from typing import Callable, Sequence

Message = dict
TokenCounter = Callable[[str], int]

OBS_STUB = "[Earlier tool output removed to save context ({n} tokens). Call the tool again if you need it.]"
TURN_STUB = "[{k} earlier agent turns removed to save context.]"


def message_tokens(msg: Message, count: TokenCounter) -> int:
    """Tokens of one message's text content (tool-call arguments included)."""
    text = msg.get("content") or ""
    if isinstance(text, list):  # multi-part content
        text = "".join(p.get("text", "") for p in text if isinstance(p, dict))
    for call in msg.get("tool_calls") or []:
        fn = call.get("function", {})
        text += fn.get("name", "") + (fn.get("arguments") or "")
    return count(text)


def live_tokens(messages: Sequence[Message], count: TokenCounter) -> int:
    return sum(message_tokens(m, count) for m in messages)


def should_compact(live: int, budget: int, trigger_frac: float = 0.95) -> bool:
    """Same trigger as FoldAgent's summary path: growth past trigger_frac of the budget."""
    return live > trigger_frac * budget


def _n_head(messages: Sequence[Message]) -> int:
    """Number of leading messages that form the fixed head: system prompt(s) + the task."""
    n = 0
    while n < len(messages) and messages[n].get("role") == "system":
        n += 1
    if n < len(messages) and messages[n].get("role") == "user":
        n += 1
    return n


def is_stub(msg: Message) -> bool:
    text = msg.get("content") or ""
    return isinstance(text, str) and (text.startswith(OBS_STUB.split("(")[0]) or text.endswith("turns removed to save context.]"))


def mask_observations(
    messages: Sequence[Message],
    count: TokenCounter,
    keep_last: int = 2,
    budget: int | None = None,
    target_frac: float = 0.5,
) -> list[Message]:
    """Return the message list a new segment starts from under E1.

    keep_last:   most recent tool observations kept verbatim.
    budget:      if given, also drop the oldest assistant turns until the result
                 is at most target_frac * budget tokens (head is never dropped).
    """
    if keep_last < 0:
        raise ValueError("keep_last must be >= 0")
    msgs = [dict(m) for m in messages]
    head = _n_head(msgs)
    obs_idx = [i for i, m in enumerate(msgs) if i >= head and m.get("role") == "tool"]
    to_mask = obs_idx[: max(len(obs_idx) - keep_last, 0)]
    for i in to_mask:
        n = message_tokens(msgs[i], count)
        msgs[i]["content"] = OBS_STUB.format(n=n)

    if budget is None:
        return msgs

    target = target_frac * budget
    body = msgs[head:]
    dropped = 0
    # Drop whole turns from the oldest end: an assistant message plus the tool
    # messages that answer it, so tool-call ids stay paired.
    while body and live_tokens(msgs[:head] + body, count) > target:
        j = 1
        while j < len(body) and body[j].get("role") == "tool":
            j += 1
        if j >= len(body):  # never drop the last turn
            break
        body = body[j:]
        dropped += 1
    if dropped:
        body = [{"role": "user", "content": TURN_STUB.format(k=dropped)}] + body
    return msgs[:head] + body


def compaction_stats(before: Sequence[Message], after: Sequence[Message], count: TokenCounter) -> dict:
    b, a = live_tokens(before, count), live_tokens(after, count)
    return {
        "tokens_before": b,
        "tokens_after": a,
        "ratio": a / b if b else 1.0,
        "stubs": sum(1 for m in after if is_stub(m)),
    }
