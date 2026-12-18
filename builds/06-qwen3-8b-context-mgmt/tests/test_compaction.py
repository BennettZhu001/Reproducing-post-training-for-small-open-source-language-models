from ctxmgmt.compaction import compaction_stats, is_stub, live_tokens, mask_observations, should_compact

count = lambda s: len(s.split())  # noqa: E731  one token per word


def convo(n_turns=4, obs_words=100):
    msgs = [{"role": "system", "content": "you are an agent"}, {"role": "user", "content": "find the answer"}]
    for i in range(n_turns):
        msgs.append({"role": "assistant", "content": f"thinking {i}",
                     "tool_calls": [{"id": f"c{i}", "function": {"name": "search", "arguments": f'{{"q": "q{i}"}}'}}]})
        msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": " ".join(["w"] * obs_words)})
    return msgs


def test_trigger_matches_foldagent_summary_rule():
    assert not should_compact(950, 1000)
    assert should_compact(951, 1000)


def test_masks_all_but_last_k_observations_and_keeps_agent_turns():
    msgs = convo()
    out = mask_observations(msgs, count, keep_last=2)
    tools = [m for m in out if m["role"] == "tool"]
    assert [is_stub(m) for m in tools] == [True, True, False, False]
    assert "100 tokens" in tools[0]["content"]
    assert [m for m in out if m["role"] == "assistant"] == [m for m in msgs if m["role"] == "assistant"]
    assert out[:2] == msgs[:2]
    assert msgs[2 * 1 + 1]["content"].startswith("w")  # input not mutated


def test_keep_last_zero_masks_everything_and_budget_drops_oldest_turns():
    msgs = convo(n_turns=6, obs_words=50)
    out = mask_observations(msgs, count, keep_last=6, budget=200, target_frac=0.5)
    assert live_tokens(out, count) <= 100 + 60  # within target plus the one protected last turn
    assert any(m["role"] == "user" and "turns removed" in m["content"] for m in out)
    # tool messages stay paired with the assistant call that produced them
    ids = {c["id"] for m in out if m["role"] == "assistant" for c in m.get("tool_calls", [])}
    assert all(m["tool_call_id"] in ids for m in out if m["role"] == "tool")


def test_stats():
    msgs = convo()
    st = compaction_stats(msgs, mask_observations(msgs, count, keep_last=1), count)
    assert st["tokens_after"] < st["tokens_before"] and st["stubs"] == 3
