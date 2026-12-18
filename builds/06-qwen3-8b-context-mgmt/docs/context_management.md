# Context management at 8B: five arms, one ingredient apart

## The question

At a fixed 16k-token context budget, how much of a Qwen3-8B search agent's BrowseComp-Plus
accuracy comes from each ingredient of context management, before and after LoRA RL?

The roadmap phrased Week 4 as "full history vs summarize vs fold". Those three differ in
several things at once (whether anything is compressed, who writes the compressed state, who
decides when, and the reward). The five arms below separate them, so every comparison changes
one ingredient. This ladder is also the skeleton of Paper 3 (learned context management).

## Task, tools and reward (all from FoldAgent, unchanged)

- **Data.** BrowseComp-Plus: 830 questions over a fixed corpus of 100,195 web documents, so
  every run is offline and repeatable. FoldAgent's split is 680 train / 150 test, the same
  split the FoldGRPO and ACM papers report on; the test set has easy, medium and hard thirds.
- **Tools** (`envs/local_search.py`): `search(query)` returns about 10 hits, the first 512 words
  of each (128 for pages already seen); `open_page(docid)` returns the first 4,096 words;
  `finish(answer, explanation, confidence)`. `must_search=True` blanks any answer given before
  the first search, which blocks the "answer from memory" shortcut.
- **Retriever.** Qwen3-Embedding-8B over the corpus (our `ctxmgmt/search_server.py` on the Mac,
  same API and query prompt as FoldAgent's server).
- **Reward.** 1 if correct, else 0: normalized exact match first, then an LLM judge
  (`gpt-4o-mini` alias), and a second judge (`gpt-4.1` alias) when a fuzzy match and the first
  judge disagree. Our router sends every alias to one local judge (see "Judge").

Reference points, to calibrate expectations:

| system | context | BrowseComp-Plus accuracy | source |
|---|---|---:|---|
| Qwen3-32B, ReAct, Qwen3-Embedding-8B | native | 10.4% (0.94 searches per question) | BrowseComp-Plus paper |
| Seed-OSS-36B, ReAct | 32k | 28.6% | Context-Folding paper |
| Seed-OSS-36B, fold + FoldGRPO | 32k x 10 | 62.0% | Context-Folding paper |
| Seed-OSS-36B, summary + GRPO | 32k x 10 | 52.7% | Context-Folding paper |
| Qwen3.5-9B, ReAct | 128k cap | 57.0% | ACM paper |

Qwen3-8B zero-shot at 16k will likely land in single digits to low teens. Most training
questions will then be all-zero groups, which carry no GRPO signal. That is what the Day 1
pass-rate gate is for (`ctxmgmt/passrate.py`, `scripts/21_passrate_gate.sh`).

## The budget

Every model call sees at most **B = prompt_length + response_length = 6,144 + 10,240 = 16,384
tokens**. That is also verl's maximum sequence length per training segment, which is what GPU
memory depends on (docs/memory_budget.md). FoldAgent starts a summary when a session grows past
0.95 x response_length, and the fold "flat" penalty starts at 0.5 x response_length.

## The five arms

| arm | when the context fills | who decides when | what the next segment keeps | reward | FoldAgent settings |
|---|---|---|---|---|---|
| E0 ReAct | the rollout ends; an unanswered question scores 0 | nobody | everything, until the cap | outcome | `search`, max_session 1 |
| E1 observation masking | new session at 0.95 x R | fixed trigger | task, every agent turn, last 2 tool outputs; older outputs become one-line stubs | outcome | `search` + summary path with the E1 hook |
| E2 summary (SUPO-style) | new session at 0.95 x R | fixed trigger | task + a summary the policy writes | outcome; summary tokens are trained | `search`, `enable_summary` |
| E3 fold | the agent calls `branch` / `return` whenever it likes | the agent | main thread + the branch's return message | outcome | `search_branch` |
| E4 fold + FoldGRPO | as E3 | the agent | as E3 | outcome + process rewards | `search_branch`, `process_reward=[flat,scope]` |

E1 to E4 share `max_session: 10`, so the session cap is never the difference.

| comparison | the one ingredient it isolates |
|---|---|
| E0 vs E1 | does any compaction help at all? |
| E1 vs E2 | does a learned summary beat a fixed rule, with the same trigger and bookkeeping? |
| E2 vs E3 | does letting the agent choose its own boundaries (sub-tasks with structured returns) beat a token trigger? |
| E3 vs E4 | do the process rewards add anything over the outcome reward? |
| zero-shot vs trained, per arm | how much comes from the scaffold, and how much from what RL learns inside it? |

E2 vs E3 still differs in the prompt (the fold arm sees `branch` and `return` tools), which is
inherent to folding; say so when reporting it.

## How training handles edited contexts

When an arm edits the context, the policy never saw the trajectory as one sequence, so it must
not be trained as one. A rollout `i` becomes segments `s_1 ... s_K`. Segment `k` is one row in
the batch: its prompt is exactly the context the policy saw in that session (task + summary,
task + stubs, or main history + branch instruction) and its response is what the policy wrote
in that session, with tool outputs masked out of the loss.

**Advantage.** For the G = 8 rollouts of one question with outcome rewards R_1..R_G,

    A_i = (R_i - mean(R)) / std(R)

and every token of every segment of rollout i gets A_i. SUPO compared this with normalizing per
segment and found sharing better: the summary written in segment 1 should be credited with the
answer found in segment 3.

**Loss.** The usual clipped PPO objective (clip 0.2 low, 0.28 high, no KL), with each segment's
importance ratio computed under its own context, averaged over all response tokens in the batch.
A rollout with more segments contributes more tokens, so it weighs more: the length bias Dr. GRPO
discusses. All arms use the same estimator (`foldgrpo` with `process_reward=none` is exactly
this), so the bias is held constant; log segments per rollout to see it.

**FoldGRPO process term (E4 only).** The token-level advantage becomes

    A_i,t = (clip(R_i + Q_i,t, 0, 1) - mean(R)) / std(R)

with Q = -1 on main-thread tokens once the main thread passes 0.5 x response_length (except
turns that open a branch), +-0.2 on a branch's tokens from the scope judge, and -1 on a failed
tool call.

## Metrics

- **Primary:** accuracy on the 150 test questions, overall and per third. Evaluate each
  question 3 times with Qwen3's default sampling and average per question.
- **Context:** peak and mean live tokens per call, sessions or branches per question, tokens
  generated per question, search calls per question.
- **Cost:** wall-clock per training step and rollout tokens per second (docs/memory_budget.md
  explains why less live context also means faster decoding).
- **Reward hacking signals:** branches that return nothing useful (scope judge), summaries that
  only restate the question, searches per question collapsing, and judge disagreement on the audit.

`eval_bc.py` saves only scores. For the context metrics, add the main thread's token count,
`num_turns` and `num_branches` to each item of its `results` list (see the hook below).

## Statistics and what Week 4 can detect

All arms answer the same 150 questions, so compare them pairwise (`ctxmgmt/analysis.py`:
paired bootstrap over questions and an exact McNemar test). If two arms disagree on a fraction
d of questions, the standard error of their accuracy difference is about sqrt(d / 150). At
d = 0.15 that is 3.2 points, so one training seed per arm detects gaps of about 9 points with
80% power.

At 36B, compaction vs none was worth 10 to 25 points (large: detectable), while fold vs summary
was about 4 points with plain GRPO (not detectable with one seed). So read E0 vs E1/E2/E3 as
results and E2 vs E3 as a direction. Paper 3 needs 3 training seeds and a larger test pool.

## Judge

Training: one local model for every alias, Qwen3-30B-A3B-Instruct-2507 at 8 bits on the Mac
(3B active parameters, so it keeps up with E4's per-branch scope calls; non-thinking, so
nothing to strip). The router logs every judged pair to `runs/judge_log.jsonl`.

Final numbers: re-run the test evaluations with `JUDGE_MODEL=mlx-community/Qwen3-32B-8bit`
(BrowseComp-Plus's official judge model) and hand-check 100 random judgments from the log.
Report the agreement rate next to the accuracy table.

## Wiring E1 into FoldAgent

FoldAgent has no rule-based compaction, so E1 needs a small hook. `scripts/20_eval_arm.sh` and
`scripts/30_train_arm.sh` refuse to run E1 until `agents/fold_agent.py` mentions `obs_mask`,
because otherwise FoldAgent would silently run E2.

1. In `agents/fold_agent.py`, `process_item`, find the summary path: it runs when the session's
   growth passes 0.95 x `response_length`, rolls the agent back two turns, sends
   `SUMMARY_PROMPT_SEARCH`, and opens a new session from the task plus the summary. Before the
   summary prompt is sent, add:

   ```python
   if config.plugin.get("compaction") == "obs_mask":
       from ctxmgmt.compaction import mask_observations  # PYTHONPATH includes this folder (scripts/common.sh)
       count = lambda s: len(tokenizer.encode(s, add_special_tokens=False))
       kept = mask_observations(messages, count,
                                keep_last=config.plugin.get("keep_last", 2),
                                budget=config.response_length, target_frac=0.5)
       # open the next session from `kept` instead of [task, summary]
   ```

   `messages` is the session's chat history in OpenAI format; adapt the names to the agent
   object FoldAgent uses there. The rest of the path (new session, new segment, session count)
   stays as is, which is the point: E1 and E2 differ only in this block.
2. In `scripts/eval_bc.py`, add `--compaction` (default `none`) and `--keep_last` (default 2)
   and pass them into the plugin config, as it does for `--enable_summary`.
3. While you are in `eval_bc.py`, add `num_turns`, `num_branches` and the main thread's token
   count to each `results` item, for the context metrics.

Run `python -m pytest tests/test_compaction.py` after any change to `ctxmgmt/compaction.py`.

## Pitfalls to check on Day 0

1. **Qwen3's chat template drops earlier `<think>` blocks** when it re-renders a history.
   FoldAgent builds token ids turn by turn, so training and FoldAgent's own evaluation agree.
   Anything that re-renders a history (like the E1 hook) starts a new segment, so the model is
   trained on what it actually saw.
2. **Branch prompts can exceed `prompt_length`** (a branch starts from the main history).
   `00_preflight.sh` points at the agent loop's handling; if it truncates from the left,
   raise `prompt_length` and lower `response_length` so the sum stays 16,384.
3. **The judge must not see thinking text**: the router asks for non-thinking output and
   strips any `<think>` block, so "correct: yes" in scratch work cannot flip a grade.
4. **Sampling must be on for the gate**: check one request in the vLLM log.
5. **Exporting adapters for evaluation**: verl writes the LoRA adapter inside each actor
   checkpoint (look for `lora_adapter/` with `adapter_config.json`); serve it with
   `scripts/12_serve_policy.sh e2_summary=<that dir>`. If your verl version only writes FSDP
   shards, merge with `python -m verl.model_merger merge --backend fsdp` and serve the merged
   model under the arm's name instead.
