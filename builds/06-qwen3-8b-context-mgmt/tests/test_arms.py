from ctxmgmt import arms
from ctxmgmt.budget import GPUS, MODELS, summarize


def overrides(arm):
    t, a = arms.load(arm)
    return t, a, arms.train_overrides(t, a)


def test_every_arm_builds_and_keeps_the_same_budget():
    names = [p.stem for p in (arms.CONFIGS / "arms").glob("*.yaml")]
    assert set(names) == {"e0_react", "e1_obsmask", "e2_summary", "e3_fold", "e4_foldgrpo"}
    shared = None
    for n in names:
        t, a, o = overrides(n)
        common = [x for x in o if "plugin." not in x and "experiment_name" not in x]
        shared = shared or common
        assert common == shared, f"{n} changes a shared setting"


def test_ladder_changes_one_thing_at_a_time():
    keys = ["workflow", "enable_summary", "process_reward", "compaction"]
    cfg = {n: arms.load(n)[1] for n in ["e0_react", "e1_obsmask", "e2_summary", "e3_fold", "e4_foldgrpo"]}
    assert cfg["e1_obsmask"]["compaction"] == "obs_mask" and cfg["e2_summary"]["compaction"] == "summary"
    assert {k for k in keys if cfg["e1_obsmask"][k] != cfg["e2_summary"][k]} == {"compaction"}
    assert {k for k in keys if cfg["e3_fold"][k] != cfg["e4_foldgrpo"][k]} == {"process_reward"}


def test_process_reward_is_passed_as_a_quoted_string():
    _, _, o = overrides("e4_foldgrpo")
    assert "+actor_rollout_ref.rollout.plugin.process_reward='[flat,scope]'" in o


def test_budget_from_config_fits():
    t, _ = arms.load("e0_react")
    c = arms.budget_config(t)
    assert c.context_budget == 16384 and c.tp == 2 and c.base_weight_bytes == 2 and c.fused_logprob
    s = summarize(MODELS["qwen3-8b"], c, GPUS["rtx5090"])
    assert s["train_fits"] and s["rollout_fits"]


def test_e1_eval_flags_fail_loudly_without_patch():
    t, a = arms.load("e1_obsmask")
    assert "--compaction=obs_mask" in arms.eval_flags(t, a)


def test_compaction_arms_share_the_session_cap():
    caps = {n: arms.load(n)[1]["max_session"] for n in ["e1_obsmask", "e2_summary", "e3_fold", "e4_foldgrpo"]}
    assert len(set(caps.values())) == 1, caps
