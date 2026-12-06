import json, os, sys
import numpy as np
import pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gymnasium.utils.env_checker import check_env
from delegation import DelegationEnv, make_config
from delegation.env import HUMAN, AI, REVIEW, EnvConfig
from delegation.policies import AlwaysAI, AlwaysHuman, RandomPolicy, ConfidenceThreshold, LinUCB
from delegation.evaluate import evaluate


def rollout(cfg, policy, seed, n=200):
    env = DelegationEnv(cfg); o, _ = env.reset(seed=seed); out = []
    for _ in range(n):
        o, r, term, trunc, info = env.step(policy.act(o)); out.append((o.copy(), r, info))
    return out


def test_gymnasium_api_checker():
    check_env(DelegationEnv(make_config("medium")), skip_render_check=True)


def test_reset_returns_valid_state():
    o, _ = DelegationEnv(make_config("low")).reset(seed=1)
    assert o.shape == (6,) and o.dtype == np.float32 and (o >= 0).all() and (o <= 1).all()
    assert o[4] == 0.0 and o[5] == 0.0


@pytest.mark.parametrize("sc", ["low", "medium", "high"])
def test_observations_stay_in_unit_interval(sc):
    cfg = make_config(sc); rp = RandomPolicy(3)
    for _, _, info in rollout(cfg, rp, 11, 200): pass
    env = DelegationEnv(cfg); env.reset(seed=2)
    for _ in range(2000):
        o, *_ = env.step(env.action_space.sample()); assert (o >= 0).all() and (o <= 1).all()
        if env.t >= cfg.episode_len: env.reset()


def test_episode_length_is_200():
    env = DelegationEnv(make_config("medium")); env.reset(seed=0); n = 0
    while True:
        _, _, term, trunc, _ = env.step(AI); n += 1
        if trunc: break
    assert n == 200 and not term


def test_same_seed_gives_identical_trajectory():
    a = rollout(make_config("high"), RandomPolicy(5), 42); b = rollout(make_config("high"), RandomPolicy(5), 42)
    assert all(np.allclose(x[0], y[0]) and x[1] == y[1] for x, y in zip(a, b))


def test_different_seeds_differ():
    a = rollout(make_config("high"), AlwaysAI(), 1); b = rollout(make_config("high"), AlwaysAI(), 2)
    assert not np.allclose(a[5][0], b[5][0])


def test_fatigue_rises_with_human_and_recovers_with_ai():
    cfg = make_config("medium"); env = DelegationEnv(cfg); env.reset(seed=0)
    for _ in range(50): env.step(HUMAN)
    peak = env.h; assert peak > 0.5
    for _ in range(50): env.step(AI)
    assert env.h < 0.15 * peak
    assert env.h >= 0


def test_review_costs_less_fatigue_than_human():
    h1, h2 = [], []
    for act, store in ((HUMAN, h1), (REVIEW, h2)):
        env = DelegationEnv(make_config("medium")); env.reset(seed=4)
        for _ in range(40): env.step(act)
        store.append(env.h)
    assert h2[0] < h1[0]


def test_ai_never_changes_fatigue_upward():
    env = DelegationEnv(make_config("high")); env.reset(seed=0)
    for _ in range(30): env.step(HUMAN)
    for _ in range(20):
        before = env.h; env.step(AI); assert env.h <= before


def test_reward_matches_formula():
    cfg = make_config("medium"); w = cfg.weights; env = DelegationEnv(cfg); o, _ = env.reset(seed=9)
    for t in range(60):
        a = t % 3; o2, r, _, _, i = env.step(a)
        expected = w.w1 * i["correct"] - w.w2 * i["delay"] * i["urgency"] - w.w3 * i["risk"] * (not i["correct"]) - w.w4 * i["fatigue"] * i["uses_human"]
        assert r == pytest.approx(expected, abs=1e-9)


def test_always_ai_accuracy_matches_theory():
    cfg = make_config("medium"); env = DelegationEnv(cfg); env.reset(seed=0)
    exp = np.mean([env._new_task()["ai_acc"] for _ in range(20000)])
    df = evaluate(cfg, AlwaysAI(), 200, 5000)
    assert abs(df["accuracy"].mean() - exp) < 0.01


def test_always_human_overloads_in_high_workload():
    df = evaluate(make_config("high"), AlwaysHuman(), 50, 5000)
    assert df["peak_fatigue"].mean() > 0.95 and df["time_overloaded"].mean() > 0.5


def test_ai_is_stronger_on_easy_and_weaker_on_hard_tasks():
    env = DelegationEnv(make_config("medium")); cfg = env.cfg
    assert env._ai_acc(0.0) > env._human_acc(0.0, 0.0) and env._ai_acc(1.0) < env._human_acc(1.0, 0.0)


def test_tired_human_is_less_accurate():
    env = DelegationEnv(make_config("medium")); assert env._human_acc(0.4, 0.9) < env._human_acc(0.4, 0.0)


def test_overconfident_mode_inflates_confidence_but_not_accuracy():
    cal, over = DelegationEnv(make_config("medium", calibrated=True)), DelegationEnv(make_config("medium", calibrated=False))
    cal.reset(seed=0); over.reset(seed=0)
    tc = [cal._new_task() for _ in range(5000)]; to = [over._new_task() for _ in range(5000)]
    assert np.mean([t["p_ai"] for t in to]) > np.mean([t["p_ai"] for t in tc]) + 0.1
    assert abs(np.mean([t["ai_acc"] for t in to]) - np.mean([t["ai_acc"] for t in tc])) < 0.02


def test_backlog_adds_delay():
    env = DelegationEnv(make_config("high")); env.reset(seed=0)
    for _ in range(15): env.step(HUMAN)
    assert env.backlog > 0
    d_high = env.step(AI)[4]["delay"]
    env2 = DelegationEnv(make_config("high")); env2.reset(seed=0); d_low = env2.step(AI)[4]["delay"]
    assert d_high > d_low or env.backlog == 0


def test_batched_evaluation_equals_sequential():
    cfg = make_config("medium"); df = evaluate(cfg, AlwaysAI(), 3, 777)
    for i in range(3):
        tot = sum(x[1] for x in rollout(cfg, AlwaysAI(), 777 + i))
        assert df["reward"].iloc[i] == pytest.approx(tot, abs=1e-9)


def test_confidence_threshold_extremes():
    obs = np.array([[0, 0, 0, 0.3, 0, 0], [0, 0, 0, 0.95, 0, 0]], dtype=np.float32)
    assert list(ConfidenceThreshold(0.5).act_batch(obs)) == [HUMAN, AI]


def test_linucb_learns_to_avoid_human_when_tired():
    cfg = make_config("high"); pol = LinUCB(seed=0).fit(DelegationEnv(cfg), episodes=60, seed=0)
    tired = np.array([[0.5, 0.5, 0.5, 0.8, 0.95, 0.5]], dtype=np.float32)
    assert pol.act_batch(tired)[0] != HUMAN


def test_evaluate_returns_all_metrics():
    df = evaluate(make_config("low"), RandomPolicy(0), 5, 1)
    assert {"reward", "accuracy", "risk_weighted_error", "completion_time", "deferral_rate", "mean_fatigue", "peak_fatigue", "time_overloaded"} <= set(df.columns)
    assert ((df["accuracy"] >= 0) & (df["accuracy"] <= 1)).all()


@pytest.mark.skipif(not os.path.exists("models/dqn_medium_cal_s0.zip"), reason="trained models not present")
def test_trained_dqn_beats_best_baseline_on_medium():
    from delegation.experiments import load
    cfg = make_config("medium"); dqn = evaluate(cfg, load("dqn", "medium", True, 0), 100, 100000)["reward"].mean()
    base = max(evaluate(cfg, p, 100, 100000)["reward"].mean() for p in [AlwaysAI(), AlwaysHuman(), ConfidenceThreshold(0.59), RandomPolicy(0)])
    assert dqn > base


@pytest.mark.skipif(not os.path.exists("results/summary_metrics.csv"), reason="no results")
def test_o5_target_in_results_file():
    import pandas as pd
    o5 = pd.read_csv("results/o5_target_check.csv"); assert o5.meets_10pct_target.all()


def test_flask_api():
    from backend.server import app
    c = app.test_client()
    meta = c.get("/api/meta").get_json(); assert "DQN" in meta["agents"] and meta["actions"] == ["Human", "AI", "AI + Review"]
    r = c.post("/api/whatif", json=dict(scenario="medium", complexity=.8, urgency=.4, risk=.9, ai_conf=.5, fatigue=.1, queue=.1)).get_json()
    assert {x["agent"] for x in r} >= {"DQN", "PPO", "LinUCB", "Always-AI"}
    resp = c.get("/api/stream?agent=Always-AI&compare=Always-Human&speed=0&tasks=5&seed=1")
    events = [json.loads(l[6:]) for l in resp.get_data(as_text=True).splitlines() if l.startswith("data: {") and "step" in l]
    assert len(events) == 5 and events[0]["agent"]["action"] == "AI" and events[0]["baseline"]["action"] == "Human"
    assert results_ok(c)


def results_ok(c):
    r = c.get("/api/results").get_json()
    return len(r["summary"]) > 0 and len(r["o5"]) > 0


def test_play_against_agent_api():
    from backend.server import app
    c = app.test_client()
    s = c.post("/api/play/start", json=dict(scenario="high", agent="Confidence-Threshold", seed=3)).get_json()
    assert s["total"] == 200 and set(s["task"]) == {"complexity", "urgency", "risk", "ai_conf", "fatigue", "queue"}
    last = None
    for _ in range(200):
        last = c.post("/api/play/step", json=dict(session=s["session"], action=0)).get_json()
    assert last["done"] and last["step"] == 200 and last["you"]["fatigue"] > 0.9
    ref = c.post("/api/play/start", json=dict(scenario="high", agent="Always-AI", seed=3)).get_json()
    assert ref["task"] == s["task"]
    assert c.post("/api/play/step", json=dict(session="nope", action=1)).status_code == 404


def test_cifar10h_mode_environment():
    import os, numpy as np
    from delegation import DelegationEnv, make_config
    if not os.path.exists("data/cifar10h_features.npz"): return
    env = DelegationEnv(make_config("medium", mode="cifar10h", cifar_path="data/cifar10h_features.npz"))
    o, _ = env.reset(seed=0)
    assert o.shape == (6,) and np.all(o >= 0) and np.all(o <= 1)
    for _ in range(50):
        o, r, term, trunc, info = env.step(1)
        assert np.all(o >= 0) and np.all(o <= 1)


def test_cifar10h_in_web_api():
    import os
    from backend.server import app
    if not os.path.exists("results/cifar10h_summary.csv"): return
    c = app.test_client()
    r = c.get("/api/results?data=cifar10h").get_json()
    assert len(r["summary"]) == 21 and len(r["o5"]) == 3 and r["o5"][0]["scenario"].endswith("_cal")
    s = c.post("/api/play/start", json=dict(scenario="medium", agent="Confidence-Threshold", seed=1, data="cifar10h")).get_json()
    assert s["total"] == 200
    assert c.get("/api/policy_grids?data=cifar10h").status_code == 200
