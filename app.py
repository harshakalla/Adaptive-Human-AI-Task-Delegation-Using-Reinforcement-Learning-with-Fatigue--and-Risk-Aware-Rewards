"""Streamlit dashboard: results, learning curves, policy heatmaps, sensitivity sweeps, live delegation."""
import json, os, sys
import numpy as np, pandas as pd, plotly.express as px, plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.dirname(__file__))
os.chdir(os.path.dirname(os.path.abspath(__file__)))
from delegation import DelegationEnv, make_config
from delegation.env import ACTION_NAMES
from delegation.policies import AlwaysAI, AlwaysHuman, RandomPolicy, ConfidenceThreshold
from delegation.experiments import load

st.set_page_config(page_title="Adaptive Human-AI Task Delegation (RL)", layout="wide")
COL = {"Human": "#d95f02", "AI": "#1b9e77", "AI + Review": "#7570b3"}
st.title("Adaptive Human-AI Task Delegation using Reinforcement Learning")
st.caption("Who should handle this task, right now? Human, AI, or AI + Human Review.  Simulated humans/AI: shows feasibility, not real-world performance.")

@st.cache_data
def csv(n):
    p = f"results/{n}.csv"
    return pd.read_csv(p) if os.path.exists(p) else None

@st.cache_resource
def model(algo, sc, cal, seed): return load(algo, sc, cal, seed)

have = csv("summary_metrics") is not None
if not have:
    st.warning("No results yet. Run `bash scripts/train_all.sh` then `python -m delegation.experiments`. The live tab still works for baselines.")

tabs = st.tabs(["Results", "Learning curves", "Policy heatmaps", "Sensitivity sweeps", "Live delegation", "What-if task"])

# ------------------------------------------------------------------ Results
with tabs[0]:
    if have:
        s = csv("summary_metrics")
        sc = st.selectbox("Scenario", s.scenario.unique(), index=1, format_func=lambda k: {"low_cal": "Low workload", "medium_cal": "Medium workload", "high_cal": "High workload", "medium_over": "Medium workload, over-confident AI"}.get(k, k))
        g = s[s.scenario == sc].copy()
        c1, c2 = st.columns(2)
        for col, m, t in [(c1, "reward", "Mean cumulative reward per shift"), (c2, "risk_weighted_error", "Risk-weighted error (lower is better)")]:
            fig = px.bar(g, x="method", y=f"{m}_mean", error_y=f"{m}_std", title=t, color="method")
            fig.update_layout(showlegend=False, xaxis_title=None, yaxis_title=None); col.plotly_chart(fig, width='stretch')
        show = g[["method"] + [f"{m}_{k}" for m in ["reward", "accuracy", "risk_weighted_error", "completion_time", "deferral_rate", "mean_fatigue", "peak_fatigue", "time_overloaded"] for k in ["mean"]]]
        st.dataframe(show.rename(columns=lambda c: c.replace("_mean", "")).round(3), hide_index=True, width='stretch')
        st.caption("RL agents: mean over 5 training seeds (std in the bars); baselines are deterministic or single-run. All methods are tested on the same 1,000 test episodes.")
        o5 = csv("o5_target_check")
        st.subheader("Objective O5: does DQN beat the best baseline by at least 10%?")
        st.dataframe(o5.round(3), hide_index=True, width='stretch')

with tabs[1]:
    lc = csv("learning_curves")
    if lc is not None:
        sc = st.radio("Scenario", ["low", "medium", "high"], index=1, horizontal=True, key="lc")
        d = lc[lc.scenario == sc]; fig = go.Figure()
        for a, gg in d.groupby("algo"):
            fig.add_trace(go.Scatter(x=gg.timestep, y=gg["mean"], name=a, mode="lines"))
            fig.add_trace(go.Scatter(x=list(gg.timestep) + list(gg.timestep[::-1]), y=list(gg["mean"] + gg["std"]) + list((gg["mean"] - gg["std"])[::-1]), fill="toself", opacity=0.15, showlegend=False, line=dict(width=0)))
        fig.update_layout(xaxis_title="Training timesteps", yaxis_title="Training episode reward (mean ± std over 5 seeds)"); st.plotly_chart(fig, width='stretch')

with tabs[2]:
    p = "results/policy_grids.json"
    if os.path.exists(p):
        pg = json.load(open(p)); ax = pg["axis"]
        sc = st.radio("Scenario", ["low", "medium", "high"], index=2, horizontal=True, key="hm")
        views = {"risk_conf_lowfat": ("AI confidence", "Task risk", "Fresh human (fatigue 0.1)"), "risk_conf_highfat": ("AI confidence", "Task risk", "Tired human (fatigue 0.8)"),
                 "fat_cx": ("Task complexity", "Human fatigue", "High AI confidence (0.8)"), "fat_cx_lowconf": ("Task complexity", "Human fatigue", "Low AI confidence (0.5)")}
        cols = st.columns(2)
        for i, (k, (xl, yl, t)) in enumerate(views.items()):
            G = np.array(pg["grids"][sc][k])            # (3,21,21): rows=first var, cols=second var
            top = G.argmax(0).astype(float)
            fig = go.Figure(go.Heatmap(z=top, x=ax, y=ax, zmin=0, zmax=2, colorscale=[[0, COL["Human"]], [0.5, COL["AI"]], [1, COL["AI + Review"]]], showscale=False))
            fig.update_layout(title=t, xaxis_title=yl if k.startswith("fat") is False else xl, yaxis_title=xl if k.startswith("fat") is False else yl, height=380)
            if k.startswith("fat"): fig.update_layout(xaxis_title="Task complexity", yaxis_title="Human fatigue")
            else: fig.update_layout(xaxis_title="AI confidence", yaxis_title="Task risk")
            cols[i % 2].plotly_chart(fig, width='stretch')
        st.markdown("Colours: <span style='color:#d95f02'>■ Human</span> &nbsp; <span style='color:#1b9e77'>■ AI</span> &nbsp; <span style='color:#7570b3'>■ AI + Review</span>. Each cell shows the action chosen by the majority of 5 DQN seeds.", unsafe_allow_html=True)

with tabs[3]:
    sw = csv("sweeps")
    if sw is not None:
        names = {"arrival_rate": "Workload (arrival rate)", "risk_scale": "Task risk scale", "overconfidence": "AI over-confidence", "human_base_acc": "Human base accuracy"}
        prm = st.selectbox("Parameter", list(names), format_func=names.get)
        d = sw[sw.param == prm]; m = st.selectbox("Metric", ["reward", "risk_weighted_error", "accuracy", "completion_time", "deferral_rate", "mean_fatigue"])
        st.plotly_chart(px.line(d, x="value", y=m, color="method", markers=True, labels={"value": names[prm]}), width='stretch')
        st.caption("Agents trained on the medium / calibrated scenario, evaluated under shifted conditions (policy robustness).")

# ------------------------------------------------------------------ Live
def get_policy(name, sc, cal, seed):
    if name == "Always-AI": return AlwaysAI()
    if name == "Always-Human": return AlwaysHuman()
    if name == "Random": return RandomPolicy(seed)
    if name == "Confidence-Threshold":
        tau = json.load(open("results/tuned_thresholds.json")).get(f"{sc}_{'cal' if cal else 'over'}", 0.8) if os.path.exists("results/tuned_thresholds.json") else 0.8
        return ConfidenceThreshold(tau)
    return model({"DQN": "dqn", "PPO": "ppo", "LinUCB": "linucb"}[name], sc, cal, seed)

def run_shift(policy, cfg, seed, n):
    env = DelegationEnv(cfg); obs, _ = env.reset(seed=seed); rows = []
    for t in range(n):
        a = policy.act(obs); o2, r, _, tr, info = env.step(a)
        rows.append(dict(step=t + 1, complexity=obs[0], urgency=obs[1], risk=obs[2], ai_confidence=obs[3], fatigue=obs[4], queue=obs[5], action=ACTION_NAMES[a], correct=info["correct"], delay=info["delay"], reward=r))
        obs = o2
    return pd.DataFrame(rows)

with tabs[4]:
    c = st.columns(5)
    sc = c[0].selectbox("Workload", ["low", "medium", "high"], index=2)
    cal = c[1].selectbox("AI calibration", ["Calibrated", "Over-confident"]) == "Calibrated"
    names = ["DQN", "PPO", "LinUCB", "Always-AI", "Always-Human", "Confidence-Threshold", "Random"]
    agent = c[2].selectbox("Agent", names); cmp_ = c[3].selectbox("Compare with", [n for n in names if n != agent], index=3)
    seed = c[4].number_input("Shift seed", 0, 10**6, 42)
    cfg = make_config(sc, calibrated=cal); steps = st.slider("Tasks shown so far", 1, 200, 40)
    try:
        A = run_shift(get_policy(agent, sc, cal, 0), cfg, int(seed), 200); B = run_shift(get_policy(cmp_, sc, cal, 0), cfg, int(seed), 200)
    except Exception as e:
        st.error(f"Could not load agent (train models first): {e}"); st.stop()
    a, b = A.iloc[:steps], B.iloc[:steps]
    m = st.columns(4)
    m[0].metric(f"{agent} reward", f"{a.reward.sum():.1f}", f"{a.reward.sum() - b.reward.sum():+.1f} vs {cmp_}")
    m[1].metric("Accuracy", f"{a.correct.mean():.0%}", f"{(a.correct.mean() - b.correct.mean()) * 100:+.0f} pts")
    m[2].metric("Human share", f"{(a.action != 'AI').mean():.0%}")
    m[3].metric("Current fatigue", f"{a.fatigue.iloc[-1]:.2f}")
    l, r = st.columns(2)
    f1 = go.Figure()
    for nm, d in [(agent, a), (cmp_, b)]: f1.add_trace(go.Scatter(x=d.step, y=d.reward.cumsum(), name=nm))
    f1.update_layout(title="Cumulative reward", height=320); l.plotly_chart(f1, width='stretch')
    f2 = go.Figure()
    for nm, d in [(agent, a), (cmp_, b)]: f2.add_trace(go.Scatter(x=d.step, y=d.fatigue, name=nm))
    f2.update_layout(title="Human fatigue", yaxis_range=[0, 1], height=320); r.plotly_chart(f2, width='stretch')
    f3 = px.scatter(a, x="step", y="risk", color="action", color_discrete_map=COL, symbol="correct", symbol_map={True: "circle", False: "x"}, title=f"{agent}: decision per task (y = task risk, x marks errors)")
    f3.update_layout(height=320); st.plotly_chart(f3, width='stretch')
    st.dataframe(a.tail(15).round(2), hide_index=True, width='stretch')

# ------------------------------------------------------------------ What-if
with tabs[5]:
    st.write("Describe one task and the human's current state; see what each agent would do.")
    c = st.columns(6)
    cx, ur, rk, cf, fa, qq = [c[i].slider(n, 0.0, 1.0, v, 0.01) for i, (n, v) in enumerate([("Complexity", .4), ("Urgency", .4), ("Risk", .5), ("AI confidence", .8), ("Fatigue", .3), ("Queue", .2)])]
    sc = st.radio("Trained on workload", ["low", "medium", "high"], index=1, horizontal=True, key="wi")
    x = np.array([[cx, ur, rk, cf, fa, qq]], dtype=np.float32); out = []
    for nm in ["DQN", "PPO", "LinUCB", "Always-AI", "Always-Human", "Confidence-Threshold"]:
        try: out.append(dict(agent=nm, decision=ACTION_NAMES[int(get_policy(nm, sc, True, 0).act_batch(x)[0])]))
        except Exception: pass
    st.dataframe(pd.DataFrame(out), hide_index=True)
    try:
        import torch
        q = model("dqn", sc, True, 0).model.q_net(torch.as_tensor(x)).detach().numpy()[0]
        st.plotly_chart(px.bar(x=ACTION_NAMES, y=q, labels={"x": "Action", "y": "DQN Q-value"}, title="DQN action values (seed 0)"), width='stretch')
    except Exception: pass
