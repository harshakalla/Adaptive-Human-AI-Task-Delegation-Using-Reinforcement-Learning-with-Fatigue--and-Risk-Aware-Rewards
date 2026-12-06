"""Creates every figure used by the report and the paper -> report/figures/*.png.  usage: python scripts/make_figures.py [results_dir]"""
import json, os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Patch
from matplotlib.colors import ListedColormap
sys.path.insert(0, os.getcwd())
from delegation import make_config, DelegationEnv
from delegation.env import ACTION_NAMES, CIFAR_CLASSES
from delegation.policies import AlwaysAI, AlwaysHuman, ConfidenceThreshold
from delegation.experiments import load

R = next((a for a in sys.argv[1:] if not a.startswith("--")), "results")
TAU = {k.replace("_cal", ""): v for k, v in json.load(open(f"{R}/tuned_thresholds.json")).items()}
TAU_C = json.load(open(f"{R}/cifar10h_thresholds.json")) if os.path.exists(f"{R}/cifar10h_thresholds.json") else {}
OUT = "report/figures"; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})
ORDER = ["Always-AI", "Always-Human", "Confidence-Threshold", "Random", "LinUCB", "PPO", "DQN"]
COLS = {"Always-AI": "#1b9e77", "Always-Human": "#d95f02", "Confidence-Threshold": "#4a6fa5", "Random": "#9a9a9a", "LinUCB": "#e0a24c", "PPO": "#c9748a", "DQN": "#8b1e3f"}
ACOL = ["#d95f02", "#1b9e77", "#7570b3"]
SC_NAME = {"low_cal": "Low workload", "medium_cal": "Medium workload", "high_cal": "High workload", "medium_over": "Medium, over-confident AI"}
save = lambda name: (plt.tight_layout(), plt.savefig(f"{OUT}/{name}.png", dpi=200), plt.close())


def box(ax, x, y, w, h, text, fc="#e8effa", ec="#2f5da8", fs=9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc=fc, ec=ec, lw=1.4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal")


def arrow(ax, a, b, style="-|>", ls="-", color="#333", rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=12, lw=1.3, color=color, linestyle=ls, connectionstyle=f"arc3,rad={rad}"))


def architecture():
    fig, ax = plt.subplots(figsize=(9, 4.6)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 5.2)
    box(ax, 0.1, 2.2, 1.6, 0.9, "Task stream\n(c, u, ρ, p_AI)")
    box(ax, 2.1, 2.2, 1.6, 0.9, "State encoder\n+ fatigue h, queue q")
    box(ax, 4.1, 2.2, 1.6, 0.9, "RL agent\nDQN / PPO", fc="#8b1e3f", ec="#8b1e3f", fs=10, bold=True); ax.texts[-1].set_color("white")
    box(ax, 6.5, 3.9, 2.3, 0.8, "Human\nfatigue-dependent accuracy", fc="#fff", ec="#d95f02")
    box(ax, 6.6, 2.55, 2.0, 0.8, "AI model\ncalibrated confidence", fc="#fff", ec="#1b9e77")
    box(ax, 6.6, 1.2, 2.0, 0.8, "AI + Human review", fc="#fff", ec="#7570b3")
    box(ax, 8.9, 2.15, 1.0, 1.0, "Outcome\ncorrect?\ndelay?", fc="#fbecee", ec="#a31f34", fs=8)
    box(ax, 3.6, 0.2, 3.0, 0.75, "Reward\ncorrect − delay·u − ρ·error − workload", fc="#fbecee", ec="#a31f34", fs=8)
    arrow(ax, (1.7, 2.65), (2.1, 2.65)); arrow(ax, (3.7, 2.65), (4.1, 2.65))
    for y in (4.3, 2.95, 1.6): arrow(ax, (5.7, 2.65), (6.6, y))
    for y in (4.3, 2.95, 1.6): arrow(ax, (8.6, y), (8.9, 2.65))
    arrow(ax, (9.4, 2.15), (6.6, 0.6), rad=-0.15); arrow(ax, (3.6, 0.55), (4.9, 2.2), ls="--", color="#a31f34")
    ax.text(0.1, 1.0, "Dashed: learning feedback.\nEnvironment: custom Gymnasium\n(synthetic and CIFAR-10H modes)", fontsize=8, color="#555")
    save("fig_architecture")


def loop():
    fig, ax = plt.subplots(figsize=(7, 3.4)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 4.5)
    box(ax, 0.5, 1.6, 2.6, 1.3, "Agent\n(delegation policy)", fc="#8b1e3f", ec="#8b1e3f", fs=11, bold=True); ax.texts[-1].set_color("white")
    box(ax, 6.2, 1.6, 3.2, 1.3, "Environment\n(tasks, human, AI,\nqueue, fatigue)", fs=10)
    arrow(ax, (3.1, 2.5), (6.2, 2.5)); ax.text(4.65, 2.7, "action a ∈ {Human, AI, Review}", ha="center", fontsize=9)
    arrow(ax, (6.2, 1.8), (3.1, 1.8)); ax.text(4.65, 1.35, "state s', reward r", ha="center", fontsize=9)
    ax.text(5, 0.5, "One shift = 200 tasks, discount γ = 0.97", ha="center", fontsize=9, color="#555")
    save("fig_agent_env_loop")


def dynamics():
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.2)); cfg = make_config("medium")
    c = np.linspace(0, 1, 50)
    axs[0].plot(c, np.clip(cfg.ai_base_acc - cfg.ai_complexity_drop * c, .05, .99), color="#1b9e77", lw=2, label="AI")
    for h, ls in [(0, "-"), (0.5, "--"), (1, ":")]:
        axs[0].plot(c, cfg.human_base_acc * (1 - cfg.human_complexity_drop * c) * (1 - cfg.fatigue_acc_drop * h), color="#d95f02", ls=ls, lw=2, label=f"Human, fatigue {h}")
    axs[0].set_xlabel("Task complexity"); axs[0].set_ylabel("Probability correct"); axs[0].legend(fontsize=7)
    h = np.linspace(0, 1, 50); axs[1].plot(h, 0.25 + 0.25 * 0.4 + 0.4 * h, color="#d95f02", lw=2); axs[1].set_xlabel("Human fatigue"); axs[1].set_ylabel("Time per task (complexity 0.4)")
    env = DelegationEnv(cfg); env.reset(seed=1); hs = [0.0]
    for _ in range(200): env.step(0); hs.append(env.h)
    env.reset(seed=1); hs2 = [0.0]
    for t in range(200): env.step(0 if t < 100 else 1); hs2.append(env.h)
    axs[2].plot(hs, label="Human every task", color="#d95f02", lw=2); axs[2].plot(hs2, label="Human for 100 tasks, then rest", color="#4a6fa5", lw=2); axs[2].set_xlabel("Task index"); axs[2].set_ylabel("Fatigue h"); axs[2].legend(fontsize=7)
    save("fig_dynamics")


def features():
    fig, axs = plt.subplots(1, 4, figsize=(11, 2.6)); env = DelegationEnv(make_config("medium")); env.reset(seed=0)
    T = [env._new_task() for _ in range(5000)]
    for ax, (k, n) in zip(axs, [("c", "Complexity"), ("u", "Urgency"), ("rho", "Risk"), ("p_ai", "AI confidence")]):
        ax.hist([t[k] for t in T], bins=30, color="#4a6fa5"); ax.set_xlabel(n); ax.set_yticks([])
    save("fig_features")


def sw_arch():
    fig, ax = plt.subplots(figsize=(9, 2.6)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 3)
    box(ax, 0.1, 0.9, 2.2, 1.2, "React dashboard\n(Vite, Recharts)", fs=10); box(ax, 3.9, 0.9, 2.2, 1.2, "Flask API\n(REST + SSE stream)", fs=10)
    box(ax, 7.6, 0.9, 2.3, 1.2, "Environment +\ntrained agents\n(PyTorch, SB3)", fc="#fbecee", ec="#a31f34", fs=9)
    arrow(ax, (2.3, 1.7), (3.9, 1.7)); ax.text(3.1, 1.85, "start shift", ha="center", fontsize=8)
    arrow(ax, (3.9, 1.1), (2.3, 1.1)); ax.text(3.1, 0.7, "one event per task", ha="center", fontsize=8)
    arrow(ax, (6.1, 1.7), (7.6, 1.7)); ax.text(6.85, 1.85, "act / step", ha="center", fontsize=8); arrow(ax, (7.6, 1.1), (6.1, 1.1)); ax.text(6.85, 0.7, "decision, reward", ha="center", fontsize=8)
    save("fig_software_architecture")


def grouped(df, metric, ylabel, name, scen=("low_cal", "medium_cal", "high_cal")):
    fig, ax = plt.subplots(figsize=(9, 3.6)); w = 0.11
    for i, m in enumerate(ORDER):
        v = [df[(df.scenario == s) & (df.method == m)][f"{metric}_mean"].iloc[0] for s in scen]; e = [df[(df.scenario == s) & (df.method == m)][f"{metric}_std"].iloc[0] for s in scen]
        ax.bar(np.arange(len(scen)) + (i - 3) * w, v, w, yerr=e, color=COLS[m], label=m, capsize=1.5)
    ax.set_xticks(range(len(scen))); ax.set_xticklabels([SC_NAME[s] for s in scen]); ax.set_ylabel(ylabel); ax.legend(fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.1), frameon=False); save(name)


def panel_metrics(df, sc, name):
    fig, axs = plt.subplots(1, 4, figsize=(11, 3)); g = df[df.scenario == sc].set_index("method").reindex(ORDER)
    for ax, (m, t) in zip(axs, [("accuracy", "Accuracy"), ("completion_time", "Completion time"), ("deferral_rate", "Deferral rate"), ("peak_fatigue", "Peak fatigue")]):
        ax.bar(range(7), g[f"{m}_mean"], color=[COLS[k] for k in ORDER]); ax.set_xticks(range(7)); ax.set_xticklabels(ORDER, rotation=60, ha="right", fontsize=7); ax.set_title(t, fontsize=10)
    save(name)


def curves(lc, name):
    fig, axs = plt.subplots(1, 3, figsize=(11, 3), sharey=True)
    for ax, sc in zip(axs, ["low", "medium", "high"]):
        for a, col in [("DQN", COLS["DQN"]), ("PPO", COLS["PPO"])]:
            d = lc[(lc.scenario == sc) & (lc.algo == a)]; ax.plot(d.timestep, d["mean"], color=col, label=a, lw=1.8); ax.fill_between(d.timestep, d["mean"] - d["std"], d["mean"] + d["std"], color=col, alpha=.18)
        ax.set_title(f"{sc} workload"); ax.set_xlabel("Training steps")
    axs[0].set_ylabel("Episode reward"); axs[0].legend(); save(name)


def heat(grids, name, scs=("low", "medium", "high")):
    cm = ListedColormap(ACOL); fig, axs = plt.subplots(2, len(scs), figsize=(3.4 * len(scs), 6))
    for j, sc in enumerate(scs):
        for i, (k, t) in enumerate([("risk_conf_lowfat", "fresh human (h = 0.1)"), ("risk_conf_highfat", "tired human (h = 0.8)")]):
            ax = axs[i, j]; ax.imshow(np.array(grids["grids"][sc][k]).argmax(0), origin="lower", cmap=cm, vmin=0, vmax=2, extent=[0, 1, 0, 1], aspect="auto"); ax.grid(False)
            ax.set_title(f"{sc}: {t}", fontsize=9); ax.set_xlabel("AI confidence"); ax.set_ylabel("Task risk")
    fig.legend(handles=[Patch(color=c, label=l) for c, l in zip(ACOL, ACTION_NAMES)], loc="lower center", ncol=3, frameon=False)
    plt.tight_layout(rect=[0, 0.05, 1, 1]); plt.savefig(f"{OUT}/{name}.png", dpi=200); plt.close()


def heat2(grids, name, sc="high"):
    cm = ListedColormap(ACOL); fig, axs = plt.subplots(1, 2, figsize=(8, 3.6))
    for ax, (k, t) in zip(axs, [("fat_cx", "AI confidence 0.8"), ("fat_cx_lowconf", "AI confidence 0.5")]):
        ax.imshow(np.array(grids["grids"][sc][k]).argmax(0), origin="lower", cmap=cm, vmin=0, vmax=2, extent=[0, 1, 0, 1], aspect="auto"); ax.grid(False); ax.set_title(t); ax.set_xlabel("Task complexity"); ax.set_ylabel("Human fatigue")
    fig.legend(handles=[Patch(color=c, label=l) for c, l in zip(ACOL, ACTION_NAMES)], loc="lower center", ncol=3, frameon=False)
    plt.tight_layout(rect=[0, 0.08, 1, 1]); plt.savefig(f"{OUT}/{name}.png", dpi=200); plt.close()


def sweeps(sw, name):
    names = {"arrival_rate": "Task arrival rate", "risk_scale": "Task risk scale", "overconfidence": "AI over-confidence", "human_base_acc": "Human base accuracy"}
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.2))
    for ax, p in zip(axs, names):
        for m in ORDER:
            d = sw[(sw.param == p) & (sw.method == m)]; ax.plot(d.value, d.reward, marker="o", ms=3, color=COLS[m], label=m, lw=2.6 if m == "DQN" else 1.2)
        ax.set_xlabel(names[p]); ax.set_ylabel("Mean reward")
    axs[0].legend(fontsize=6); save(name)


def trace(prefix, mode_kw, name, sc="high"):
    cfg = make_config(sc, **mode_kw); pols = {"DQN": load_fn(prefix, "dqn", sc), "Always-Human": AlwaysHuman(), "Always-AI": AlwaysAI(), "Confidence-Threshold": ConfidenceThreshold((TAU_C if prefix else TAU).get(sc, 0.59))}
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.2))
    for nm, p in pols.items():
        env = DelegationEnv(cfg); o, _ = env.reset(seed=7); F, C, tot = [], [], 0
        for t in range(200):
            o, r, _, _, i = env.step(p.act(o)); tot += r; F.append(i["fatigue"]); C.append(tot)
        axs[0].plot(F, color=COLS.get(nm, "#333"), label=nm, lw=1.6); axs[1].plot(C, color=COLS.get(nm, "#333"), label=nm, lw=1.6)
    axs[0].set_xlabel("Task index"); axs[0].set_ylabel("Human fatigue"); axs[1].set_xlabel("Task index"); axs[1].set_ylabel("Cumulative reward"); axs[0].legend(fontsize=7); save(name)


def load_fn(prefix, algo, sc):
    import pickle
    from stable_baselines3 import DQN, PPO
    from delegation.policies import SB3Policy
    tag = f"models/{prefix}{algo}_{sc}_cal_s0"
    return SB3Policy((DQN if algo == "dqn" else PPO).load(tag, device="cpu"), algo.upper())


def action_mix(prefix, mode_kw, name):
    fig, axs = plt.subplots(1, 3, figsize=(11, 3), sharey=True)
    for ax, sc in zip(axs, ["low", "medium", "high"]):
        cfg = make_config(sc, **mode_kw); pols = {"Always-AI": AlwaysAI(), "Always-Human": AlwaysHuman(), "Confidence-Threshold": ConfidenceThreshold((TAU_C if prefix else TAU).get(sc, 0.59)), "PPO": load_fn(prefix, "ppo", sc), "DQN": load_fn(prefix, "dqn", sc)}
        names, shares = [], []
        for nm, p in pols.items():
            cnt = np.zeros(3); envs = [DelegationEnv(cfg) for _ in range(30)]; obs = np.stack([e.reset(seed=500 + i)[0] for i, e in enumerate(envs)])
            for t in range(200):
                a = np.asarray(p.act_batch(obs)).astype(int); nxt = []
                for i, e in enumerate(envs): o, _, _, _, _ = e.step(int(a[i])); nxt.append(o); cnt[a[i]] += 1
                obs = np.stack(nxt)
            names.append(nm); shares.append(cnt / cnt.sum())
        bottom = np.zeros(len(names)); S = np.array(shares)
        for k in range(3): ax.bar(range(len(names)), S[:, k], bottom=bottom, color=ACOL[k], label=ACTION_NAMES[k]); bottom += S[:, k]
        ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=40, ha="right", fontsize=7); ax.set_title(f"{sc} workload")
    axs[0].set_ylabel("Share of decisions"); axs[0].legend(fontsize=7); save(name)


def seeds_box(per, name, scen="medium_cal"):
    fig, ax = plt.subplots(figsize=(6, 3.2)); d = per[per.scenario == scen]
    data = [d[d.method == m].reward.values for m in ["LinUCB", "PPO", "DQN"]]
    ax.boxplot(data, tick_labels=["LinUCB", "PPO", "DQN"], patch_artist=True, boxprops=dict(facecolor="#e8effa")); ax.set_ylabel("Mean reward per shift"); ax.set_title("Spread over 5 training seeds (medium workload)", fontsize=9); save(name)


def cifar_dataset(stats, name):
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.2)); x = np.arange(10)
    axs[0].bar(x - .2, stats["per_class_ai_acc"], .4, label="ResNet-18", color="#1b9e77"); axs[0].bar(x + .2, stats["per_class_human_acc"], .4, label="Human annotators", color="#d95f02")
    axs[0].set_xticks(x); axs[0].set_xticklabels(CIFAR_CLASSES, rotation=45, ha="right", fontsize=8); axs[0].set_ylim(0.5, 1.02); axs[0].set_ylabel("Accuracy"); axs[0].legend(fontsize=8)
    axs[1].bar(["Before scaling", "After scaling"], [stats["ece_before"], stats["ece_after"]], color=["#9a9a9a", "#8b1e3f"]); axs[1].set_ylabel("Expected calibration error"); save(name)


def cifar_scatter(feat, name):
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.2)); n = 3000
    axs[0].scatter(feat["conf"][:n], feat["human_acc"][:n], s=3, alpha=.3, color="#4a6fa5"); axs[0].set_xlabel("Calibrated AI confidence"); axs[0].set_ylabel("Human accuracy on the image")
    axs[1].hist(feat["human_acc"], bins=20, color="#d95f02", alpha=.7, label="Human accuracy"); axs[1].hist(feat["conf"], bins=20, color="#1b9e77", alpha=.6, label="AI confidence"); axs[1].legend(fontsize=8); axs[1].set_xlabel("Value"); save(name)


if __name__ == "__main__":
    architecture(); loop(); dynamics(); features(); sw_arch()
    s = pd.read_csv(f"{R}/summary_metrics.csv"); per = pd.read_csv(f"{R}/per_seed_metrics.csv"); sw = pd.read_csv(f"{R}/sweeps.csv"); lc = pd.read_csv(f"{R}/learning_curves.csv"); gr = json.load(open(f"{R}/policy_grids.json"))
    grouped(s, "reward", "Mean reward per shift", "fig_reward_bars"); grouped(s, "risk_weighted_error", "Risk-weighted error", "fig_rwe_bars")
    grouped(s, "reward", "Mean reward per shift", "fig_overconf", scen=("medium_cal", "medium_over"))
    panel_metrics(s, "high_cal", "fig_metrics_high"); panel_metrics(s, "medium_cal", "fig_metrics_medium"); curves(lc, "fig_curves"); heat(gr, "fig_heatmaps"); heat2(gr, "fig_heatmaps_cx"); sweeps(sw, "fig_sweeps"); seeds_box(per, "fig_seed_spread")
    trace("", {}, "fig_trace"); action_mix("", {}, "fig_action_mix")
    if os.path.exists(f"{R}/cifar10h_summary.csv"):
        cs = pd.read_csv(f"{R}/cifar10h_summary.csv"); cper = pd.read_csv(f"{R}/cifar10h_per_seed.csv"); cl = pd.read_csv(f"{R}/cifar10h_learning_curves.csv"); cg = json.load(open(f"{R}/cifar10h_policy_grids.json"))
        grouped(cs, "reward", "Mean reward per shift", "fig_c_reward_bars", scen=("low", "medium", "high")) if False else None
        cs2 = cs.copy(); cs2["scenario"] = cs2["scenario"].map(lambda x: x + "_cal"); grouped(cs2, "reward", "Mean reward per shift", "fig_c_reward_bars"); grouped(cs2, "risk_weighted_error", "Risk-weighted error", "fig_c_rwe_bars")
        curves(cl, "fig_c_curves"); heat(cg, "fig_c_heatmaps"); heat2(cg, "fig_c_heatmaps_cx")
        cm = dict(mode="cifar10h", cifar_path="data/cifar10h_features.npz"); trace("cifar_", cm, "fig_c_trace"); action_mix("cifar_", cm, "fig_c_action_mix")
        cper2 = cper.copy(); cper2["scenario"] = cper2["scenario"].map(lambda x: x + "_cal"); seeds_box(cper2, "fig_c_seed_spread")
        st = json.load(open(f"{R}/cifar10h_dataset_stats.json")); cifar_dataset(st, "fig_c_dataset"); cifar_scatter(np.load("data/cifar10h_features.npz"), "fig_c_scatter")
    print("figures done")


def paper_figs(R_dir=None):
    """Column-width figures for the IEEE paper (called separately)."""
    s = pd.read_csv(f"{R}/summary_metrics.csv"); sw = pd.read_csv(f"{R}/sweeps.csv"); gr = json.load(open(f"{R}/policy_grids.json"))
    plt.rcParams.update({"font.size": 8})
    fig, ax = plt.subplots(figsize=(3.4, 2.4)); scen = ["low_cal", "medium_cal", "high_cal"]; w = 0.11
    for i, mth in enumerate(ORDER):
        v = [s[(s.scenario == sc) & (s.method == mth)].reward_mean.iloc[0] for sc in scen]; e = [s[(s.scenario == sc) & (s.method == mth)].reward_std.iloc[0] for sc in scen]
        ax.bar(np.arange(3) + (i - 3) * w, v, w, yerr=e, color=COLS[mth], label=mth, capsize=1)
    ax.set_xticks(range(3)); ax.set_xticklabels(["Low", "Medium", "High"]); ax.set_ylabel("Mean reward / shift"); ax.set_xlabel("Workload"); ax.legend(fontsize=5, ncol=2, loc="lower left"); save("p_reward")
    if os.path.exists(f"{R}/cifar10h_summary.csv"):
        cs = pd.read_csv(f"{R}/cifar10h_summary.csv")
        fig, ax = plt.subplots(figsize=(3.4, 2.4))
        for i, mth in enumerate(ORDER):
            v = [cs[(cs.scenario == sc) & (cs.method == mth)].reward_mean.iloc[0] for sc in ["low", "medium", "high"]]; e = [cs[(cs.scenario == sc) & (cs.method == mth)].reward_std.iloc[0] for sc in ["low", "medium", "high"]]
            ax.bar(np.arange(3) + (i - 3) * w, v, w, yerr=e, color=COLS[mth], label=mth, capsize=1)
        ax.set_xticks(range(3)); ax.set_xticklabels(["Low", "Medium", "High"]); ax.set_ylabel("Mean reward / shift"); ax.set_xlabel("Workload"); ax.set_ylim(0, 215); ax.legend(fontsize=5, ncol=2, loc="upper left"); save("p_c_reward")
    fig, axs = plt.subplots(1, 2, figsize=(3.4, 1.9), sharex=True)
    cfg = make_config("high"); pols = {"DQN": load_fn("", "dqn", "high"), "Always-Human": AlwaysHuman(), "Confidence-Threshold": ConfidenceThreshold(TAU.get("high", .59))}
    for nm, p in pols.items():
        env = DelegationEnv(cfg); o, _ = env.reset(seed=7); F, Cc, tot = [], [], 0
        for t in range(200):
            o, r, _, _, i = env.step(p.act(o)); tot += r; F.append(i["fatigue"]); Cc.append(tot)
        axs[0].plot(F, color=COLS[nm], label=nm, lw=1.3); axs[1].plot(Cc, color=COLS[nm], lw=1.3)
    axs[0].set_ylabel("Fatigue"); axs[1].set_ylabel("Cumulative reward"); axs[0].set_xlabel("Task"); axs[1].set_xlabel("Task"); axs[0].legend(fontsize=5); save("p_trace")
    cm = ListedColormap(ACOL); fig, axs = plt.subplots(1, 2, figsize=(3.4, 1.8))
    for ax, (k, t) in zip(axs, [("risk_conf_lowfat", "Fresh human"), ("risk_conf_highfat", "Tired human")]):
        ax.imshow(np.array(gr["grids"]["high"][k]).argmax(0), origin="lower", cmap=cm, vmin=0, vmax=2, extent=[0, 1, 0, 1], aspect="auto"); ax.grid(False); ax.set_title(t, fontsize=7); ax.set_xlabel("AI confidence"); ax.set_ylabel("Task risk")
    fig.legend(handles=[Patch(color=c, label=l) for c, l in zip(ACOL, ACTION_NAMES)], loc="lower center", ncol=3, frameon=False, fontsize=6)
    plt.tight_layout(rect=[0, 0.1, 1, 1]); plt.savefig(f"{OUT}/p_heat.png", dpi=250); plt.close()
    fig, axs = plt.subplots(1, 2, figsize=(3.4, 1.9))
    for ax, (p, nm) in zip(axs, [("arrival_rate", "Arrival rate"), ("overconfidence", "AI over-confidence")]):
        for mth in ORDER:
            d = sw[(sw.param == p) & (sw.method == mth)]; ax.plot(d.value, d.reward, marker="o", ms=2, color=COLS[mth], label=mth, lw=2 if mth == "DQN" else 1)
        ax.set_xlabel(nm)
    axs[0].set_ylabel("Mean reward"); axs[0].set_ylim(-250, 150); axs[1].set_ylim(-60, 140); save("p_sweep")
    lc = pd.read_csv(f"{R}/learning_curves.csv"); fig, axs = plt.subplots(1, 2, figsize=(3.4, 1.8), sharey=True)
    for ax, sc in zip(axs, ["medium", "high"]):
        for a, col in [("DQN", COLS["DQN"]), ("PPO", COLS["PPO"])]:
            d = lc[(lc.scenario == sc) & (lc.algo == a)]; ax.plot(d.timestep / 1000, d["mean"], color=col, label=a, lw=1.3); ax.fill_between(d.timestep / 1000, d["mean"] - d["std"], d["mean"] + d["std"], color=col, alpha=.2)
        ax.set_title(f"{sc} workload", fontsize=7); ax.set_xlabel("Steps (thousands)")
    axs[0].set_ylabel("Episode reward"); axs[0].legend(fontsize=6); save("p_curves")
    fig, ax = plt.subplots(figsize=(3.4, 1.9)); cfg = make_config("high"); pols = {"Always-AI": AlwaysAI(), "Always-Human": AlwaysHuman(), "Conf.-Thr.": ConfidenceThreshold(TAU.get("high", .59)), "PPO": load_fn("", "ppo", "high"), "DQN": load_fn("", "dqn", "high")}
    names, shares = [], []
    for nm, p in pols.items():
        cnt = np.zeros(3); envs = [DelegationEnv(cfg) for _ in range(30)]; obs = np.stack([e.reset(seed=500 + i)[0] for i, e in enumerate(envs)])
        for t in range(200):
            a = np.asarray(p.act_batch(obs)).astype(int); nxt = []
            for i, e in enumerate(envs): o, _, _, _, _ = e.step(int(a[i])); nxt.append(o); cnt[a[i]] += 1
            obs = np.stack(nxt)
        names.append(nm); shares.append(cnt / cnt.sum())
    S = np.array(shares); bottom = np.zeros(len(names))
    for k in range(3): ax.bar(range(len(names)), S[:, k], bottom=bottom, color=ACOL[k], label=ACTION_NAMES[k]); bottom += S[:, k]
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, fontsize=6); ax.set_ylabel("Share of decisions"); ax.legend(fontsize=5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.18)); save("p_action")
    plt.rcParams.update({"font.size": 10})


if __name__ == "__main__" and "--paper" in sys.argv:
    paper_figs()
