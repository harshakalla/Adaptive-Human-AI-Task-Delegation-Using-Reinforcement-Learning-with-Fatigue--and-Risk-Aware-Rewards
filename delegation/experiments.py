"""Evaluate every trained agent + baselines on the same 1,000-episode test set; run sweeps; export results/*.csv|json."""
import json, os, pickle, sys
import numpy as np, pandas as pd
from stable_baselines3 import DQN, PPO
from .env import make_config, DelegationEnv
from .policies import AlwaysAI, AlwaysHuman, RandomPolicy, ConfidenceThreshold, SB3Policy, tune_threshold
from .evaluate import evaluate

SEEDS = range(5); N_TEST = int(os.environ.get("N_TEST", 1000)); TEST_SEED = 100_000; VAL_SEED = 7_000
METRICS = ["reward", "accuracy", "risk_weighted_error", "completion_time", "deferral_rate", "mean_fatigue", "peak_fatigue", "time_overloaded"]
OUT = "results"


def load(algo, sc, cal, seed):
    tag = f"{algo}_{sc}_{'cal' if cal else 'over'}_s{seed}"
    if algo == "linucb":
        with open(f"models/{tag}.pkl", "rb") as f: return pickle.load(f)
    return SB3Policy((DQN if algo == "dqn" else PPO).load(f"models/{tag}", device="cpu"), algo.upper() if algo != "linucb" else "LinUCB")


def baselines(cfg):
    ct = tune_threshold(cfg, lambda c, p, n, s: evaluate(c, p, n, s), episodes=100, seed=VAL_SEED)
    return [AlwaysAI(), AlwaysHuman(), ct, RandomPolicy(0)]


def main():
    os.makedirs(OUT, exist_ok=True)
    rows, taus = [], {}
    for sc in ["low", "medium", "high"]:
        for cal in ([True, False] if sc == "medium" else [True]):
            cfg = make_config(sc, calibrated=cal); key = f"{sc}_{'cal' if cal else 'over'}"
            for b in baselines(cfg):
                if isinstance(b, ConfidenceThreshold): taus[key] = b.tau
                d = evaluate(cfg, b, N_TEST, TEST_SEED).mean().to_dict()
                rows.append(dict(scenario=key, method=b.name, seed=-1, **d))
            for algo, nm in [("dqn", "DQN"), ("ppo", "PPO"), ("linucb", "LinUCB")]:
                for s in SEEDS:
                    d = evaluate(cfg, load(algo, sc, cal, s), N_TEST, TEST_SEED).mean().to_dict()
                    rows.append(dict(scenario=key, method=nm, seed=s, **d))
            print("evaluated", key, flush=True)
    df = pd.DataFrame(rows); df.to_csv(f"{OUT}/per_seed_metrics.csv", index=False)
    agg = df.groupby(["scenario", "method"])[METRICS].agg(["mean", "std"]); agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg = agg.reset_index().fillna(0.0); agg.to_csv(f"{OUT}/summary_metrics.csv", index=False)

    # O5: improvement of DQN over best baseline
    imp = []
    for key, g in agg.groupby("scenario"):
        base = g[g.method.isin(["Always-AI", "Always-Human", "Confidence-Threshold", "Random"])]
        b = base.loc[base.reward_mean.idxmax()]; d = g[g.method == "DQN"].iloc[0]
        gain = (d.reward_mean - b.reward_mean) / abs(b.reward_mean) * 100
        imp.append(dict(scenario=key, best_baseline=b.method, baseline_reward=b.reward_mean, dqn_reward=d.reward_mean,
                        reward_gain_pct=gain, baseline_rwe=b.risk_weighted_error_mean, dqn_rwe=d.risk_weighted_error_mean,
                        meets_10pct_target=bool(gain >= 10 and d.risk_weighted_error_mean < b.risk_weighted_error_mean)))
    pd.DataFrame(imp).to_csv(f"{OUT}/o5_target_check.csv", index=False)
    json.dump(taus, open(f"{OUT}/tuned_thresholds.json", "w"))

    # Sensitivity sweeps (O6): policies trained on medium/calibrated, evaluated under shifted conditions
    sweeps = {"arrival_rate": [0.8, 1.4, 1.8, 2.6, 3.4], "risk_scale": [0.5, 1.0, 1.5, 2.0],
              "overconfidence": [0.0, 0.1, 0.2, 0.3], "human_base_acc": [0.85, 0.89, 0.92, 0.95]}
    srows = []; tau = taus["medium_cal"]
    for param, vals in sweeps.items():
        for v in vals:
            cfg = make_config("medium", **{param: v})
            pols = [("Always-AI", [AlwaysAI()]), ("Always-Human", [AlwaysHuman()]), ("Confidence-Threshold", [ConfidenceThreshold(tau)]),
                    ("DQN", [load("dqn", "medium", True, s) for s in SEEDS]), ("PPO", [load("ppo", "medium", True, s) for s in SEEDS]),
                    ("LinUCB", [load("linucb", "medium", True, s) for s in SEEDS])]
            for name, ps in pols:
                for p in ps:
                    d = evaluate(cfg, p, 200, TEST_SEED)
                    acts = None
                    srows.append(dict(param=param, value=v, method=name, **d.mean().to_dict()))
        print("sweep", param, flush=True)
    sw = pd.DataFrame(srows).groupby(["param", "value", "method"])[METRICS].mean().reset_index(); sw.to_csv(f"{OUT}/sweeps.csv", index=False)

    # Learning curves (binned over timesteps, mean/std across seeds)
    crow = []
    for sc in ["low", "medium", "high"]:
        for algo in ["dqn", "ppo"]:
            per = []
            for s in SEEDS:
                c = np.load(f"models/{algo}_{sc}_cal_s{s}_curve.npy")
                bins = np.linspace(0, c[:, 0].max(), 41); idx = np.digitize(c[:, 0], bins)
                per.append([c[idx == i, 1].mean() if (idx == i).any() else np.nan for i in range(1, 41)])
            per = np.array(per); mid = (bins[:-1] + bins[1:]) / 2
            for i in range(40): crow.append(dict(scenario=sc, algo=algo.upper(), timestep=mid[i], mean=np.nanmean(per[:, i]), std=np.nanstd(per[:, i])))
    pd.DataFrame(crow).to_csv(f"{OUT}/learning_curves.csv", index=False)

    # Policy grids: fraction of DQN seeds choosing each action, over (risk x confidence) and (fatigue x complexity)
    g = np.linspace(0, 1, 21); out = {}
    for sc in ["low", "medium", "high"]:
        models = [load("dqn", sc, True, s) for s in SEEDS]
        def grid(fn):
            res = np.zeros((3, 21, 21))
            for m in models:
                X = np.array([fn(a, b) for a in g for b in g], dtype=np.float32)
                A = m.act_batch(X).reshape(21, 21)
                for k in range(3): res[k] += (A == k)
            return (res / len(models)).tolist()
        # obs = [c,u,rho,p_ai,h,q]
        out[sc] = {
            "risk_conf_lowfat": grid(lambda r, p: [0.4, 0.4, r, p, 0.1, 0.1]),
            "risk_conf_highfat": grid(lambda r, p: [0.4, 0.4, r, p, 0.8, 0.1]),
            "fat_cx": grid(lambda h, c: [c, 0.4, 0.4, 0.8, h, 0.1]),
            "fat_cx_lowconf": grid(lambda h, c: [c, 0.4, 0.4, 0.5, h, 0.1]),
        }
    json.dump({"axis": g.tolist(), "grids": out}, open(f"{OUT}/policy_grids.json", "w"))
    print("all done")

if __name__ == "__main__":
    main()
