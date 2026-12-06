"""Lock-step batched evaluation over many episodes on identical test seeds."""
import numpy as np, pandas as pd
from .env import DelegationEnv, EnvConfig

def evaluate(cfg: EnvConfig, policy, episodes=1000, seed=10_000, per_step=False):
    envs = [DelegationEnv(cfg) for _ in range(episodes)]
    obs = np.stack([e.reset(seed=seed + i)[0] for i, e in enumerate(envs)])
    T = cfg.episode_len
    R = np.zeros((episodes, T)); C = np.zeros((episodes, T)); D = np.zeros((episodes, T))
    RK = np.zeros((episodes, T)); H = np.zeros((episodes, T)); U = np.zeros((episodes, T), bool)
    for t in range(T):
        acts = np.asarray(policy.act_batch(obs)).astype(int)
        nxt = []
        for i, e in enumerate(envs):
            o, r, _, _, info = e.step(int(acts[i]))
            R[i, t], C[i, t], D[i, t], RK[i, t], H[i, t], U[i, t] = r, info["correct"], info["delay"], info["risk"], info["fatigue"], info["uses_human"]
            nxt.append(o)
        obs = np.stack(nxt)
    err = 1 - C
    df = pd.DataFrame({
        "reward": R.sum(1),
        "accuracy": C.mean(1),
        "risk_weighted_error": (RK * err).sum(1) / np.maximum(RK.sum(1), 1e-9),
        "completion_time": D.mean(1),
        "deferral_rate": U.mean(1),
        "mean_fatigue": H.mean(1),
        "peak_fatigue": H.max(1),
        "time_overloaded": (H > cfg.overload_threshold).mean(1),
    })
    return df
