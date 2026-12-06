"""Train DQN / PPO (Stable-Baselines3) and LinUCB for one (scenario, algo, seed)."""
import argparse, os, pickle, time
import numpy as np
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback
from .env import DelegationEnv, make_config
from .policies import LinUCB


class CurveCallback(BaseCallback):
    """Records mean episode reward every finished episode -> learning curves."""
    def __init__(self): super().__init__(); self.curve = []
    def _on_step(self):
        for info in self.locals.get("infos", []):
            if "episode" in info: self.curve.append((self.num_timesteps, info["episode"]["r"]))
        return True


def train_one(scenario, algo, seed, steps, outdir="models", calibrated=True, mode="synthetic", cifar_path="data/cifar10h_features.npz"):
    cfg = make_config(scenario, calibrated=calibrated, mode=mode, cifar_path=cifar_path)
    env = Monitor(DelegationEnv(cfg))
    tag = f"{'cifar_' if mode == 'cifar10h' else ''}{algo}_{scenario}_{'cal' if calibrated else 'over'}_s{seed}"
    t0 = time.time()
    if algo == "linucb":
        eps = steps // cfg.episode_len
        pol = LinUCB(seed=seed).fit(DelegationEnv(cfg), episodes=eps, seed=seed * 1000)
        with open(f"{outdir}/{tag}.pkl", "wb") as f: pickle.dump(pol, f)
        curve = []
    else:
        cb = CurveCallback()
        if algo == "dqn":
            model = DQN("MlpPolicy", env, learning_rate=1e-3, buffer_size=50_000, learning_starts=1000,
                        batch_size=64, gamma=0.97, train_freq=4, target_update_interval=500,
                        exploration_fraction=0.4, exploration_final_eps=0.05,
                        policy_kwargs=dict(net_arch=[64, 64]), seed=seed, verbose=0, device="cpu")
        else:
            model = PPO("MlpPolicy", env, learning_rate=3e-4, n_steps=1000, batch_size=100, gamma=0.97,
                        ent_coef=0.01, policy_kwargs=dict(net_arch=[64, 64]), seed=seed, verbose=0, device="cpu")
        model.learn(steps, callback=cb)
        model.save(f"{outdir}/{tag}")
        curve = cb.curve
    np.save(f"{outdir}/{tag}_curve.npy", np.array(curve))
    print(f"done {tag} in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="medium"); ap.add_argument("--algo", default="dqn")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--overconfident", action="store_true")
    a = ap.parse_args()
    os.makedirs("models", exist_ok=True)
    train_one(a.scenario, a.algo, a.seed, a.steps, calibrated=not a.overconfident)
