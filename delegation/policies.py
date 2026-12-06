"""Baselines + LinUCB bandit. All policies expose act_batch(obs[N,6]) -> int array[N]."""
import numpy as np
from .env import HUMAN, AI, REVIEW


class Policy:
    name = "policy"
    def act_batch(self, obs): raise NotImplementedError
    def act(self, obs): return int(self.act_batch(np.asarray(obs)[None])[0])


class AlwaysAI(Policy):
    name = "Always-AI"
    def act_batch(self, obs): return np.full(len(obs), AI)


class AlwaysHuman(Policy):
    name = "Always-Human"
    def act_batch(self, obs): return np.full(len(obs), HUMAN)


class RandomPolicy(Policy):
    name = "Random"
    def __init__(self, seed=0): self.rng = np.random.default_rng(seed)
    def act_batch(self, obs): return self.rng.integers(0, 3, len(obs))


class ConfidenceThreshold(Policy):
    name = "Confidence-Threshold"
    def __init__(self, tau=0.8): self.tau = tau
    def act_batch(self, obs): return np.where(obs[:, 3] >= self.tau, AI, HUMAN)


def tune_threshold(env_factory, evaluate_fn, taus=np.linspace(0.5, 0.99, 12), episodes=100, seed=12345):
    """Pick tau maximising mean reward on validation episodes."""
    best = max(taus, key=lambda t: evaluate_fn(env_factory, ConfidenceThreshold(t), episodes, seed)["reward"].mean())
    return ConfidenceThreshold(float(best))


class LinUCB(Policy):
    """Disjoint LinUCB contextual bandit: each task is treated independently (reward = immediate reward)."""
    name = "LinUCB"
    def __init__(self, n_actions=3, dim=6, alpha=0.5, seed=0):
        self.alpha, self.n, self.d = alpha, n_actions, dim + 1
        self.A = np.stack([np.eye(self.d) for _ in range(n_actions)])
        self.b = np.zeros((n_actions, self.d))
        self.rng = np.random.default_rng(seed)

    def _x(self, obs):
        return np.concatenate([obs, np.ones((len(obs), 1))], axis=1)

    def _scores(self, X, explore=True):
        Ainv = np.linalg.inv(self.A)                       # (n,d,d)
        theta = np.einsum("nij,nj->ni", Ainv, self.b)      # (n,d)
        mean = X @ theta.T                                 # (N,n)
        if not explore: return mean
        var = np.einsum("Ni,nij,Nj->Nn", X, Ainv, X)
        return mean + self.alpha * np.sqrt(np.maximum(var, 0))

    def act_batch(self, obs): return self._scores(self._x(np.asarray(obs)), explore=False).argmax(1)

    def select_explore(self, obs): return self._scores(self._x(np.asarray(obs)[None]))[0].argmax()

    def update(self, obs, a, r):
        x = self._x(np.asarray(obs)[None])[0]
        self.A[a] += np.outer(x, x); self.b[a] += r * x

    def fit(self, env, episodes=300, seed=0):
        for ep in range(episodes):
            obs, _ = env.reset(seed=seed + ep)
            done = False
            while not done:
                a = int(self.select_explore(obs))
                nobs, r, term, trunc, _ = env.step(a)
                self.update(obs, a, r); obs = nobs; done = term or trunc
        return self


class SB3Policy(Policy):
    def __init__(self, model, name):
        self.model, self.name = model, name
    def act_batch(self, obs):
        a, _ = self.model.predict(np.asarray(obs, dtype=np.float32), deterministic=True)
        return np.asarray(a).reshape(-1)
