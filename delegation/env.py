"""Custom Gymnasium environment for adaptive Human-AI task delegation.

State  s = [complexity c, urgency u, risk rho, AI confidence p_ai, human fatigue h, queue q]  (all in [0,1])
Action 0 = Human, 1 = AI, 2 = AI + Human Review
Reward r = w1*[correct] - w2*delay*u - w3*rho*[error] - w4*h*[a in {Human, Review}]
Episode = one shift of `episode_len` tasks (default 200).
"""
from __future__ import annotations
from dataclasses import dataclass, field, replace
import numpy as np
import gymnasium as gym
from gymnasium import spaces

HUMAN, AI, REVIEW = 0, 1, 2
ACTION_NAMES = ["Human", "AI", "AI + Review"]


@dataclass
class RewardWeights:
    w1: float = 1.0   # correctness
    w2: float = 0.5   # delay * urgency
    w3: float = 2.5   # risk-weighted error
    w4: float = 0.3   # workload (fatigue) penalty


@dataclass
class EnvConfig:
    episode_len: int = 200
    arrival_rate: float = 1.6        # tasks arriving per unit time (workload scenario)
    human_base_acc: float = 0.92     # 0.85 - 0.95
    ai_base_acc: float = 0.97        # 0.70 - 0.98 (at complexity 0)
    ai_complexity_drop: float = 0.75 # AI accuracy falls with complexity
    human_complexity_drop: float = 0.05
    fatigue_acc_drop: float = 0.35   # human accuracy drops with fatigue
    beta: float = 0.035              # fatigue gained per unit complexity when human works
    lam: float = 0.04                # fatigue recovery rate when human rests
    overconfidence: float = 0.0      # 0 = calibrated; >0 = AI confidence inflated
    conf_noise: float = 0.06
    review_catch: float = 0.85       # prob. reviewer fixes an AI error (scaled by human acc)
    review_break: float = 0.02       # prob. reviewer wrongly changes a correct AI answer
    risk_scale: float = 1.0          # multiplies sampled task risk (sweeps)
    overload_threshold: float = 0.7
    weights: RewardWeights = field(default_factory=RewardWeights)
    mode: str = "synthetic"          # "synthetic" | "cifar10h"
    cifar_path: str = "data/cifar10h_features.npz"


SCENARIOS = {"low": 1.0, "medium": 1.8, "high": 2.6}
CIFAR_CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
CLASS_RISK = np.array([0.70, 0.90, 0.15, 0.25, 0.55, 0.30, 0.10, 0.45, 0.60, 0.80])
CLASS_URGENCY = np.array([0.60, 0.90, 0.20, 0.25, 0.70, 0.30, 0.10, 0.50, 0.40, 0.80])


def make_config(scenario="medium", calibrated=True, **kw) -> EnvConfig:
    cfg = EnvConfig(arrival_rate=SCENARIOS[scenario], overconfidence=0.0 if calibrated else 0.2)
    return replace(cfg, **kw)


class DelegationEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, config: EnvConfig | None = None):
        self.cfg = config or EnvConfig()
        self.observation_space = spaces.Box(0.0, 1.0, shape=(6,), dtype=np.float32)
        self.action_space = spaces.Discrete(3)
        self._cifar = None
        if self.cfg.mode == "cifar10h":
            self._load_cifar()
        self.rng = np.random.default_rng()

    # ---- task generation -------------------------------------------------
    def _load_cifar(self):
        d = np.load(self.cfg.cifar_path)
        self._cifar = {k: d[k] for k in d.files}  # conf, human_acc, cls

    def _ai_acc(self, c):
        return float(np.clip(self.cfg.ai_base_acc - self.cfg.ai_complexity_drop * c, 0.05, 0.99))

    def _human_acc(self, c, h, task=None):
        base = task["human_acc"] if task is not None and "human_acc" in task else self.cfg.human_base_acc
        return float(np.clip(base * (1 - self.cfg.human_complexity_drop * c) * (1 - self.cfg.fatigue_acc_drop * h), 0.05, 0.99))

    def _new_task(self):
        r, cfg = self.rng, self.cfg
        if self._cifar is not None:
            i = int(r.integers(len(self._cifar["conf"])))
            conf = float(self._cifar["conf"][i])
            ha = float(self._cifar["human_acc"][i])
            cls = int(self._cifar["cls"][i])
            c = float(np.clip(1 - ha + 0.5 * (1 - conf) + r.normal(0, 0.05), 0, 1))
            rho = float(np.clip(CLASS_RISK[cls] * cfg.risk_scale, 0, 1))
            u = float(np.clip(CLASS_URGENCY[cls] + r.normal(0, 0.05), 0, 1))
            # AI true accuracy follows its calibrated confidence (+ over-confidence shift)
            ai_acc = float(np.clip(conf, 0.05, 0.99))
            p_ai = float(np.clip(conf + cfg.overconfidence + r.normal(0, cfg.conf_noise), 0, 1))
            return dict(c=c, u=u, rho=rho, p_ai=p_ai, ai_acc=ai_acc, human_acc=ha)
        c = float(r.beta(2, 3))
        u = float(r.beta(2, 3))
        rho = float(np.clip(r.beta(2, 4) * cfg.risk_scale, 0, 1))
        ai_acc = self._ai_acc(c)
        p_ai = float(np.clip(ai_acc + cfg.overconfidence + r.normal(0, cfg.conf_noise), 0, 1))
        return dict(c=c, u=u, rho=rho, p_ai=p_ai, ai_acc=ai_acc)

    def _obs(self):
        t = self.task
        return np.array([t["c"], t["u"], t["rho"], t["p_ai"], self.h, min(self.backlog, 20) / 20.0], dtype=np.float32)

    # ---- gym API ---------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.h = 0.0
        self.backlog = 0.0
        self.t = 0
        self.task = self._new_task()
        return self._obs(), {}

    def step(self, action):
        cfg, w, task = self.cfg, self.cfg.weights, self.task
        a = int(action)
        c, u, rho = task["c"], task["u"], task["rho"]
        h_before = self.h
        ha = self._human_acc(c, self.h, task)
        aa = task["ai_acc"]
        # time to complete (normalised units); fatigue slows the human
        t_h = 0.25 + 0.25 * c + 0.4 * self.h
        if a == HUMAN:
            p_ok, t_act = ha, t_h
        elif a == AI:
            p_ok, t_act = aa, 0.05
        else:
            catch = cfg.review_catch * ha
            p_ok = aa * (1 - cfg.review_break) + (1 - aa) * catch
            t_act = 0.05 + 0.5 * t_h
        correct = bool(self.rng.random() < p_ok)
        delay = t_act + 0.05 * self.backlog
        uses_human = a in (HUMAN, REVIEW)
        reward = (w.w1 * correct - w.w2 * delay * u - w.w3 * rho * (not correct)
                  - w.w4 * h_before * uses_human)
        # transitions
        if a == HUMAN:
            self.h = min(1.0, self.h + cfg.beta * c)
        elif a == REVIEW:
            self.h = min(1.0, self.h + 0.5 * cfg.beta * c)
        else:
            self.h = self.h * (1 - cfg.lam)
        arrivals = self.rng.poisson(cfg.arrival_rate * t_act)
        self.backlog = max(0.0, self.backlog + arrivals - 1.0)
        self.t += 1
        info = dict(correct=correct, delay=delay, risk=rho, urgency=u, complexity=c,
                    ai_conf=task["p_ai"], fatigue=h_before, action=a, uses_human=uses_human,
                    p_ok=p_ok, p_ok_human=ha, p_ok_ai=aa)
        truncated = self.t >= cfg.episode_len
        if not truncated:
            self.task = self._new_task()
        return self._obs(), float(reward), False, truncated, info
