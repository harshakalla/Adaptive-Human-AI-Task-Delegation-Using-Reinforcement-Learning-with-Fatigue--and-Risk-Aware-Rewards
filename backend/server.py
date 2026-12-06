"""Flask API + static React build. Streams live delegation decisions via Server-Sent Events.
Run:  python backend/server.py   ->  http://localhost:5000
"""
import json, os, sys, time
import numpy as np, pandas as pd
from flask import Flask, Response, jsonify, request, send_from_directory
from flask_cors import CORS

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(ROOT); sys.path.insert(0, ROOT)
from delegation import DelegationEnv, make_config
from delegation.env import ACTION_NAMES
from delegation.policies import AlwaysAI, AlwaysHuman, RandomPolicy, ConfidenceThreshold
from delegation.experiments import load

DIST = os.path.join(ROOT, "frontend", "dist")
app = Flask(__name__, static_folder=DIST, static_url_path="")
CORS(app)
AGENTS = ["DQN", "PPO", "LinUCB", "Always-AI", "Always-Human", "Confidence-Threshold", "Random"]
_cache = {}


CIFAR_FEATURES = "data/cifar10h_features.npz"


def have_cifar():
    return os.path.exists(CIFAR_FEATURES) and os.path.exists("results/cifar10h_summary.csv")


def taus():
    p = "results/tuned_thresholds.json"
    return json.load(open(p)) if os.path.exists(p) else {}


def cifar_taus():
    p = "results/cifar10h_thresholds.json"
    return json.load(open(p)) if os.path.exists(p) else {}


def make_cfg(sc, cal, data="synthetic", **kw):
    if data == "cifar10h": return make_config(sc, calibrated=True, mode="cifar10h", cifar_path=CIFAR_FEATURES, **kw)
    return make_config(sc, calibrated=cal, **kw)


def load_cifar(algo, sc, seed):
    import pickle
    from stable_baselines3 import DQN, PPO
    from delegation.policies import SB3Policy
    tag = f"models/cifar_{algo}_{sc}_cal_s{seed}"
    if algo == "linucb":
        with open(tag + ".pkl", "rb") as f: return pickle.load(f)
    return SB3Policy((DQN if algo == "dqn" else PPO).load(tag, device="cpu"), algo.upper())


def get_policy(name, sc, cal, seed=0, data="synthetic"):
    key = (name, sc, cal, seed, data)
    if key in _cache: return _cache[key]
    if name == "Always-AI": p = AlwaysAI()
    elif name == "Always-Human": p = AlwaysHuman()
    elif name == "Random": p = RandomPolicy(seed)
    elif name == "Confidence-Threshold":
        p = ConfidenceThreshold(cifar_taus().get(sc, 0.8) if data == "cifar10h" else taus().get(f"{sc}_{'cal' if cal else 'over'}", 0.8))
    elif data == "cifar10h": p = load_cifar({"DQN": "dqn", "PPO": "ppo", "LinUCB": "linucb"}[name], sc, seed)
    else: p = load({"DQN": "dqn", "PPO": "ppo", "LinUCB": "linucb"}[name], sc, cal, seed)
    _cache[key] = p
    return p


def action_scores(policy, name, obs):
    """Per-action preference shown in the 'why' panel (Q-values / policy probs / UCB means)."""
    try:
        import torch
        x = torch.as_tensor(np.asarray(obs, dtype=np.float32)[None])
        m = getattr(policy, "model", None)
        if name == "DQN": return m.q_net(x).detach().numpy()[0].tolist()
        if name == "PPO":
            d = m.policy.get_distribution(x); return d.distribution.probs.detach().numpy()[0].tolist()
        if name == "LinUCB": return policy._scores(policy._x(np.asarray(obs)[None]), explore=False)[0].tolist()
    except Exception:
        pass
    return None


def risk_label(r): return "high" if r > 0.5 else "medium" if r > 0.25 else "low"


@app.get("/api/meta")
def meta():
    return jsonify(agents=AGENTS, scenarios=["low", "medium", "high"], actions=ACTION_NAMES, have_results=os.path.exists("results/summary_metrics.csv"), have_cifar=have_cifar())


def table(name, suffix=False):
    p = f"results/{name}.csv"
    if not os.path.exists(p): return []
    d = pd.read_csv(p)
    if suffix and "scenario" in d: d["scenario"] = d["scenario"] + "_cal"
    return d.to_dict(orient="records")


@app.get("/api/results")
def results():
    if request.args.get("data") == "cifar10h":
        return jsonify(summary=table("cifar10h_summary", True), o5=table("cifar10h_o5_check", True), curves=table("cifar10h_learning_curves"), sweeps=[])
    return jsonify(summary=table("summary_metrics"), o5=table("o5_target_check"), curves=table("learning_curves"), sweeps=table("sweeps"))


@app.get("/api/policy_grids")
def grids():
    name = "cifar10h_policy_grids.json" if request.args.get("data") == "cifar10h" else "policy_grids.json"
    return send_from_directory(os.path.join(ROOT, "results"), name)


@app.get("/api/stream")
def stream():
    """SSE: one event per delegated task, agent and comparison run on the same task stream (same seed)."""
    sc = request.args.get("scenario", "high"); agent = request.args.get("agent", "DQN"); cmp_ = request.args.get("compare", "Always-AI")
    data = request.args.get("data", "synthetic"); cal = request.args.get("calibrated", "1") == "1"; seed = int(request.args.get("seed", 42)); speed = float(request.args.get("speed", 0.35))
    n = int(request.args.get("tasks", 200)); arrival = request.args.get("arrival"); risk = request.args.get("risk")
    kw = {}
    if arrival: kw["arrival_rate"] = float(arrival)
    if risk: kw["risk_scale"] = float(risk)
    cfg = make_cfg(sc, cal, data, **kw)

    def gen():
        pa, pb = get_policy(agent, sc, cal, data=data), get_policy(cmp_, sc, cal, data=data)
        ea, eb = DelegationEnv(cfg), DelegationEnv(cfg)
        oa, _ = ea.reset(seed=seed); ob, _ = eb.reset(seed=seed)
        tot = dict(a=0.0, b=0.0); cor = dict(a=0, b=0)
        for t in range(1, n + 1):
            aa, ab = pa.act(oa), pb.act(ob)
            scores = action_scores(pa, agent, oa)
            task = dict(complexity=float(oa[0]), urgency=float(oa[1]), risk=float(oa[2]), ai_conf=float(oa[3]), queue=float(oa[5]))
            na, ra, _, _, ia = ea.step(aa); nb, rb, _, _, ib = eb.step(ab)
            tot["a"] += ra; tot["b"] += rb; cor["a"] += ia["correct"]; cor["b"] += ib["correct"]
            ev = dict(step=t, task=task, risk_label=risk_label(task["risk"]),
                      agent=dict(name=agent, action=ACTION_NAMES[aa], action_id=int(aa), correct=bool(ia["correct"]), reward=ra, fatigue=float(oa[4]), cum_reward=tot["a"], accuracy=cor["a"] / t, delay=ia["delay"], scores=scores),
                      baseline=dict(name=cmp_, action=ACTION_NAMES[ab], action_id=int(ab), correct=bool(ib["correct"]), reward=rb, fatigue=float(ob[4]), cum_reward=tot["b"], accuracy=cor["b"] / t, delay=ib["delay"]))
            yield f"data: {json.dumps(ev)}\n\n"
            oa, ob = na, nb
            time.sleep(speed)
        yield "event: done\ndata: {}\n\n"
    return Response(gen(), mimetype="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


PLAY = {}


def _task_view(o):
    return dict(complexity=float(o[0]), urgency=float(o[1]), risk=float(o[2]), ai_conf=float(o[3]), fatigue=float(o[4]), queue=float(o[5]))


@app.post("/api/play/start")
def play_start():
    b = request.get_json(force=True); sc = b.get("scenario", "high"); agent = b.get("agent", "DQN"); seed = int(b.get("seed", 42)); cal = bool(b.get("calibrated", True)); data = b.get("data", "synthetic")
    cfg = make_cfg(sc, cal, data); eu, ea = DelegationEnv(cfg), DelegationEnv(cfg)
    ou, _ = eu.reset(seed=seed); oa, _ = ea.reset(seed=seed)
    sid = f"{int(time.time() * 1000)}-{len(PLAY)}"
    PLAY[sid] = dict(eu=eu, ea=ea, ou=ou, oa=oa, pol=get_policy(agent, sc, cal, data=data), agent=agent, user=0.0, bot=0.0, uc=0, bc=0, t=0, n=cfg.episode_len)
    return jsonify(session=sid, step=0, total=cfg.episode_len, task=_task_view(ou))


@app.post("/api/play/step")
def play_step():
    b = request.get_json(force=True); g = PLAY.get(b.get("session"))
    if g is None: return jsonify(error="unknown session"), 404
    ua = int(b["action"]); aa = int(g["pol"].act(g["oa"]))
    task = _task_view(g["ou"]); g["ou"], ru, _, _, iu = g["eu"].step(ua); g["oa"], ra, _, _, ia = g["ea"].step(aa)
    g["user"] += ru; g["bot"] += ra; g["uc"] += iu["correct"]; g["bc"] += ia["correct"]; g["t"] += 1
    done = g["t"] >= g["n"]
    out = dict(step=g["t"], total=g["n"], done=done, task=None if done else _task_view(g["ou"]), done_task=task,
               you=dict(action=ACTION_NAMES[ua], correct=bool(iu["correct"]), reward=ru, cum=g["user"], accuracy=g["uc"] / g["t"], fatigue=float(g["ou"][4])),
               agent=dict(name=g["agent"], action=ACTION_NAMES[aa], correct=bool(ia["correct"]), reward=ra, cum=g["bot"], accuracy=g["bc"] / g["t"], fatigue=float(g["oa"][4])))
    if done: PLAY.pop(b["session"], None)
    return jsonify(out)


@app.post("/api/whatif")
def whatif():
    b = request.get_json(force=True); sc = b.get("scenario", "medium"); data = b.get("data", "synthetic")
    x = np.array([[b["complexity"], b["urgency"], b["risk"], b["ai_conf"], b["fatigue"], b["queue"]]], dtype=np.float32)
    out = []
    for nm in AGENTS:
        try:
            p = get_policy(nm, sc, True, data=data)
            out.append(dict(agent=nm, action=ACTION_NAMES[int(p.act_batch(x)[0])], scores=action_scores(p, nm, x[0])))
        except Exception as e:
            out.append(dict(agent=nm, action="n/a", error=str(e)))
    return jsonify(out)


@app.get("/")
def index():
    return send_from_directory(DIST, "index.html") if os.path.exists(os.path.join(DIST, "index.html")) else ("Build the frontend first: cd frontend && npm install && npm run build", 200)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), threaded=True)
