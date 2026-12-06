"""End-to-end CIFAR-10H experiment: ResNet-18 on CIFAR-10, temperature scaling, CIFAR-10H human accuracy,
then DQN / PPO / LinUCB / baselines on the resulting task stream. Writes results/cifar10h_*.

Run from the project root:  python scripts/run_cifar10h.py --epochs 10 --steps 60000 --seeds 5 --jobs 4
"""
import argparse, json, os, sys, time, urllib.request
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd

sys.path.insert(0, os.getcwd())
ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=10)
ap.add_argument("--steps", type=int, default=60000)
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--jobs", type=int, default=4)
ap.add_argument("--n_test", type=int, default=1000)
ap.add_argument("--skip_cnn", action="store_true", help="reuse data/cifar10h_features.npz")
args = ap.parse_args()
os.makedirs("data", exist_ok=True); os.makedirs("models", exist_ok=True); os.makedirs("results", exist_ok=True)
FEAT = "data/cifar10h_features.npz"


def ece(conf, correct, bins=15):
    edges = np.linspace(0, 1, bins + 1); out = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any(): out += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(out)


def build_features():
    import torch, torch.nn as nn, torchvision, torchvision.transforms as T
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    print("device", dev, flush=True)
    cp = "data/cifar10h-counts.npy"
    if not os.path.exists(cp):
        urllib.request.urlretrieve("https://raw.githubusercontent.com/jcpeterson/cifar-10h/master/data/cifar10h-counts.npy", cp)
    counts = np.load(cp)
    norm = T.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
    tr = torchvision.datasets.CIFAR10("data", True, T.Compose([T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(), T.ToTensor(), norm]), download=True)
    te = torchvision.datasets.CIFAR10("data", False, T.Compose([T.ToTensor(), norm]), download=True)
    net = torchvision.models.resnet18(num_classes=10)
    net.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
    net = net.to(dev)
    loader = torch.utils.data.DataLoader(tr, 128, shuffle=True, num_workers=2)
    opt = torch.optim.SGD(net.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4, nesterov=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.1, epochs=args.epochs, steps_per_epoch=len(loader))
    for ep in range(args.epochs):
        net.train(); t0 = time.time()
        for x, y in loader:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad(); nn.functional.cross_entropy(net(x), y).backward(); opt.step(); sched.step()
        print(f"epoch {ep + 1}/{args.epochs} {time.time() - t0:.0f}s", flush=True)
    net.eval(); logits, labels = [], []
    with torch.no_grad():
        for x, y in torch.utils.data.DataLoader(te, 250): logits.append(net(x.to(dev)).float().cpu()); labels.append(y)
    L, y = torch.cat(logits), torch.cat(labels)
    temp = torch.ones(1, requires_grad=True)
    o = torch.optim.LBFGS([temp], lr=0.1, max_iter=60)
    def closure():
        o.zero_grad(); l = nn.functional.cross_entropy(L / temp, y); l.backward(); return l
    o.step(closure)
    p_raw, p_cal = torch.softmax(L, 1), torch.softmax(L / temp.detach(), 1)
    correct = (L.argmax(1) == y).numpy().astype(float)
    conf = p_cal.max(1).values.numpy()
    human_acc = counts[np.arange(10000), y.numpy()] / counts.sum(1)
    np.savez(FEAT, conf=conf, human_acc=human_acc, cls=y.numpy(), ai_correct=correct)
    stats = dict(cnn_test_accuracy=float(correct.mean()), temperature=float(temp.item()), ece_before=ece(p_raw.max(1).values.numpy(), correct),
                 ece_after=ece(conf, correct), mean_ai_confidence=float(conf.mean()), mean_human_accuracy=float(human_acc.mean()),
                 corr_conf_human_acc=float(np.corrcoef(conf, human_acc)[0, 1]), epochs=args.epochs, device=dev,
                 per_class_ai_acc=[float(correct[y.numpy() == k].mean()) for k in range(10)],
                 per_class_human_acc=[float(human_acc[y.numpy() == k].mean()) for k in range(10)])
    json.dump(stats, open("results/cifar10h_dataset_stats.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in stats.items() if not k.startswith("per_class")}), flush=True)


def train_job(a):
    from delegation.train import train_one
    import torch; torch.set_num_threads(1)
    sc, algo, seed = a
    train_one(sc, algo, seed, args.steps, mode="cifar10h", cifar_path=FEAT)


def main():
    if not (args.skip_cnn and os.path.exists(FEAT)): build_features()
    from delegation import make_config
    from delegation.evaluate import evaluate
    from delegation.policies import AlwaysAI, AlwaysHuman, RandomPolicy, ConfidenceThreshold, SB3Policy, tune_threshold
    from delegation.experiments import METRICS
    import pickle
    from stable_baselines3 import DQN, PPO
    seeds = list(range(args.seeds)); scs = ["low", "medium", "high"]
    jobs = [(sc, a, s) for sc in scs for a in ["dqn", "ppo", "linucb"] for s in seeds]
    jobs = [j for j in jobs if not os.path.exists(f"models/cifar_{j[1]}_{j[0]}_cal_s{j[2]}" + (".pkl" if j[1] == "linucb" else ".zip"))]
    print(f"training {len(jobs)} runs", flush=True)
    os.environ["OMP_NUM_THREADS"] = "1"
    with ProcessPoolExecutor(args.jobs) as ex: list(ex.map(train_job, jobs))

    def load(algo, sc, s):
        tag = f"models/cifar_{algo}_{sc}_cal_s{s}"
        if algo == "linucb": return pickle.load(open(tag + ".pkl", "rb"))
        return SB3Policy((DQN if algo == "dqn" else PPO).load(tag, device="cpu"), algo.upper())

    rows, taus = [], {}
    for sc in scs:
        cfg = make_config(sc, mode="cifar10h", cifar_path=FEAT)
        tau = tune_threshold(cfg, lambda c, p, n, s: evaluate(c, p, n, s), episodes=100, seed=7000); taus[sc] = tau.tau
        for b in [AlwaysAI(), AlwaysHuman(), tau, RandomPolicy(0)]:
            rows.append(dict(scenario=sc, method=b.name, seed=-1, **evaluate(cfg, b, args.n_test, 100_000).mean().to_dict()))
        for algo, nm in [("dqn", "DQN"), ("ppo", "PPO"), ("linucb", "LinUCB")]:
            for s in seeds:
                rows.append(dict(scenario=sc, method=nm, seed=s, **evaluate(cfg, load(algo, sc, s), args.n_test, 100_000).mean().to_dict()))
        print("evaluated", sc, flush=True)
    df = pd.DataFrame(rows); df.to_csv("results/cifar10h_per_seed.csv", index=False)
    agg = df.groupby(["scenario", "method"])[METRICS].agg(["mean", "std"]); agg.columns = [f"{m}_{k}" for m, k in agg.columns]
    agg = agg.reset_index().fillna(0.0); agg.to_csv("results/cifar10h_summary.csv", index=False)
    imp = []
    for sc, g in agg.groupby("scenario"):
        base = g[g.method.isin(["Always-AI", "Always-Human", "Confidence-Threshold", "Random"])]
        b = base.loc[base.reward_mean.idxmax()]; d = g[g.method == "DQN"].iloc[0]
        gain = (d.reward_mean - b.reward_mean) / abs(b.reward_mean) * 100
        imp.append(dict(scenario=sc, best_baseline=b.method, baseline_reward=b.reward_mean, dqn_reward=d.reward_mean, reward_gain_pct=gain,
                        baseline_rwe=b.risk_weighted_error_mean, dqn_rwe=d.risk_weighted_error_mean,
                        meets_10pct_target=bool(gain >= 10 and d.risk_weighted_error_mean < b.risk_weighted_error_mean)))
    pd.DataFrame(imp).to_csv("results/cifar10h_o5_check.csv", index=False)
    json.dump(taus, open("results/cifar10h_thresholds.json", "w"))
    crow = []
    for sc in scs:
        for algo in ["dqn", "ppo"]:
            per = []
            for s in seeds:
                c = np.load(f"models/cifar_{algo}_{sc}_cal_s{s}_curve.npy")
                bins = np.linspace(0, c[:, 0].max(), 41); idx = np.digitize(c[:, 0], bins)
                per.append([c[idx == i, 1].mean() if (idx == i).any() else np.nan for i in range(1, 41)])
            per = np.array(per); mid = (bins[:-1] + bins[1:]) / 2
            for i in range(40): crow.append(dict(scenario=sc, algo=algo.upper(), timestep=mid[i], mean=np.nanmean(per[:, i]), std=np.nanstd(per[:, i])))
    pd.DataFrame(crow).to_csv("results/cifar10h_learning_curves.csv", index=False)
    g = np.linspace(0, 1, 21); out = {}
    for sc in scs:
        ms = [load("dqn", sc, s) for s in seeds]
        def grid(fn):
            res = np.zeros((3, 21, 21)); X = np.array([fn(a, b) for a in g for b in g], dtype=np.float32)
            for m in ms:
                A = m.act_batch(X).reshape(21, 21)
                for k in range(3): res[k] += (A == k)
            return (res / len(ms)).tolist()
        out[sc] = {"risk_conf_lowfat": grid(lambda r, p: [0.4, 0.4, r, p, 0.1, 0.1]), "risk_conf_highfat": grid(lambda r, p: [0.4, 0.4, r, p, 0.8, 0.1]),
                   "fat_cx": grid(lambda h, c: [c, 0.4, 0.4, 0.8, h, 0.1]), "fat_cx_lowconf": grid(lambda h, c: [c, 0.4, 0.4, 0.5, h, 0.1])}
    json.dump({"axis": g.tolist(), "grids": out}, open("results/cifar10h_policy_grids.json", "w"))
    print("CIFAR10H DONE", flush=True)


if __name__ == "__main__":
    main()
