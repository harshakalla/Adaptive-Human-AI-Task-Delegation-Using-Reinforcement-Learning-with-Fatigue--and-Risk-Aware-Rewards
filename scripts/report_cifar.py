import json
import pandas as pd

RES = "results/"
FIG = "report/figures/"
SC = {"low": "Low workload", "medium": "Medium workload", "high": "High workload"}
ORDER = ["Always-AI", "Always-Human", "Confidence-Threshold", "Random", "LinUCB", "PPO", "DQN"]


def _load():
    st = json.load(open(RES + "cifar10h_dataset_stats.json"))
    s = pd.read_csv(RES + "cifar10h_summary.csv")
    o5 = pd.read_csv(RES + "cifar10h_o5_check.csv")
    th = json.load(open(RES + "cifar10h_thresholds.json"))
    return st, s, o5, th


def data():
    return {"abstract_cifar": paper_abstract()}


def _best(s, sc):
    d = s[(s.scenario == sc) & (s.method != "Random")].sort_values("reward_mean", ascending=False)
    return d.iloc[0]


def _g(s, sc, mt, col):
    return float(s[(s.scenario == sc) & (s.method == mt)][col].iloc[0])


def section(R, D):
    st, s, o5, th = _load()
    R.h1("Experiment on CIFAR-10H")
    R.p("The synthetic study shows that the method works when the human and the AI follow formulas that we wrote. To check that the findings do not depend only on those formulas, we repeated the experiment in the CIFAR-10H mode of the environment. Here the AI confidence comes from a trained image classifier, and the human accuracy of every task comes from the labels of real annotators. The simulator still generates the arrival process, the fatigue dynamics, and the urgency and risk of each task.")
    R.h2("Dataset and classifier")
    R.p(f"We trained a ResNet-18 on the 50,000 CIFAR-10 training images for {st['epochs']} epochs on the Apple GPU of a MacBook Air (PyTorch MPS backend). On the 10,000 test images it reaches an accuracy of {100 * st['cnn_test_accuracy']:.2f}%. The fitted temperature is T = {st['temperature']:.3f}, and it lowers the expected calibration error from {st['ece_before']:.4f} to {st['ece_after']:.4f}. The mean calibrated confidence is {st['mean_ai_confidence']:.3f}, close to the accuracy, as expected after calibration. The mean human accuracy, computed as the share of annotators who chose the true class of each image, is {st['mean_human_accuracy']:.3f}.")
    cls = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
    rows = [["Class", "ResNet-18 accuracy", "Human accuracy"]] + [[c.capitalize(), f"{a:.3f}", f"{h:.3f}"] for c, a, h in zip(cls, st["per_class_ai_acc"], st["per_class_human_acc"])]
    R.table(rows, "Per-class accuracy of the classifier and of the CIFAR-10H annotators on the 10,000 test images", colw=[2.4, 2.4, 2.4], size=10)
    worst_ai = cls[min(range(10), key=lambda i: st["per_class_ai_acc"][i])]
    worst_h = cls[min(range(10), key=lambda i: st["per_class_human_acc"][i])]
    R.p(f"The two sources of error differ. The classifier is weakest on the class {worst_ai} ({min(st['per_class_ai_acc']):.3f}), whereas the annotators are weakest on the class {worst_h} ({min(st['per_class_human_acc']):.3f}). The correlation between the calibrated confidence and the human accuracy of an image is only {st['corr_conf_human_acc']:.2f}, so a low-confidence image is only mildly more likely to be hard for people as well. This weak link is what leaves room for a delegation policy that looks at more than the confidence.")
    R.figure(FIG + "fig_c_dataset.png", "Left: per-class accuracy of the classifier and of the annotators. Right: expected calibration error before and after temperature scaling.", 6.0)
    R.figure(FIG + "fig_c_scatter.png", "Left: calibrated AI confidence against human accuracy for 3,000 test images. Right: distributions of human accuracy and AI confidence.", 6.0)
    R.h2("Training setup and results")
    R.p("The agents use the same hyper-parameters as before, but each DQN and PPO agent was trained for 60,000 steps instead of 100,000, and five seeds were used. Risk and urgency are not part of CIFAR-10H, so each class received a fixed value in env.py (an assumption). The threshold baseline was tuned on 100 validation shifts, and every method was then tested on 1,000 new shifts of 200 tasks. The tuned threshold is " + f"{th['medium']:.3f}" + " at all three workloads. Because the threshold baseline and the always-AI and always-human rules are deterministic, their standard deviations over seeds are zero.")
    for sc in ["low", "medium", "high"]:
        rows = [["Method", "Reward", "Accuracy", "Risk-weighted error", "Deferral rate"]]
        for mt in ORDER:
            r = s[(s.scenario == sc) & (s.method == mt)].iloc[0]
            rows.append([mt, f"{r.reward_mean:.1f} ± {r.reward_std:.1f}", f"{r.accuracy_mean:.3f}", f"{r.risk_weighted_error_mean:.3f}", f"{r.deferral_rate_mean:.2f}"])
        R.table(rows, f"CIFAR-10H results at {SC[sc].lower()} (mean ± standard deviation over five training seeds)", colw=[2.4, 1.7, 1.3, 1.9, 1.4], size=10)
    R.figure(FIG + "fig_c_reward_bars.png", "Mean reward per shift on CIFAR-10H for the three workloads. Error bars show the standard deviation over five training seeds.", 6.3)
    R.figure(FIG + "fig_c_curves.png", "Learning curves of DQN and PPO on CIFAR-10H.", 6.3)
    R.h2("Comparison with the best baseline")
    rows = [["Workload", "Best baseline", "Baseline reward", "DQN reward", "Gain", "Risk-wtd error (baseline → DQN)", "Target met"]]
    for r in o5.set_index("scenario").loc[["low", "medium", "high"]].reset_index().itertuples():
        rows.append([SC[r.scenario], r.best_baseline, f"{r.baseline_reward:.1f}", f"{r.dqn_reward:.1f}", f"+{r.reward_gain_pct:.1f}%", f"{r.baseline_rwe:.3f} → {r.dqn_rwe:.3f}", "Yes" if r.meets_10pct_target else "No"])
    R.table(rows, "CIFAR-10H: DQN versus the best static baseline", colw=[2.0, 2.1, 1.3, 1.2, 0.9, 2.2, 0.9], size=8.5)
    gl, gm, gh = [float(o5[o5.scenario == k].reward_gain_pct.iloc[0]) for k in ("low", "medium", "high")]
    rl = [(1 - r.dqn_rwe / r.baseline_rwe) * 100 for r in o5.itertuples()]
    R.p(f"The 10% target of the proposal is not met on CIFAR-10H. DQN earns {gl:.1f}%, {gm:.1f}% and {gh:.1f}% more reward than the tuned confidence threshold at low, medium and high workload. The risk-weighted error is lower than the threshold's in all three cases, by {min(rl):.0f}% to {max(rl):.0f}%, and the accuracy is higher (about {100 * _g(s, 'medium', 'DQN', 'accuracy_mean'):.1f}% against {100 * _g(s, 'medium', 'Confidence-Threshold', 'accuracy_mean'):.1f}%). So the learned policy still does better than the best fixed rule, but the margin in reward is small.")
    bl, bm, bh = _best(s, "low"), _best(s, "medium"), _best(s, "high")
    R.p(f"The ranking among the learned agents is not stable. At low workload PPO has the highest mean reward ({bl.reward_mean:.1f} by {bl.method}), at medium workload LinUCB does ({bm.reward_mean:.1f} by {bm.method}), and at high workload DQN does ({bh.reward_mean:.1f} by {bh.method}). The differences among DQN, PPO and LinUCB are of the size of their seed-to-seed spread (see the figure below), so these results do not show that one learned agent is better than another on this data. This differs from the synthetic study, where LinUCB overloaded the human and ended clearly behind. With real confidences the bandit performs well at medium workload, and the high variance of its high-workload result ({_g(s, 'high', 'LinUCB', 'reward_std'):.1f}) shows that it is not reliable across seeds.")
    R.figure(FIG + "fig_c_seed_spread.png", "Reward of LinUCB, PPO and DQN over the five training seeds on CIFAR-10H (medium workload).", 4.6)
    R.p(f"One result deserves an explanation. Always-Human reaches an accuracy of only {_g(s, 'low', 'Always-Human', 'accuracy_mean'):.3f}, although the annotators are correct on {100 * st['mean_human_accuracy']:.1f}% of the images. The reason is fatigue in our model: when a single person handles every task, the mean fatigue rises to about {_g(s, 'low', 'Always-Human', 'mean_fatigue_mean'):.2f} and the peak to about {_g(s, 'low', 'Always-Human', 'peak_fatigue_mean'):.2f}, and the human accuracy falls with it. The fatigue dynamics are part of our simulator and not part of CIFAR-10H, so this number describes the simulated worker and not the annotators.")
    R.p("We did not run an experiment that isolates why the gain is smaller here than in the synthetic mode. Two features of the data are consistent with it. The classifier is well calibrated (an expected calibration error of 0.008) and is accurate on most classes, so a single threshold on the confidence already separates easy from hard tasks well. In addition, the human accuracy in CIFAR-10H is high on most images, so there is less to gain from choosing the right person. We state these as likely reasons and not as findings.")
    R.figure(FIG + "fig_c_action_mix.png", "Share of Human, AI and AI + Review decisions chosen by each method on CIFAR-10H (one trained seed per workload).", 6.3)
    R.h2("Policy learned on CIFAR-10H")
    R.figure(FIG + "fig_c_heatmaps.png", "Decisions of the DQN agent on CIFAR-10H as a function of AI confidence and human fatigue.", 6.3)


def conclusion(R, D):
    st, s, o5, th = _load()
    gl, gm, gh = [float(o5[o5.scenario == k].reward_gain_pct.iloc[0]) for k in ("low", "medium", "high")]
    R.p(f"We repeated the study with a ResNet-18 trained on CIFAR-10 ({100 * st['cnn_test_accuracy']:.1f}% test accuracy) and the annotator labels of CIFAR-10H. In this real-data mode DQN still beats the best static rule in reward and in risk-weighted error, but only by {gl:.1f}%, {gm:.1f}% and {gh:.1f}% at low, medium and high workload, so the 10% target of the proposal is met in the synthetic scenarios and not met on CIFAR-10H. The learned agents are within their seed-to-seed variation of each other on this data.")


def paper_abstract():
    st, s, o5, th = _load()
    gl, gm, gh = [float(o5[o5.scenario == k].reward_gain_pct.iloc[0]) for k in ("low", "medium", "high")]
    return f"On real data (a ResNet-18 on CIFAR-10 with CIFAR-10H annotator accuracies) the margin shrinks to {gl:.1f}%, {gm:.1f}% and {gh:.1f}% and the 10% target is not reached, although the risk-weighted error stays lower."


def paper_section(P, m):
    st, s, o5, th = _load()
    P.h2("") if False else None
    # called after the synthetic results, inside Section VII
    P.h2("D. Results on CIFAR-10H")
    P.para(f"The ResNet-18 reaches {100 * st['cnn_test_accuracy']:.2f}% test accuracy after {st['epochs']} epochs; temperature scaling (T = {st['temperature']:.2f}) lowers the calibration error from {st['ece_before']:.4f} to {st['ece_after']:.4f}. Mean human accuracy is {st['mean_human_accuracy']:.3f}, and its correlation with the calibrated confidence is {st['corr_conf_human_acc']:.2f}. Agents were trained for 60,000 steps with five seeds and tested on 1,000 shifts.")
    rows = [["Workload", "Conf.-Thr.", "LinUCB", "PPO", "DQN", "Gain"]]
    for sc in ["low", "medium", "high"]:
        g = float(o5[o5.scenario == sc].reward_gain_pct.iloc[0])
        rows.append([SC[sc].split()[0], f"{_g(s, sc, 'Confidence-Threshold', 'reward_mean'):.1f}", f"{_g(s, sc, 'LinUCB', 'reward_mean'):.1f}", f"{_g(s, sc, 'PPO', 'reward_mean'):.1f}", f"{_g(s, sc, 'DQN', 'reward_mean'):.1f}", f"+{g:.1f}%"])
    P.table(rows, "Mean reward on CIFAR-10H (gain of DQN over the threshold rule)", [1.0, 1.0, 0.9, 0.9, 0.9, 0.9])
    rl = [(1 - r.dqn_rwe / r.baseline_rwe) * 100 for r in o5.itertuples()]
    P.para(f"DQN stays ahead of the tuned threshold, but the gain is far below the 10% target. Its risk-weighted error is {min(rl):.0f}–{max(rl):.0f}% lower. PPO is best at low workload and LinUCB at medium workload, and the gaps among the three learned agents are comparable to their variation over seeds, so we do not claim that one of them is better on this data.")
    P.figure(FIG + "p_c_reward.png", "Reward on CIFAR-10H at three workloads (mean and standard deviation over five seeds).", 3.3)

    cls = ["Airplane", "Automobile", "Bird", "Cat", "Deer", "Dog", "Frog", "Horse", "Ship", "Truck"]
    rows = [["Class", "ResNet", "Human"]] + [[c, f"{a:.3f}", f"{h:.3f}"] for c, a, h in list(zip(cls, st["per_class_ai_acc"], st["per_class_human_acc"]))]
    P.table(rows, "Per-class accuracy of the classifier and of the annotators", [1.4, 1.0, 1.0])
    P.para(f"The classifier is weakest on cats ({min(st['per_class_ai_acc']):.3f}), whereas the annotators are weakest on deer ({min(st['per_class_human_acc']):.3f}). Because the correlation between confidence and human accuracy is low ({st['corr_conf_human_acc']:.2f}), a rule that looks only at confidence ignores much of what decides who should handle an image. The classifier was trained for {st['epochs']} epochs on the GPU of a laptop (Apple MPS); the agents were trained on CPU.")
    P.figure(FIG + "fig_c_scatter.png", "Calibrated AI confidence against human accuracy (left) and their distributions (right) on the CIFAR-10H test images.", 3.4)
    gl, gm, gh = [float(o5[o5.scenario == k].reward_gain_pct.iloc[0]) for k in ("low", "medium", "high")]
    P.para(f"Always-Human reaches only {_g(s, 'low', 'Always-Human', 'accuracy_mean'):.3f} accuracy although the annotators are right on {100 * st['mean_human_accuracy']:.1f}% of the images, because in our model a person who handles every task becomes tired (mean fatigue {_g(s, 'low', 'Always-Human', 'mean_fatigue_mean'):.2f}). This number describes the simulated worker, not the annotators. The spread over seeds is larger for DQN at medium workload (std {_g(s, 'medium', 'DQN', 'reward_std'):.1f}) than for PPO ({_g(s, 'medium', 'PPO', 'reward_std'):.1f}) and LinUCB ({_g(s, 'medium', 'LinUCB', 'reward_std'):.1f}), and LinUCB is unstable at high workload (std {_g(s, 'high', 'LinUCB', 'reward_std'):.1f}). We did not isolate why the margin is smaller than in the synthetic mode. The calibrated classifier is accurate and the annotators are accurate on most images, so a tuned threshold already captures much of the available gain, but we have not tested this explanation.")
    P.figure(FIG + "fig_c_curves.png", "Learning curves of DQN and PPO on CIFAR-10H (60,000 steps).", 3.4)
