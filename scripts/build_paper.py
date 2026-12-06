"""Builds the IEEE-style conference paper (two columns, Times) -> report/IEEE_Paper.docx (+pdf). usage: python scripts/build_paper.py"""
import os, re, subprocess, sys
import pandas as pd
sys.path.insert(0, os.path.join(os.getcwd(), "scripts"))
from docx import Document
from docx.shared import Pt, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_SECTION
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from report_refs import REFS, CITE
try: import report_cifar
except ImportError: report_cifar = None

R_ = "results/"; FIG = "report/figures/"
summ = pd.read_csv(R_ + "summary_metrics.csv"); o5 = pd.read_csv(R_ + "o5_target_check.csv"); sw = pd.read_csv(R_ + "sweeps.csv")
m = lambda sc, mt, col: float(summ[(summ.scenario == sc) & (summ.method == mt)][col].iloc[0])
F = "Times New Roman"
doc = Document(); order = []
sec = doc.sections[0]; sec.page_width, sec.page_height = Inches(8.5), Inches(11); sec.left_margin = sec.right_margin = Inches(0.7); sec.top_margin = Inches(0.75); sec.bottom_margin = Inches(0.9)
st = doc.styles["Normal"]; st.font.name = F; st.font.size = Pt(10); st.element.rPr.rFonts.set(qn("w:eastAsia"), F)


def cols(section, n, space=0.25):
    sp = section._sectPr
    for c in sp.findall(qn("w:cols")): sp.remove(c)
    c = OxmlElement("w:cols"); c.set(qn("w:num"), str(n)); c.set(qn("w:space"), str(int(space * 1440))); sp.append(c)


def cite(*keys):
    out = []
    for k in keys:
        if k not in order: order.append(k)
        out.append(order.index(k) + 1)
    return "[" + ", ".join(str(i) for i in out) + "]"


def run(p, text, size=10, bold=False, italic=False, font=F):
    r = p.add_run(text); r.font.size = Pt(size); r.bold, r.italic = bold, italic; r.font.name = font; r._element.rPr.rFonts.set(qn("w:eastAsia"), font); return r


def rich(p, text, size=10):
    for part in re.split(r"(\*\*.+?\*\*|_.+?_)", text):
        if part.startswith("**") and part.endswith("**"): run(p, part[2:-2], size, bold=True)
        elif part.startswith("_") and part.endswith("_") and len(part) > 2: run(p, part[1:-1], size, italic=True)
        else: run(p, part, size)


def para(text, size=10, align=WD_ALIGN_PARAGRAPH.JUSTIFY, indent=0.17, after=3, before=0, keep=False):
    p = doc.add_paragraph(); pf = p.paragraph_format; pf.space_after = Pt(after); pf.space_before = Pt(before); pf.line_spacing = 1.0; p.alignment = align
    if indent: pf.first_line_indent = Inches(indent)
    if keep: pf.keep_with_next = True
    rich(p, text, size); return p


def h1(text):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_before = Pt(7); p.paragraph_format.space_after = Pt(3); p.paragraph_format.keep_with_next = True
    run(p, text.upper(), 10); return p


def h2(text):
    p = doc.add_paragraph(); p.paragraph_format.space_before = Pt(3); p.paragraph_format.space_after = Pt(2); p.paragraph_format.keep_with_next = True
    run(p, text, 10, italic=True); return p


def eq(text, n):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after = Pt(3)
    run(p, text, 9.5, italic=True); run(p, f"   ({n})", 10); return p


fig_n = [0]; tab_n = [0]


def figure(path, caption, width=3.4):
    fig_n[0] += 1
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after = Pt(1); p.paragraph_format.keep_with_next = True; p.add_run().add_picture(path, width=Inches(width))
    c = doc.add_paragraph(); c.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY; c.paragraph_format.space_after = Pt(5)
    run(c, f"Fig. {fig_n[0]}. ", 8, bold=False); run(c, caption, 8)
    return fig_n[0]


def table(rows, caption, widths=None, size=7.5):
    tab_n[0] += 1; roman = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII"][tab_n[0] - 1]
    c = doc.add_paragraph(); c.alignment = WD_ALIGN_PARAGRAPH.CENTER; c.paragraph_format.space_after = Pt(2); c.paragraph_format.keep_with_next = True
    run(c, f"TABLE {roman}", 8); c2 = doc.add_paragraph(); c2.alignment = WD_ALIGN_PARAGRAPH.CENTER; c2.paragraph_format.space_after = Pt(2); c2.paragraph_format.keep_with_next = True; run(c2, caption.upper(), 8)
    t = doc.add_table(rows=len(rows), cols=len(rows[0])); t.autofit = False
    bd = OxmlElement("w:tblBorders")
    for e in ("top", "bottom", "insideH"):
        x = OxmlElement(f"w:{e}"); x.set(qn("w:val"), "single"); x.set(qn("w:sz"), "4"); x.set(qn("w:space"), "0"); x.set(qn("w:color"), "000000"); bd.append(x)
    t._tbl.tblPr.append(bd)
    total = Inches(3.45)
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            cell = t.cell(i, j); cell.text = ""
            if widths: cell.width = int(total * widths[j] / sum(widths))
            pp = cell.paragraphs[0]; pp.paragraph_format.space_after = Pt(0); pp.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            run(pp, str(v), size, bold=(i == 0))
    if widths:
        for j, w in enumerate(widths): t.columns[j].width = int(total * w / sum(widths))
    sp = doc.add_paragraph(); sp.paragraph_format.space_after = Pt(3)
    return tab_n[0]


class P:  # tiny facade handed to the CIFAR hook
    para = staticmethod(para); h2 = staticmethod(h2); figure = staticmethod(figure); table = staticmethod(table); cite = staticmethod(cite); eq = staticmethod(eq)


f1 = lambda x: f"{x:.1f}"; f3 = lambda x: f"{x:.3f}"; pc = lambda x: f"{100 * x:.0f}%"
gmin, gmax = o5.reward_gain_pct.min(), o5.reward_gain_pct.max()

# ---------------------------------------------------------------- title block (single column)
cols(sec, 1)
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after = Pt(6)
run(p, "Adaptive Human-AI Task Delegation Using Reinforcement Learning with Fatigue- and Risk-Aware Rewards", 20)
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after = Pt(0)
run(p, "Kalla Harsha Vardhan, Gajula Sujan Sagar, and Bharath K P", 11)
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after = Pt(8)
run(p, "Department of Computer Science and Engineering, Amrita School of Computing, Amrita Vishwa Vidyapeetham, Bengaluru, India", 9, italic=True)

abstract_cifar = report_cifar.paper_abstract() if report_cifar and hasattr(report_cifar, "paper_abstract") else ""
abs_text = (f"Abstract—AI systems are accurate on routine inputs but unreliable on unusual or high-stakes ones, while people are slower and lose accuracy as they tire. Deciding who should handle each task is therefore a sequential problem, not a one-shot classification. "
            f"We model delegation as a Markov decision process whose state contains task complexity, urgency, risk, AI confidence, human fatigue and queue length, and whose actions are Human, AI, or AI with Human Review. The reward charges for errors in proportion to risk, for delay in proportion to urgency, and for using a tired human. "
            f"We train DQN, PPO and a LinUCB contextual bandit and compare them with four static policies on 1,000 test shifts of 200 tasks, averaged over five seeds. In a fatigue-aware simulator, DQN earns {gmin:.0f}–{gmax:.0f}% more reward than the best static rule and cuts risk-weighted error by roughly 30% at low, medium and high workload; PPO is as good and steadier, while the bandit overloads the human. "
            + abstract_cifar + " The learned policies use review while the human is fresh, hand work to the AI as fatigue grows, and ask for more AI confidence as risk grows.")
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY; p.paragraph_format.left_indent = Inches(0.3); p.paragraph_format.right_indent = Inches(0.3); p.paragraph_format.space_after = Pt(4)
run(p, abs_text.split("—")[0] + "—", 9, bold=True, italic=True); run(p, abs_text.split("—", 1)[1], 9, bold=True)
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY; p.paragraph_format.left_indent = Inches(0.3); p.paragraph_format.right_indent = Inches(0.3); p.paragraph_format.space_after = Pt(6)
run(p, "Index Terms—", 9, bold=True, italic=True); run(p, "human-AI collaboration, learning to defer, reinforcement learning, fatigue, risk-sensitive reward, calibration", 9, bold=True)

# ---------------------------------------------------------------- body (two columns)
s2 = doc.add_section(WD_SECTION.CONTINUOUS); cols(s2, 2)
h1("I. Introduction")
para(f"Machine learning models now match people on many narrow tasks, yet they remain unreliable on unusual, ambiguous and high-stakes inputs. People are safer on those inputs but are slower, costlier, and less accurate when overloaded. The useful question in a real workflow is not whether the AI is better than the human, but who should handle this task right now. A meta-analysis of 106 experiments found that human-AI teams on average did worse than the better of the two alone {cite('vaccaro')}, so the benefit has to come from allocating work well.")
para(f"Learning to defer (L2D) lets a classifier pass a case to a human {cite('madras', 'mozannar')}, but it decides each case independently and assumes the human is always available at full strength. Workload-aware variants add a capacity cap {cite('alves')}. Neither captures the fact that giving the human many tasks now makes them slower and less accurate later, which links today's decisions to tomorrow's. Reinforcement learning (RL) is a natural tool for such delayed effects.")
para("We study delegation as a sequential decision problem and make four contributions. (1) An MDP with three actions, including AI plus Human Review, and a reward that combines correctness, urgency-weighted delay, risk-weighted error and a fatigue penalty. (2) A Gymnasium environment with a fatigue-dependent human and a calibrated or over-confident AI, and a second mode built from a ResNet-18 and the CIFAR-10H human labels. (3) A five-seed comparison of DQN, PPO and a contextual bandit against four static baselines. (4) An analysis of the learned policies and of their robustness to shifts in workload, risk and calibration.")
h1("II. Related Work")
para(f"Madras et al. {cite('madras')} train a model that may say PASS, and Mozannar and Sontag {cite('mozannar')} give a consistent surrogate loss for it. Raghu et al. {cite('raghu')} and Wilder et al. {cite('wilder')} focus the algorithm on the cases where the human is weak. Bansal et al. {cite('bansal')} argue that models should be optimised for team performance, not stand-alone accuracy. Sequential formulations include a two-layer MDP with a UCB algorithm {cite('meresht')}, options-based triage {cite('straitouri')}, and sequential L2D with model-based RL {cite('joshi')}. DeCCaF {cite('alves')} respects capacity limits with multiple experts. To our knowledge none of these models human fatigue as a state variable that builds and recovers, and none combines it with urgency and risk-weighted cost. The vigilance literature has long documented performance decline over time on task {cite('mackworth', 'warm')}, which motivates our human model. Because the policy may rely on AI confidence, calibration matters; temperature scaling repairs most miscalibration of deep networks {cite('guo')}.")
para(f"Our work differs on four points. First, deferral is sequential: the human's state carries over from task to task. Second, workload is a continuous fatigue variable, not a fixed cap. Third, the cost of an error is weighted by task risk and the cost of delay by urgency. Fourth, the action set contains AI plus Human Review, a form of collaboration that goes beyond pure deferral {cite('leitao')}.")
h1("III. Problem Formulation")
para("A shift consists of T = 200 tasks. The state is s = [c, u, ρ, p, h, q] ∈ [0, 1]⁶: complexity, urgency, risk, AI confidence, human fatigue and normalised queue length. The action a ∈ {Human, AI, Review}, where Review means the AI answers and the human checks. When the human works, fatigue rises with complexity; when the human rests it decays:")
eq("h′ = min(1, h + βc) [Human];  min(1, h + βc/2) [Review];  h(1 − λ) [AI]", 1)
para("with β = 0.035 and λ = 0.04. The AI is correct with probability P_AI = clip(0.97 − 0.75c) and the human with probability P_H = clip(0.92(1 − 0.05c)(1 − 0.35h)). Under Review the answer is right if the AI was right and not spoiled (0.98), or if the AI erred and the reviewer caught it with probability 0.85·P_H. Time per task is 0.05 for the AI and grows with complexity and fatigue for the human; the queue grows when arrivals outpace service. The reward is")
eq("r = w₁·[correct] − w₂·delay·u − w₃·ρ·[error] − w₄·h·[a ∈ {Human, Review}]", 2)
para("with (w₁, w₂, w₃, w₄) = (1, 0.5, 2.5, 0.3). Mistakes on risky tasks cost more, delay costs more on urgent tasks, and using a tired human costs something even when the answer is right. The discount is γ = 0.97.")
figure(FIG + "fig_architecture.png", "Architecture: tasks and team state feed an RL agent that delegates to the human, the AI, or AI + Review; the reward closes the learning loop.", 3.4)
h1("IV. Environment and Data")
h2("A. Synthetic mode")
para("Complexity, urgency and risk are drawn from Beta(2,3), Beta(2,3) and Beta(2,4). AI confidence equals the AI's true accuracy plus Gaussian noise (σ = 0.06), and in the over-confident scenario 0.2 is added without changing the true accuracy. Low, medium and high workload use arrival rates 1.0, 1.8 and 2.6 tasks per time unit.")
table([["Constant", "Value"], ["Shift length T, discount γ", "200 tasks, 0.97"], ["Arrival rate (low/med/high)", "1.0 / 1.8 / 2.6"], ["AI accuracy 0.97 − 0.75c", "AI beats human for c < 0.3"], ["Human accuracy 0.92(1−0.05c)(1−0.35h)", "fresh human: 0.92 to 0.87"], ["Fatigue gain β, recovery λ", "0.035, 0.04"], ["Review: catch, break", "0.85·P_H, 0.02"], ["Reward weights (w₁..w₄)", "1, 0.5, 2.5, 0.3"]], "Environment constants", [3.0, 2.0])
h2("B. CIFAR-10H mode")
para(f"To ground the simulator in real data, we train a ResNet-18 {cite('resnet')} on CIFAR-10 {cite('cifar')}, calibrate its softmax with temperature scaling {cite('guo')}, and use the calibrated maximum probability as AI confidence. CIFAR-10H {cite('peterson')} provides about 511,000 human labels on the 10,000 test images; the share of annotators who chose the true class is that image's human accuracy. The agent never sees pixels: each task is the same six numbers, but two of them now come from a real model and real people. Risk and urgency are assigned per class (vehicles highest, small animals lowest), which is an assumption we state openly.")
h1("V. Methods")
para(f"**DQN** {cite('dqn')} learns Q(s, a) with a 64-64 network, a 50,000-transition replay buffer, a target network updated every 500 steps, and ε decaying from 1 to 0.05. **PPO** {cite('ppo')} uses the same network size and 1,000-step rollouts. Both use Stable-Baselines3 {cite('sb3')}, 100,000 steps, and five seeds. **LinUCB** {cite('linucb')} fits a linear reward model per action and ignores future effects, so it tests whether sequential planning is needed. The static baselines are Always-AI, Always-Human, a confidence threshold with τ tuned on validation shifts, and Random.")
table([["", "DQN", "PPO", "LinUCB"], ["Network", "MLP 64-64", "MLP 64-64", "linear"], ["Learning rate", "1e-3", "3e-4", "–"], ["Batch / rollout", "64", "1000 steps", "online"], ["Buffer / target", "50k / 500", "–", "–"], ["Exploration", "ε 1→0.05", "ent. 0.01", "α = 0.5"], ["Budget", "100k steps", "100k steps", "500 shifts"]], "Agent hyper-parameters", [1.5, 1.4, 1.4, 1.2])
para("Training uses one environment copy, with one shift of 200 tasks per episode. Each (scenario, agent, seed) run takes about one minute on a single CPU core; the full grid of 60 synthetic runs takes about twenty minutes on four cores. The confidence threshold τ is chosen from twelve values on 100 separate validation shifts. At test time agents act greedily (DQN) or with the mode of the policy (PPO).")
h1("VI. Experimental Setup")
para("All methods are evaluated on the same 1,000 test shifts (fixed seeds). We report accuracy, risk-weighted error Σρ·err/Σρ, completion time including queue delay, cumulative reward, deferral rate, and mean and peak fatigue, as mean ± standard deviation over five training seeds. The success target of the project is at least 10% more reward than the best baseline together with a lower risk-weighted error.")
h1("VII. Results")
h2("A. Synthetic environment")
rows = [["Method", "Reward", "Acc.", "RWE", "Peak h"]]
for mt in ["Always-AI", "Always-Human", "Confidence-Threshold", "Random", "LinUCB", "PPO", "DQN"]:
    rows.append([mt.replace("Confidence-Threshold", "Conf.-Thr."), f"{m('medium_cal', mt, 'reward_mean'):.1f} ± {m('medium_cal', mt, 'reward_std'):.1f}", pc(m("medium_cal", mt, "accuracy_mean")), f3(m("medium_cal", mt, "risk_weighted_error_mean")), f"{m('medium_cal', mt, 'peak_fatigue_mean'):.2f}"])
table(rows, "Results at medium workload (5 seeds, 1,000 test shifts)", [2.2, 1.9, 0.9, 0.9, 0.9])
para(f"Table I and Fig. 2 show that the planning agents beat every static rule in all three scenarios. At medium workload DQN reaches {f1(m('medium_cal', 'DQN', 'reward_mean'))} and PPO {f1(m('medium_cal', 'PPO', 'reward_mean'))}, against {f1(m('medium_cal', 'Confidence-Threshold', 'reward_mean'))} for the best static rule. Across scenarios DQN's gain is {gmin:.1f}–{gmax:.1f}% and its risk-weighted error falls from about 0.23 to 0.15–0.16, so the 10% target is met everywhere. Always-Human collapses as workload rises (from {f1(m('low_cal', 'Always-Human', 'reward_mean'))} to {f1(m('high_cal', 'Always-Human', 'reward_mean'))}) because fatigue and queue delay build up, while Always-AI is flat but inaccurate on hard tasks. PPO is slightly better and much steadier across seeds ({m('medium_cal', 'PPO', 'reward_std'):.1f} against {m('medium_cal', 'DQN', 'reward_std'):.1f} standard deviation); two of five DQN seeds at medium workload ended clearly lower.")
figure(FIG + "p_reward.png", "Mean reward per shift in the three workload scenarios (error bars: std over five seeds).", 3.3)
para("Training converged within the budget (Fig. 3). Both algorithms start near 90–97, reach about 115 after 26,000 steps and 120–125 after about 50,000, then flatten. PPO rises slightly faster and ends higher, in line with its lower seed variance.")
figure(FIG + "p_curves.png", "Training curves (mean and std over five seeds).", 3.3)
para(f"The bandit shows why planning matters. LinUCB has the highest accuracy at high workload ({pc(m('high_cal', 'LinUCB', 'accuracy_mean'))}) but defers {pc(m('high_cal', 'LinUCB', 'deferral_rate_mean'))} of tasks to the human, reaches peak fatigue {m('high_cal', 'LinUCB', 'peak_fatigue_mean'):.2f} and leaves the human above the overload threshold for {pc(m('high_cal', 'LinUCB', 'time_overloaded_mean'))} of the shift. DQN and PPO reach similar accuracy ({pc(m('high_cal', 'DQN', 'accuracy_mean'))}, {pc(m('high_cal', 'PPO', 'accuracy_mean'))}) with peak fatigue {m('high_cal', 'DQN', 'peak_fatigue_mean'):.2f} and {m('high_cal', 'PPO', 'peak_fatigue_mean'):.2f}. Fig. 4 follows one shift: the human reaches full fatigue within about 75 tasks under Always-Human and the reward then falls, while DQN keeps fatigue near 0.25.")
figure(FIG + "p_trace.png", "One high-workload shift: human fatigue (left) and cumulative reward (right).", 3.3)
h2("B. What the agent learned")
para("Fig. 5 shows the DQN decision over a grid of task risk and AI confidence. With a fresh human the agent chooses AI + Review nearly everywhere, since review is cheap on fatigue and catches AI errors. With a tired human, most of the grid switches to the AI alone, and review remains only for low confidence, with the boundary moving to higher confidence as risk grows. This is the intended behaviour of a risk- and fatigue-aware policy. The action mix (Fig. 6) confirms that the agents rely mostly on AI and review and use the Human action rarely, while the static rules use a single action or a human-heavy mix.")
figure(FIG + "p_heat.png", "DQN policy at high workload for a fresh (h = 0.1) and a tired (h = 0.8) human.", 3.3)
figure(FIG + "p_action.png", "Share of decisions by action at high workload.", 3.3)
h2("C. Robustness")
sw_ = sw
piv = sw_[sw_.param == "arrival_rate"].pivot(index="value", columns="method", values="reward"); ov = sw_[sw_.param == "overconfidence"].pivot(index="value", columns="method", values="reward")
para(f"Agents trained at medium workload were evaluated under shifted conditions (Fig. 7). Arrival rates up to 2.6 barely change PPO or DQN, but at 3.4 DQN drops to {piv.loc[3.4, 'DQN']:.1f}, slightly below the threshold rule ({piv.loc[3.4, 'Confidence-Threshold']:.1f}), whereas PPO holds {piv.loc[3.4, 'PPO']:.1f}. Over-confidence hurts only the threshold rule ({ov.loc[0.0, 'Confidence-Threshold']:.1f} → {ov.loc[0.3, 'Confidence-Threshold']:.1f}); the learned agents stay flat because their decisions rely on fatigue, risk and review, not on trusting the confidence score.")
SC = {"low_cal": "Low", "medium_cal": "Medium", "high_cal": "High", "medium_over": "Med., over-conf."}
table([["Scenario", "Best baseline", "Gain", "RWE base→DQN"]] + [[SC[r.scenario], "Conf.-Thr.", f"+{r.reward_gain_pct:.1f}%", f"{r.baseline_rwe:.3f}→{r.dqn_rwe:.3f}"] for r in o5.set_index('scenario').loc[['low_cal','medium_cal','high_cal','medium_over']].reset_index().itertuples()], "DQN versus the best static baseline (target: ≥ 10% and lower RWE)", [1.6, 1.4, 0.9, 1.6])
figure(FIG + "p_sweep.png", "Sensitivity of the reward to workload (left) and AI over-confidence (right), with agents trained once at medium workload.", 3.3)
if report_cifar and hasattr(report_cifar, "paper_section"): report_cifar.paper_section(P, m)
h1("VIII. Implementation and Demonstration")
para(f"The environment, agents and evaluation are a small Python package. A Flask {cite('flask')} service loads the trained agents and streams one event per delegated task over Server-Sent Events: the task features, the decisions of the agent and of a baseline replaying the same task stream, the outcome, the running reward, and the agent's action values. A React {cite('react')} dashboard draws these events live as a shift unfolds and also presents the results tables, learning curves, policy heatmaps, sensitivity sweeps and a what-if tool in which a viewer describes one task and sees every agent's decision. A suite of 28 automated tests checks the Gymnasium API, bounds, reproducibility, fatigue dynamics, the reward formula, agreement between batched and sequential evaluation, and the web API.")
figure(FIG + "fig_software_architecture.png", "Software architecture of the demonstration: React dashboard, Flask API with an event stream, and the trained agents.", 3.4)
h1("IX. Discussion and Limitations")
h2("A. Why planning helps")
para("A bandit sees only the reward of the current task. Handing a task to the human almost always looks good for that task, because the human is more accurate on hard ones, and the cost of the fatigue it creates appears later, in the reward of other tasks. DQN and PPO see that cost through the discounted return. The learned behaviour accordingly spends the human's attention where the AI is weakest and rests the human otherwise. The fresh-human heatmap also shows that review is almost always worth its fatigue cost when the human is rested, which a one-step rule would be unlikely to find.")
h2("B. Practical guidance")
para("Three practical points follow. A confidence threshold is easy to deploy but sensitive to calibration; if it must be used, τ should be re-tuned whenever the model changes. A learned policy needs a fatigue estimate, which in practice could come from time on task, error rate or a self-report. And the reward weights should be chosen with the people who bear the cost of mistakes, since they set how much accuracy is traded against workload.")
h2("C. Threats to validity")
para("Three points stand out. Planning matters: a bandit with identical inputs but no foresight overloads the human. The learned policy is readable and sensible, which helps trust. And learned policies are less exposed to a mis-calibrated AI than a confidence rule. The study has limits. The human and AI are simulated, the reward weights and fatigue law are our modelling choices, urgency and risk are assigned per class in the CIFAR-10H mode, a single homogeneous human is modelled, and DQN extrapolated less well than PPO under a large workload shift. On CIFAR-10H the gain over the tuned threshold is small and the 10% target is not met, and those agents were trained for 60,000 steps instead of 100,000. The results show feasibility, not real-world performance. In addition, our reward weights express one particular trade-off; the sweep over risk scale shows the ordering of methods is stable for the range we tried, not for every possible weighting.")
h1("X. Conclusion")
para(f"We formulated human-AI task delegation as an MDP with fatigue, urgency and risk, and showed that DQN and PPO agents trained in a simulator beat the static rules Always-AI, Always-Human, a tuned confidence threshold and Random by {gmin:.0f}–{gmax:.0f}% in reward with a lower risk-weighted error, and beat a contextual bandit that cannot plan around fatigue. On real data (CIFAR-10H) the improvement is small: 0.4–2.5% in reward, with a 15–17% lower risk-weighted error, and the 10% target is not reached. The code, trained agents and a real-time web demonstration are available with the project. Future work includes a human-subject study to fit the fatigue model, multiple humans with different skills, constrained RL with hard limits on risk-weighted error, and other annotated data sets.")
h1("Acknowledgment")
para("The authors thank the project panel and the Department of Computer Science and Engineering, Amrita School of Computing, Bengaluru, for their guidance and support.")
h1("References")
refs = [REFS[CITE[k] - 1] for k in order]
for i, ref in enumerate(refs, 1):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY; p.paragraph_format.space_after = Pt(1.5); p.paragraph_format.left_indent = Inches(0.27); p.paragraph_format.first_line_indent = Inches(-0.27)
    p.paragraph_format.tab_stops.add_tab_stop(Inches(0.27)); run(p, f"[{i}]\t{ref}", 8)

out = "report/IEEE_Paper.docx"; doc.save(out)
subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", "report", out], capture_output=True, timeout=600)
n = len(subprocess.run(["pdftotext", "report/IEEE_Paper.pdf", "-"], capture_output=True, text=True).stdout.split("\f")) - 1
print("paper pages:", n, "refs:", len(refs), "figures:", fig_n[0], "tables:", tab_n[0])
