"""Builds the final-review deck from the approval deck's template + results/*.csv.
usage: python scripts/build_ppt.py <old_deck.pptx> <out.pptx>"""
import copy, json, sys, io, os
sys.path.insert(0, os.getcwd())
import pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from pptx import Presentation
from pptx.util import Emu, Pt
from pptx.dml.color import RGBColor
from pptx.chart.data import CategoryChartData, XyChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_TICK_LABEL_POSITION
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

OLD, OUT = sys.argv[1], sys.argv[2]
R = "results/"
CRIM, BLUE, LBLUE, PINK, INK = RGBColor(0xA3, 0x1F, 0x34), RGBColor(0x2F, 0x5D, 0xA8), RGBColor(0xE8, 0xEF, 0xFA), RGBColor(0xFB, 0xEC, 0xEE), RGBColor(0x22, 0x22, 0x22)
FONT = "Times New Roman"
summ = pd.read_csv(R + "summary_metrics.csv"); o5 = pd.read_csv(R + "o5_target_check.csv"); sw = pd.read_csv(R + "sweeps.csv"); lc = pd.read_csv(R + "learning_curves.csv")
S = lambda sc, m, col: float(summ[(summ.scenario == sc) & (summ.method == m)][col].iloc[0])
METHODS = ["Always-AI", "Always-Human", "Confidence-Threshold", "Random", "LinUCB", "PPO", "DQN"]

prs = Presentation(OLD)
src = list(prs.slides)
layout = src[1].slide_layout
KEEP = {0: "title", 2: "problem", 6: "gap", 9: "mdp", 8: "arch", 11: "algos", 18: "thanks"}  # 0-based old slide idx

def txt(tf, text, size=14, bold=False, color=INK, align=None):
    tf.text = ""; p = tf.paragraphs[0]; r = p.add_run(); r.text = text
    r.font.size = Pt(size); r.font.bold = bold; r.font.name = FONT; r.font.color.rgb = color
    if align: p.alignment = align
    return p

def new_slide(title, notes=None):
    s = prs.slides.add_slide(layout)
    for ph in list(s.placeholders):
        if ph.placeholder_format.type == 1:
            ph.left, ph.top, ph.width, ph.height = Emu(953589), Emu(1463040), Emu(7315200), Emu(731520)
            txt(ph.text_frame, title, 30, False, INK, PP_ALIGN.CENTER)
        elif ph.placeholder_format.type == 2: ph._element.getparent().remove(ph._element)
    if notes: s.notes_slide.notes_text_frame.text = notes
    return s

def bullets(s, items, x=731520, y=2200000, w=7680960, h=3600000, size=14):
    tb = s.shapes.add_textbox(Emu(x), Emu(y), Emu(w), Emu(h)); tf = tb.text_frame; tf.word_wrap = True
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        bold, t = (it[0], it[1]) if isinstance(it, tuple) else (False, it)
        r = p.add_run(); r.text = "•  " + t; r.font.size = Pt(size); r.font.name = FONT; r.font.bold = bold; r.font.color.rgb = INK; p.space_after = Pt(7)
    return tb

def box(s, x, y, w, h, title, body, fill=PINK, size=11):
    b = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Emu(x), Emu(y), Emu(w), Emu(h)); b.fill.solid(); b.fill.fore_color.rgb = fill; b.line.fill.background()
    tf = b.text_frame; tf.word_wrap = True; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]; r = p.add_run(); r.text = title; r.font.bold = True; r.font.size = Pt(size + 1); r.font.name = FONT; r.font.color.rgb = INK
    p2 = tf.add_paragraph(); r = p2.add_run(); r.text = body; r.font.size = Pt(size); r.font.name = FONT; r.font.color.rgb = INK
    return b

def table(s, rows, x, y, w, colw, size=10, rowh=300000):
    t = s.shapes.add_table(len(rows), len(rows[0]), Emu(x), Emu(y), Emu(w), Emu(rowh * len(rows))).table
    tot = sum(colw)
    for j, cw in enumerate(colw): t.columns[j].width = Emu(int(w * cw / tot))
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            c = t.cell(i, j); c.fill.solid(); c.fill.fore_color.rgb = CRIM if i == 0 else (LBLUE if i % 2 == 0 else RGBColor(255, 255, 255))
            c.margin_top = c.margin_bottom = Emu(27432); c.vertical_anchor = MSO_ANCHOR.MIDDLE
            txt(c.text_frame, str(v), size, i == 0, RGBColor(255, 255, 255) if i == 0 else INK, PP_ALIGN.LEFT)
    return t

def style_chart(ch, legend=True, size=10):
    ch.font.size = Pt(size); ch.font.name = FONT
    ch.has_legend = legend
    if legend: ch.legend.position = XL_LEGEND_POSITION.BOTTOM; ch.legend.include_in_layout = False

# ---------------------------------------------------------------- new slides
slides = {}
s = new_slide("Objectives and Status", "Say: these are the seven things we promised in the proposal. All seven are done. The two that matter scientifically are O3, comparing DQN with PPO and the bandit, and O5, beating the best simple rule by at least 10 percent. Both were tested with five random seeds, which means we trained each agent five times from scratch to make sure a lucky run does not fool us.")
rows = [["#", "Objective", "Status / evidence"],
        ["O1", "Gymnasium environment, 5 task features, simulated human and AI", "Done: passes Gymnasium env checker; low / medium / high workload + over-confident AI"],
        ["O2", "MDP with correctness, delay, risk and workload reward", "Done: tunable weights w1..w4, 200-task shifts, γ = 0.97"],
        ["O3", "DQN vs PPO vs LinUCB", "Done: 5 seeds × 3 scenarios, learning curves"],
        ["O4", "Four baselines on the same 1,000-episode test set", "Done: Always-AI, Always-Human, Confidence-Threshold (τ tuned), Random"],
        ["O5", "Beat best baseline by ≥ 10% reward", f"Met in simulator: DQN +{o5.reward_gain_pct.min():.0f}% to +{o5.reward_gain_pct.max():.0f}% in all 4 scenarios. Not met on CIFAR-10H (+0.4% to +2.5%)"],
        ["O6", "Policy heatmaps and ≥ 3 sweeps", "Done: 4 heatmaps per scenario; 4 sensitivity sweeps"],
        ["O7", "Dashboard and report", "Done: React + Flask live demo (real-time decisions) and this report"]]
table(s, rows, 640080, 2103120, 7863840, [0.5, 4, 5], 10, 420000); slides["obj"] = s

s = new_slide("Simulation Environment (as Implemented)", "This is the simulated world the agent practises in. Everything is configurable in one config class.")
bullets(s, [(True, "Task stream: each task has complexity, urgency, risk (Beta distributions) and an AI confidence score"),
            "AI accuracy = 0.97 − 0.75 × complexity; confidence = accuracy + noise (+0.2 when over-confident)",
            "Human accuracy = 0.92 × (1 − 0.05·complexity) × (1 − 0.35·fatigue); human time grows with fatigue",
            "Fatigue: rises by 0.035 × complexity when the human works (half for Review), recovers 4% per step when resting",
            "AI + Review: human catches 85% of AI mistakes (× human accuracy) at about half the human effort",
            "Backlog grows when the human is slow versus the arrival rate: low 1.0, medium 1.8, high 2.6 tasks per time unit",
            "Reward weights: correct 1.0, delay×urgency 0.5, risk×error 2.5, fatigue 0.3"], size=13, y=2150000)
slides["env"] = s

s = new_slide("Training Setup", "Training is cheap here: small networks and a small state. Every number in the results is averaged over five random seeds.")
table(s, [["Item", "Setting"],
          ["DQN", "MLP 64-64, lr 1e-3, buffer 50k, batch 64, target update 500, ε 1.0 → 0.05, γ = 0.97"],
          ["PPO", "MLP 64-64, lr 3e-4, 1,000 steps per update, entropy 0.01, γ = 0.97"],
          ["LinUCB", "Disjoint linear model per action, α = 0.5, 300 shifts of online learning"],
          ["Budget", "100,000 environment steps (500 shifts) per run, CPU only, about 1 minute per run"],
          ["Runs", "3 workload scenarios × 5 seeds × 3 agents, plus over-confident AI (medium): 60 runs"],
          ["Testing", "1,000 held-out shifts of 200 tasks; same task streams for every method"],
          ["Threshold baseline", "τ tuned on separate validation shifts"]], 640080, 2150000, 7863840, [1.3, 6], 11, 440000)
slides["train"] = s

# results charts (high workload)
s = new_slide("Results: Reward and Risk (Simulator)", "Left: total reward per 200-task shift, higher is better. Right: share of risk-weighted errors, lower is better. RL agents lead on both.")
for k, (col, ttl, x) in enumerate([("reward_mean", "Mean reward per shift ↑", 420000), ("risk_weighted_error_mean", "Risk-weighted error ↓", 4600000)]):
    cd = CategoryChartData(); cd.categories = METHODS; cd.add_series(ttl, [round(S("high_cal", m, col), 3) for m in METHODS])
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Emu(x), Emu(2200000), Emu(4100000), Emu(3500000), cd); ch = gf.chart
    style_chart(ch, False, 9); ch.has_title = True; ch.chart_title.text_frame.text = ttl; ch.chart_title.text_frame.paragraphs[0].runs[0].font.size = Pt(12)
    ch.category_axis.tick_label_position = XL_TICK_LABEL_POSITION.LOW
    ser = ch.plots[0].series[0]; ser.format.fill.solid(); ser.format.fill.fore_color.rgb = BLUE
    for i, m in enumerate(METHODS):
        if m in ("DQN", "PPO"): pt = ser.points[i]; pt.format.fill.solid(); pt.format.fill.fore_color.rgb = CRIM
slides["res1"] = s

s = new_slide("Results: DQN vs Baseline (Simulator)", "Target was at least 10% more reward and lower risk-weighted error than the best fixed rule. Met in all four scenarios.")
SCN = {"low_cal": "Low workload", "medium_cal": "Medium workload", "high_cal": "High workload", "medium_over": "Medium, over-confident AI"}
rows = [["Scenario", "Best baseline", "Baseline reward", "DQN reward", "Gain", "Risk-wtd error", "Met"]]
for _, r in o5.iterrows(): rows.append([SCN[r.scenario], r.best_baseline, f"{r.baseline_reward:.1f}", f"{r.dqn_reward:.1f}", f"+{r.reward_gain_pct:.1f}%", f"{r.baseline_rwe:.3f} → {r.dqn_rwe:.3f}", "Yes" if r.meets_10pct_target else "No"])
table(s, rows, 640080, 2150000, 7863840, [2.2, 2.2, 1.4, 1.2, 1, 2, 0.7], 11, 430000)
ppo = S("medium_cal", "PPO", "reward_mean"); lin = S("medium_cal", "LinUCB", "deferral_rate_mean")
bullets(s, [f"PPO is on par with or slightly better than DQN (medium: {ppo:.0f} vs {S('medium_cal','DQN','reward_mean'):.0f}) and steadier across seeds",
            f"LinUCB sends {lin*100:.0f}% of tasks to the human, so fatigue builds up; planning ahead (DQN/PPO) earns more"], x=731520, y=4500000, h=1200000, size=12)
slides["res2"] = s

s = new_slide("Learning Curves (Medium Workload)", "Reward per training shift as the agent practises. Both curves rise and flatten, so training converged.")
xy = XyChartData()
for a in ["DQN", "PPO"]:
    ser = xy.add_series(a)
    for _, r in lc[(lc.scenario == "medium") & (lc.algo == a)].iterrows(): ser.add_data_point(r.timestep, round(r["mean"], 1))
gf = s.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER_LINES_NO_MARKERS, Emu(731520), Emu(2200000), Emu(7680960), Emu(3500000), xy); style_chart(gf.chart, True, 10)
gf.chart.series[0].format.line.color.rgb = CRIM; gf.chart.series[1].format.line.color.rgb = BLUE
gf.chart.category_axis.has_title = True; gf.chart.category_axis.axis_title.text_frame.text = "Training steps"; gf.chart.value_axis.has_title = True; gf.chart.value_axis.axis_title.text_frame.text = "Episode reward"
slides["curves"] = s

# heatmaps
g = json.load(open(R + "policy_grids.json")); ax = np.array(g["axis"]); cm = ListedColormap(["#d95f02", "#1b9e77", "#7570b3"])
fig, axs = plt.subplots(1, 2, figsize=(9, 4.2))
for a, (k, t) in zip(axs, [("risk_conf_lowfat", "Fresh human (fatigue 0.1)"), ("risk_conf_highfat", "Tired human (fatigue 0.8)")]):
    top = np.array(g["grids"]["high"][k]).argmax(0); a.imshow(top, origin="lower", cmap=cm, vmin=0, vmax=2, extent=[0, 1, 0, 1], aspect="auto"); a.set_title(t, fontsize=12); a.set_xlabel("AI confidence"); a.set_ylabel("Task risk")
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=c, label=l) for c, l in zip(["#d95f02", "#1b9e77", "#7570b3"], ["Human", "AI", "AI + Review"])], loc="lower center", ncol=3, frameon=False)
fig.tight_layout(rect=[0, 0.07, 1, 1]); buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=160); buf.seek(0)
s = new_slide("What the Agent Learned (High Workload)", "Each colour shows which option the agent picks for that kind of task. When the human is fresh it uses AI + Review a lot; when the human is tired it moves work to the AI.")
s.shapes.add_picture(buf, Emu(1300000), Emu(2100000), width=Emu(6500000))
tb = bullets(s, ["Fresh human: nearly everything goes to AI + Review (cheap on fatigue, catches AI mistakes)", "Tired human: most tasks shift to the AI; review is kept for the riskier ones"], y=5150000, h=800000, size=12)
slides["policy"] = s

s = new_slide("Sensitivity: Changing the Workload", "Agents were trained at medium workload, then tested with a heavier or lighter task flow. Human-heavy rules collapse as workload grows; the RL agents stay on top.")
d = sw[sw.param == "arrival_rate"]; cd = CategoryChartData(); vals = sorted(d.value.unique()); cd.categories = [str(v) for v in vals]
for m in ["DQN", "PPO", "LinUCB", "Confidence-Threshold", "Always-AI", "Always-Human"]: cd.add_series(m, [round(float(d[(d.value == v) & (d.method == m)].reward.iloc[0]), 1) for v in vals])
gf = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Emu(731520), Emu(2200000), Emu(7680960), Emu(3500000), cd); style_chart(gf.chart, True, 10)
gf.chart.category_axis.has_title = True; gf.chart.category_axis.axis_title.text_frame.text = "Task arrival rate"; gf.chart.value_axis.has_title = True; gf.chart.value_axis.axis_title.text_frame.text = "Mean reward per shift"
slides["sens"] = s

s = new_slide("Web Application: How It Works", "This is what I demo live: press Start, watch each task arrive, see which option the agent chooses and why, and watch reward and fatigue against a baseline on the same tasks.")
box(s, 640080, 2200000, 1850000, 800000, "React dashboard", "live charts, decision feed", LBLUE)
box(s, 3250000, 2200000, 1850000, 800000, "Flask API", "SSE stream, one event per task", LBLUE)
box(s, 5860000, 2200000, 2650000, 800000, "Trained agents + environment", "DQN, PPO, LinUCB, baselines", PINK)
for x in (2490080, 5100000):
    c = s.shapes.add_connector(1, Emu(x), Emu(2600000), Emu(x + 760000), Emu(2600000)); c.line.color.rgb = INK; c.line.width = Pt(1.5)
bullets(s, [(True, "Live demo: choose workload, AI calibration, agent and baseline; 200-task shift streams in real time"),
            "'Why?' panel shows the action values (DQN) or probabilities (PPO) behind each decision",
            "Side-by-side comparison: cumulative reward, accuracy, human share and fatigue vs a baseline on identical tasks",
            "Results, learning curves, learned-policy heatmaps and sensitivity sweeps from the experiments",
            "What-if tool: design any task and see every agent's choice"], y=3250000, h=2600000, size=13)
slides["ui"] = s

s = new_slide("Conclusion and Limitations", "Plain-language summary: a learned policy that watches fatigue and risk beats fixed rules. The honest caveat is that the humans and AI are simulated.")
box(s, 640080, 2250000, 3800000, 3400000, "Conclusion", f"Delegation was modelled as a sequential MDP with fatigue, urgency and risk.\n\nIn the simulator DQN and PPO beat every fixed rule: +{o5.reward_gain_pct.min():.0f}% to +{o5.reward_gain_pct.max():.0f}% reward and 29–37% lower risk-weighted error.\n\nPlanning ahead matters: the bandit (no planning) overloads the human.\n\nA live web demo and open-source code are delivered.", PINK, 12)
box(s, 4700000, 2250000, 3800000, 3400000, "Limitations and future work", "Humans and AI are simulated: shows feasibility, not real-world performance.\n\nReward weights are value judgements, stated openly and tunable.\n\nOn CIFAR-10H the gain over the best baseline is only +0.4% to +2.5%, so the 10% target is not met on real data.\n\nNext: real human-subject study, learned human model from data, multiple humans and shift schedules.", LBLUE, 12)
slides["concl"] = s


# ---------------------------------------------------------------- extra explanation slides
import os, json
from delegation import DelegationEnv, make_config as _mk
ENVX = DelegationEnv(_mk("medium")); cfgx = ENVX.cfg
def _example():
    c, u, rho, h = 0.6, 0.8, 0.9, 0.7; aa = ENVX._ai_acc(c); ha = ENVX._human_acc(c, h); th = 0.25 + 0.25 * c + 0.4 * h
    w = cfgx.weights; out = {}
    for nm, p_ok, t, uses in [("Human", ha, th, 1), ("AI", aa, 0.05, 0), ("AI + Review", aa * (1 - cfgx.review_break) + (1 - aa) * cfgx.review_catch * ha, 0.05 + 0.5 * th, 1)]:
        out[nm] = (p_ok, w.w1 * p_ok - w.w2 * t * u - w.w3 * rho * (1 - p_ok) - w.w4 * h * uses)
    return out
EX = _example()

s = new_slide("The Idea in Plain Words", "Think of a hospital ward with a very fast but sometimes careless assistant, the AI, and a careful but tiring nurse, the human. Every few minutes a new case arrives. Some are easy, some are risky. You can give the case to the assistant, to the nurse, or let the assistant answer and have the nurse double check. If the nurse handles everything she gets exhausted and slow. If the assistant handles everything he makes mistakes on the hard ones. We teach a program to make that call for each case, by practising thousands of shifts in a simulator and getting points for good outcomes. That is reinforcement learning.")
box(s, 640080, 2200000, 2500000, 1250000, "Human", "accurate, but slow and gets tired as the shift goes on", RGBColor(0xFB, 0xEC, 0xEE), 12)
box(s, 3320000, 2200000, 2500000, 1250000, "AI", "instant, never tired, but unreliable on hard cases", LBLUE, 12)
box(s, 6000000, 2200000, 2500000, 1250000, "AI + Review", "AI answers, human checks: fewer mistakes for half the effort", RGBColor(0xF1, 0xEE, 0xF8), 12)
bullets(s, [(True, "The agent looks at: task difficulty, urgency, risk, AI confidence, how tired the human is, how many tasks are waiting"), "It picks one of the three options, then gets points: right answer, little delay, no costly mistakes, no overworked human", "After thousands of simulated shifts it learns who should get which task, and when to let the human rest"], y=3700000, h=2100000, size=13)
slides["idea"] = s

s = new_slide("Worked Example: Why Review Wins Here", "Walk through the numbers. A hard, urgent, high-risk task arrives: complexity 0.6, urgency 0.8, risk 0.9, and the human is already tired at 0.7. The AI would be right about half the time. The tired human is right about two thirds of the time and slow. Review combines them: the AI answers and the human catches many of its mistakes. Plugging the numbers into the reward formula, review has the best expected reward. A fixed rule such as always use the AI or always use the human cannot see this.")
rows = [["Option", "P(correct)", "Expected reward"]] + [[k, f"{v[0]:.2f}", f"{v[1]:+.2f}"] for k, v in EX.items()]
table(s, rows, 640080, 2200000, 7863840, [3, 2, 2], 13, 420000)
bullets(s, ["Task: complexity 0.6, urgency 0.8, risk 0.9; human fatigue 0.7", "Reward = correct − 0.5·delay·urgency − 2.5·risk·error − 0.3·fatigue·(human involved)", "The high risk makes mistakes expensive, so the agent pays the fatigue cost of a review to avoid them", "With a rested human or a low-risk task the best option changes, which is exactly what the agent learns"], y=4000000, h=1900000, size=12)
slides["example"] = s

s = new_slide("Data: Synthetic Simulator and CIFAR-10H", "Two sources of tasks. First, a synthetic simulator where we generate tasks and where the human and AI accuracy follow formulas. Second, a real-data mode. CIFAR-10 is 60,000 small pictures in ten classes. We train an image classifier, a ResNet-18, and use its calibrated confidence as the AI confidence. CIFAR-10H is a set of about 511,000 human answers on the 10,000 test pictures, about 50 people per picture, so we know how often real people get each picture right. The agent never sees a picture, only six numbers per task. The pictures just make the AI confidence and the human accuracy come from real systems instead of formulas.")
table(s, [["", "Synthetic mode", "CIFAR-10H mode"],
          ["Tasks", "Sampled from Beta distributions", "10,000 CIFAR-10 test images"],
          ["AI confidence", "True accuracy + noise (+0.2 if over-confident)", "ResNet-18 softmax, temperature-scaled"],
          ["Human accuracy", "0.92 × complexity and fatigue effects", "Share of ~50 annotators correct on that image"],
          ["Risk and urgency", "Sampled", "Assigned per class (assumption)"],
          ["Used for", "Main 60-run study, sweeps, web demo", "Realism check on real model and human labels"]], 640080, 2200000, 7863840, [1.3, 3, 3.2], 11, 480000)
slides["data"] = s

s = new_slide("Why a One-Step Bandit Loses", "This is the most important picture for the question why do we need reinforcement learning. The bandit sees only the reward of the current task, so it keeps giving tasks to the accurate human and cannot see the tiredness it is building. The curves show one shift. Always-Human and the threshold rule run the human to complete exhaustion by about task 75 and then their reward falls. DQN keeps the human around 0.25 tired and keeps earning.")
s.shapes.add_picture("report/figures/fig_trace.png", Emu(500000), Emu(2150000), width=Emu(8100000))
bullets(s, ["Always-Human: human at full fatigue after ~75 tasks, reward then drops", "DQN: fatigue stays near 0.25 by sending routine tasks to the AI and using review on hard ones"], y=5000000, h=900000, size=12)
slides["trace"] = s

s = new_slide("Web Application: Live Demonstration", "This is the real web application running in a browser. Choose workload, agent and a baseline, press start, and the 200-task shift plays out live. The top row shows reward, accuracy and human share. Left card shows the incoming task, right card shows the decision and the why panel with the action values. The charts show reward and human fatigue for our agent and for the baseline on the same tasks. The table at the bottom lists the last ten decisions.")
s.shapes.add_picture("report/shots/ui_live_top.png", Emu(1100000), Emu(2150000), width=Emu(6900000))
tb = bullets(s, ["Top: workload, agent and baseline controls, data source (synthetic or CIFAR-10H), live reward and accuracy", "Below: the incoming task and the decision with its action values (the why panel)"], y=5450000, h=700000, size=11)
slides["uishot"] = s

s = new_slide("Testing and Quality Checks", "We did not only look at learning curves. We tested the simulator itself with 28 automated tests: the environment follows the Gymnasium rules, observations stay in range, the same seed gives the same shift, fatigue goes up with human work and down with rest, the reward matches the formula, batched evaluation equals one-by-one evaluation, and the web API returns the right data. Running the app in a real browser found two bugs that unit tests would not: empty bar charts and an empty policy tab. Both were fixed.")
table(s, [["Check", "Result"], ["Gymnasium API checker", "Passes"], ["28 automated tests (pytest)", "28 / 28 pass"], ["Same seed → same trajectory", "Verified"], ["Reward = formula, 60 mixed actions", "Matches to 1e-9"], ["Batched = sequential evaluation", "Matches to 1e-9"], ["Always-AI accuracy vs theory", "Within 0.01"], ["Browser test of all 7 tabs in both data modes", "2 bugs found and fixed"]], 640080, 2200000, 7863840, [4, 3], 12, 440000)
slides["tests"] = s

s = new_slide("Real Data: CIFAR-10H Results", "We repeated the experiment with real data: a trained image classifier for the AI and real annotator answers for the human. The agents still beat the best fixed rule, but only by a small margin, so the 10 percent target is not met here. The three learned agents are close to each other, and their differences are about as large as the variation between training seeds.")
_c = pd.read_csv("results/cifar10h_summary.csv"); _o = pd.read_csv("results/cifar10h_o5_check.csv").set_index("scenario"); _st = json.load(open("results/cifar10h_dataset_stats.json"))
_g = lambda sc, mt: float(_c[(_c.scenario == sc) & (_c.method == mt)].reward_mean.iloc[0])
_rows = [["Workload", "Conf.-Threshold", "LinUCB", "PPO", "DQN", "DQN gain", "Target met"]] + [[sc.capitalize(), f"{_g(sc, 'Confidence-Threshold'):.1f}", f"{_g(sc, 'LinUCB'):.1f}", f"{_g(sc, 'PPO'):.1f}", f"{_g(sc, 'DQN'):.1f}", f"+{_o.loc[sc, 'reward_gain_pct']:.1f}%", "No"] for sc in ["low", "medium", "high"]]
table(s, _rows, 640080, 2200000, 7863840, [1.1, 1.5, 1.0, 1.0, 1.0, 1.1, 1.1], 11, 380000)
bullets(s, [f"ResNet-18: {100 * _st['cnn_test_accuracy']:.1f}% test accuracy; temperature scaling cut calibration error from {_st['ece_before']:.3f} to {_st['ece_after']:.3f}", f"Mean human accuracy {_st['mean_human_accuracy']:.3f}; correlation with AI confidence only {_st['corr_conf_human_acc']:.2f}", "Risk-weighted error is still 15-17% lower than the threshold rule in all three workloads", "Seed-to-seed variation is as large as the gaps between DQN, PPO and LinUCB"], y=3900000, h=2000000, size=12)
slides["cifar"] = s

s = new_slide("Contents", "This is the outline of the talk. We begin with the problem and the idea, then what earlier work misses and our objectives, then the system we built, the algorithms, the results first in the simulator and then on real data, the live web application, testing, the conclusion and the references.")
table(s, [["Section", "Slides"], ["1. Problem and idea", "3 – 4"], ["2. Research gap and objectives", "5 – 6"], ["3. System design: architecture, MDP, environment, data", "7 – 11"], ["4. Algorithms and training setup", "12 – 13"], ["5. Results in the simulator", "14 – 19"], ["6. Results on real data (CIFAR-10H)", "20"], ["7. Web application", "21 – 22"], ["8. Testing", "23"], ["9. Conclusion and limitations", "24"], ["10. References", "25 – 27"]], 1300000, 2250000, 6500000, [5, 1.3], 13, 330000)
slides["roadmap"] = s


from docx import Document as _D
_refs = [p.text.split("\t", 1)[1].strip() for p in _D("report/IEEE_Paper.docx").paragraphs if p.text[:1] == "[" and "\t" in p.text[:6]]
_per = 8
for _i in range(0, len(_refs), _per):
    s = new_slide(f"References ({_i // _per + 1} of {(len(_refs) + _per - 1) // _per})", "References used in the report and the conference paper, in IEEE format.")
    tb = s.shapes.add_textbox(Emu(640080), Emu(2150000), Emu(7863840), Emu(3900000)); tf = tb.text_frame; tf.word_wrap = True
    for _j, _r in enumerate(_refs[_i:_i + _per]):
        p = tf.paragraphs[0] if _j == 0 else tf.add_paragraph(); r = p.add_run(); r.text = f"[{_i + _j + 1}]  {_r}"; r.font.size = Pt(11.5); r.font.name = FONT; r.font.color.rgb = INK; p.space_after = Pt(4)
    slides[f"ref{_i // _per + 1}"] = s

# ---------------------------------------------------------------- reorder
lst = prs.slides._sldIdLst; ids = list(lst)
old_ids = {i: ids[i] for i in range(len(src))}; new_ids = {k: ids[len(src) + n] for n, k in enumerate(slides)}
order = [old_ids[0], new_ids["roadmap"], old_ids[2], new_ids["idea"], old_ids[6], new_ids["obj"], old_ids[8], old_ids[9], new_ids["example"], new_ids["env"], new_ids["data"], old_ids[11], new_ids["train"], new_ids["res1"], new_ids["res2"], new_ids["trace"], new_ids["curves"], new_ids["policy"], new_ids["sens"], new_ids["cifar"], new_ids["ui"], new_ids["uishot"], new_ids["tests"], new_ids["concl"]] + [new_ids[k] for k in new_ids if k.startswith("ref")] + [old_ids[18]]
for e in ids: lst.remove(e)
for e in order: lst.append(e)
keep = set(id(o) for o in order)
for i, e in old_ids.items():
    if id(e) not in keep: prs.part.drop_rel(e.rId)
# fix slide numbers text on kept old slides, set title-slide subtitle
for n, sl in enumerate(prs.slides, 1):
    for sh in sl.shapes:
        if sh.is_placeholder and sh.placeholder_format.type == 13:
            rs = [r for p in sh.text_frame.paragraphs for r in p.runs]
            if rs: rs[0].text = str(n)
for n, sl in enumerate(prs.slides, 1):
    if not any(sh.is_placeholder and sh.placeholder_format.type == 13 for sh in sl.shapes):
        nb = sl.shapes.add_textbox(Emu(8300000), Emu(381000), Emu(540000), Emu(300000)); txt(nb.text_frame, str(n), 11, False, INK, PP_ALIGN.RIGHT)
t = prs.slides[0]
tb = t.shapes.add_textbox(Emu(830638), Emu(5100000), Emu(7000000), Emu(350000)); txt(tb.text_frame, "Final Project Review", 16, True, CRIM)
prs.slides[0].notes_slide.notes_text_frame.text = "Final review: we built the full system, trained it, and built a live web demo."

CAPS = {  # slide position: (label, text, where) ; where = "elem" (below last figure/table) or an EMU y
 6: ("Table", "Objectives of the project and their status.", "elem"),
 7: ("Fig.", "Architecture of the proposed system: the task stream, the RL agent, the environment and the reward feedback loop.", 5950000),
 9: ("Table", "Worked example: probability of a correct answer and expected reward of each option for one hard, urgent, high-risk task.", "elem"),
 11: ("Table", "Comparison of the synthetic mode and the CIFAR-10H mode of the environment.", "elem"),
 12: ("Table", "Algorithms and baselines compared in the experiments.", "elem"),
 13: ("Table", "Training setup: hyper-parameters, training budget and number of runs.", "elem"),
 14: ("Fig.", "Mean reward per shift (left, higher is better) and risk-weighted error (right, lower is better) of every method at high workload in the simulator.", "elem"),
 15: ("Table", "DQN compared with the best fixed baseline in each simulator scenario (objective O5).", "elem"),
 16: ("Fig.", "Human fatigue (left) and cumulative reward (right) over one 200-task shift for DQN, the bandit and the fixed rules.", "elem"),
 17: ("Fig.", "Learning curves of DQN and PPO at medium workload in the simulator: episode reward against training steps.", "elem"),
 18: ("Fig.", "Action chosen by the DQN agent for a fresh human (left) and a tired human (right), by AI confidence and task risk, at high workload.", "elem"),
 19: ("Fig.", "Mean reward of each method as the task arrival rate changes (agents trained at medium workload).", "elem"),
 20: ("Table", "Mean reward per shift on CIFAR-10H at each workload, and the gain of DQN over the best fixed baseline.", "elem"),
 21: ("Fig.", "Software architecture of the web application: React dashboard, Flask API with an event stream, and the trained agents.", 5950000),
 22: ("Fig.", "Screenshot of the Live demo tab of the web application.", "elem"),
 23: ("Table", "Automated tests and checks that the simulator and the web application passed.", "elem"),
}
from pptx.enum.text import PP_ALIGN as _PA
_cnt = {"Fig.": 0, "Table": 0}
for _n, _sl in enumerate(prs.slides, 1):
    if _n not in CAPS: continue
    _lab, _t, _w = CAPS[_n]; _cnt[_lab] += 1
    _els = [sh for sh in _sl.shapes if sh.has_table or sh.has_chart or sh.shape_type == 13]
    _bot = max(sh.top + sh.height for sh in _els) if _els else 0
    _y = _bot + 30000 if _w == "elem" else _w
    _h = 330000
    if _w == "elem":
        for sh in _sl.shapes:
            if sh not in _els and sh.top >= _bot - 100000 and sh.top < _y + _h:
                _d = _y + _h - sh.top + 20000
                for o in _sl.shapes:
                    if o not in _els and o.top >= _bot - 100000: o.top = o.top + _d
    tb = _sl.shapes.add_textbox(Emu(640080), Emu(_y), Emu(7863840), Emu(_h)); tf = tb.text_frame; tf.word_wrap = True
    p_ = tf.paragraphs[0]; p_.alignment = _PA.CENTER
    r1 = p_.add_run(); r1.text = f"{_lab} {_cnt[_lab]}. "; r1.font.bold = True; r1.font.size = Pt(10); r1.font.name = FONT; r1.font.color.rgb = INK
    r2 = p_.add_run(); r2.text = _t; r2.font.italic = True; r2.font.size = Pt(10); r2.font.name = FONT; r2.font.color.rgb = INK

NOTES = {  # position: (replace?, text)
 3: (True, "Start here. A person and an AI share a stream of tasks, and the question is who should take each one. The next slide explains the idea in plain words."),
 5: (True, "Now the gap. Existing methods decide one task at a time and ignore that a person gets tired, so they do not plan ahead. Our work covers that with a sequential formulation."),
 6: (True, "Because of that gap we set seven objectives. All seven are done, but objective O5 needs care: it is met in the simulator and it is not met in the real-data CIFAR-10H experiment. We show both later. Next, the system we built."),
 7: (True, "This is the overall system. A task stream feeds the agent, the agent chooses Human, AI or AI plus Review, and the outcome and reward flow back to the agent. Next, the same idea as a Markov decision process."),
 8: (True, "The Markov decision process: what the agent sees, what it can do, how fatigue changes, and the reward. Next, a worked example with numbers."),
 9: (False, "Next, the simulated world that the agent practises in."),
 10: (False, "Next, the second source of tasks: real data."),
 11: (False, "Next, the algorithms we compare."),
 12: (False, "Next, how we trained them."),
 13: (False, "Now the results, first in the simulator."),
 14: (False, "Next, the target check for objective O5."),
 15: (True, "The target was at least 10% more reward and a lower risk-weighted error than the best fixed rule. It is met in all four simulator scenarios. Next, the picture that shows why planning matters."),
 16: (False, "Next, did training converge?"),
 17: (False, "Next, what the trained agent actually does."),
 18: (False, "Next, what happens when the workload changes."),
 19: (False, "That finishes the simulator results. Next, real data, to see whether the findings hold outside our own formulas."),
 20: (False, "Next, the web application."),
 21: (True, "This is how the web application is built: a React dashboard, a Flask service that streams one event per task, and the trained agents. Next, the live demonstration."),
 22: (False, "After the demo, how we tested the system."),
 23: (False, "Then the conclusion."),
 24: (False, "Thank you. We are happy to take questions."),
}
for n, sl in enumerate(prs.slides, 1):
    if n not in NOTES: continue
    rep, t = NOTES[n]; tf = sl.notes_slide.notes_text_frame
    tf.text = t if (rep or not tf.text.strip()) else tf.text.strip() + " " + t
prs.save(OUT); print("saved", OUT, len(prs.slides), "slides")
