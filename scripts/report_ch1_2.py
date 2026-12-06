from report_refs import CITE

def C(*k): return ", ".join(f"[{CITE[x]}]" for x in k)

def build(R, D):
    R.chapter("Introduction")
    R.h1("Introduction to Human-AI Task Delegation")
    R.p("Machine learning models now match or beat people on a growing list of narrow tasks. They read scans, sort documents, flag fraud and moderate content, and they do it quickly and without getting bored. Yet anyone who has deployed such a model knows that it is not equally reliable on every input. It slips on unusual cases, on ambiguous ones, and on the high-stakes cases where a wrong answer is expensive. A person is usually safer on those cases, but a person is also slower, costs more, and makes more mistakes after a long stretch of work.")
    R.p("So the practical question in a real workflow is rarely “is the AI better than the human?”. It is “who should handle this particular task, right now?”. A claims office, a radiology department or a content-moderation team all face the same stream of tasks with the same two workers, and somebody or something has to decide where each task goes. This project studies that decision as a learning problem.")
    R.p("We call the decision **task delegation**. For every task that arrives, a delegation policy chooses one of three options: give the task to the human, give it to the AI, or let the AI answer and have the human review the answer. The policy sees a small description of the task (how complex it is, how urgent, how risky a mistake would be, and how confident the AI says it is) and a description of the team (how tired the human is and how many tasks are waiting). Its goal is high accuracy, few costly mistakes, short waiting times and a human who is never pushed past a sensible workload.")
    R.p("Combining people and machines does not automatically help. A systematic review of 106 experiments found that, on average, human-AI teams did worse than the better of the two working alone, with a pooled effect of g = −0.23 " + C("vaccaro") + ". The same review reported that combinations tended to gain when the human alone was the stronger party and to lose when the AI alone was stronger. This is the gap the project targets: the value has to come from how the work is allocated, not from simply putting a human and an AI side by side.")
    R.h1("Problem Statement")
    R.p("Given a stream of tasks that arrive over a work shift, decide for each task in real time whether it goes to the Human, to the AI, or to the AI with Human Review, so that the team achieves high accuracy with few risky errors, little delay, and no human overload. The task features are complexity, urgency, risk and AI confidence. The team state is the human's current fatigue and the number of pending tasks.")
    R.p("Three simple policies come to mind and none of them is good enough. “Always-AI” is fast but inaccurate on hard tasks. “Always-Human” is accurate on hard tasks but collapses as the shift goes on, because fatigue lowers the human's accuracy and speed and the queue grows. A single confidence threshold (send the task to the AI when its confidence is above τ, otherwise to the human) ignores both fatigue and risk, so it cannot adapt when the human is tired or when a mistake would be very costly. We therefore ask whether a policy learned from the outcomes of past decisions can do better than these fixed rules.")
    R.h1("Motivation")
    R.p("Our motivation comes from three observations in the literature and one from everyday experience.")
    R.bullets([
        "**Existing learning-to-defer methods are one-shot.** Methods such as the rejector of Madras et al. " + C("madras") + " and the consistent surrogate loss of Mozannar and Sontag " + C("mozannar") + " decide each case independently. They do not model the fact that giving the human many tasks now makes the human worse later.",
        "**Human capacity is treated as unlimited or fixed.** Workload-aware work such as Alves et al. " + C("alves") + " uses a hard capacity cap, which is a better assumption than none but still does not capture fatigue that builds and recovers over time.",
        "**Confidence is not always trustworthy.** Modern neural networks tend to be over-confident " + C("guo") + ". A rule that trusts raw confidence can be misled exactly when it matters.",
        "**People get tired.** The vigilance literature has documented for decades that performance drops over a prolonged task " + C("mackworth", "warm") + ". Any honest model of a human worker has to include it.",
    ])
    R.p("Reinforcement learning is a natural fit. It learns from trial and error using a reward signal, and it can account for long-term effects: an action that looks slightly worse for the current task (sending it to the AI) can be the better choice because it lets the human recover for the next task " + C("sutton") + ".")
    R.h1("Objectives")
    R.p("The approved proposal fixed seven objectives, each with a measurable success criterion. We list them with their status at the end of the project in Table 1.1.")
    R.table([["#", "Objective", "Success criterion", "Status"],
        ["O1", "Custom Gymnasium environment with five task features, simulated human (accuracy, speed, fatigue) and AI (accuracy, confidence)", "Passes Gymnasium API checks; at least 3 scenarios", "Done"],
        ["O2", "Model delegation as an MDP with correctness, delay, risk-weighted error and workload in the reward", "State, action and reward written down; tunable weights", "Done"],
        ["O3", "Train a DQN agent and compare with PPO and a LinUCB bandit", "Learning curves converge; 5 random seeds", "Done"],
        ["O4", "Implement four baselines", "All tested on the same 1,000-episode test set", "Done"],
        ["O5", "Show the RL agent beats the best baseline", "At least 10% higher mean reward and lower risk-weighted error", D["o5_status"] + " in the simulator; not met on CIFAR-10H"],
        ["O6", "Study how the learned policy changes with workload, risk and calibration", "Heatmaps and sensitivity plots, at least 3 sweeps", "Done"],
        ["O7", "Build a dashboard and write the final report", "Dashboard with metrics and live decisions", "Done"]],
        "Project objectives and their status", colw=[0.5, 4, 3, 1], size=9)
    R.h1("Contributions")
    R.bullets([
        "A reusable Gymnasium environment for delegation with fatigue, urgency, risk-weighted cost and over-confident AI, with a synthetic mode and a CIFAR-10H mode built from real model confidences and real human annotations.",
        "A sequential MDP formulation with an explicit three-option action space that includes AI plus Human Review, which most earlier work leaves out.",
        "A comparison of DQN, PPO and a contextual bandit (LinUCB) against four static baselines, averaged over five seeds, on three workload scenarios and an over-confident-AI scenario.",
        "An analysis of what the agents learn (policy heatmaps) and how they behave when conditions shift (four sensitivity sweeps).",
        "A working web application with a live, streaming delegation demo, built with React and Flask.",
    ])
    R.h1("Organisation of the Report")
    R.p("Chapter 2 reviews the literature and states the research gap. Chapter 3 lists the software and hardware used. Chapter 4 presents the system design, including the MDP and the architecture. Chapter 5 describes the implementation module by module. Chapter 6 describes how we tested the system. Chapter 7 reports and analyses the results, and Chapter 8 concludes and lists future work. Appendices give code excerpts, hyper-parameters and a short user guide for the web application.")

    # ------------------------------------------------------------------ Chapter 2
    R.chapter("Literature Review")
    R.h1("Learning to Defer")
    R.p("Learning to defer (L2D) lets a classifier pass a case to a human expert when it is likely to be wrong. Madras et al. " + C("madras") + " framed this as a model that can say PASS, trained jointly with the downstream decision-maker, and showed that deferral can improve both accuracy and fairness. Mozannar and Sontag " + C("mozannar") + " gave the first consistent surrogate loss for the problem, so that the classifier and the rejector can be trained together with theoretical guarantees. Both are supervised methods. They decide every case on its own and assume that the human is available whenever asked.")
    R.p("Raghu et al. " + C("raghu") + " studied what they call the algorithmic automation problem: choosing which cases the algorithm should keep and which to send to humans, with the explicit aim of using scarce human effort well. Wilder et al. " + C("wilder") + " trained the model to complement the human by focusing on the cases where the human is weak. These papers share a view of the human as a fixed resource, whose accuracy does not depend on how much work they have already done.")
    R.h1("Human-AI Team Performance")
    R.p("Bansal et al. " + C("bansal") + " argued that the most accurate AI is not necessarily the best teammate, and that models should be optimised for team performance rather than stand-alone accuracy. Vaccaro et al. " + C("vaccaro") + " collected 106 experiments and found that on average the human-AI combination performed worse than the best of the two alone. Decision tasks were where combinations lost the most, and tasks that involved creating content were where they gained. Both papers point to allocation as the lever, but neither offers a learned method for splitting the work.")
    R.h1("Sequential and Reinforcement Learning Approaches")
    R.p("Meresht et al. " + C("meresht") + " formulated switching between machines and humans as a two-layer MDP and gave a UCB-style algorithm with sub-linear regret. Their model does not include human fatigue or a risk-weighted cost. Straitouri et al. " + C("straitouri") + " used an options-based actor-critic under algorithmic triage and showed that triage policies beat human-only and machine-only policies, but without modelling workload or urgency. Joshi et al. " + C("joshi") + " moved learning to defer into sequential medical decision-making with model-based reinforcement learning, which handles long-term effects, but their human has no dynamic workload or capacity.")
    R.h1("Workload-Aware Deferral")
    R.p("Alves et al. " + C("alves") + " proposed DeCCaF, which respects capacity limits when deferring to multiple experts and reports an 8.4% reduction in misclassification cost. Capacity there is a hard cap. A human who is half-way through a shift is treated the same as one who just arrived, until the cap is hit. Leitão et al. " + C("leitao") + " looked beyond deferral toward richer forms of human-AI collaboration, which supports our decision to include AI plus Human Review as a third option.")
    R.h1("Calibration and Human Uncertainty")
    R.p("A delegation rule that depends on AI confidence is only as good as the confidence. Guo et al. " + C("guo") + " showed that modern deep networks are poorly calibrated and that temperature scaling, a one-parameter post-hoc fix, repairs most of the damage on image tasks. Peterson et al. " + C("peterson") + " released CIFAR-10H, which contains about 511,000 human labels on the 10,000 CIFAR-10 test images, collected from roughly 50 annotators per image. It lets us ask, for each image, how often a person is right, which is exactly what a realistic human model needs.")
    R.h1("Summary of the Surveyed Work")
    R.table([["Ref.", "Authors", "Contribution", "Open problem for this work"],
        ["[1]", "Madras et al.", "Learning to defer; PASS option improves accuracy and fairness", "One-shot; unlimited human capacity"],
        ["[2]", "Mozannar, Sontag", "Consistent surrogate loss for L2D", "Supervised; ignores fatigue and urgency"],
        ["[3]", "Bansal et al.", "Optimise AI for team performance", "No learned allocation rule"],
        ["[4]", "Vaccaro et al.", "Meta-analysis; teams worse than best single agent (g = −0.23)", "Needs smart allocation"],
        ["[5]", "Meresht et al.", "Two-layer MDP, UCB with sub-linear regret", "No fatigue; no risk-weighted cost"],
        ["[6]", "Straitouri et al.", "Options-based actor-critic for triage", "No workload or urgency"],
        ["[7]", "Joshi et al.", "Sequential L2D with model-based RL", "No dynamic workload"],
        ["[8]", "Alves et al.", "Capacity-constrained deferral to multiple experts", "Capacity is a hard cap, not fatigue"]],
        "Summary of the key related work", colw=[0.6, 1.6, 3.4, 2.8], size=9)
    R.h1("Research Gap")
    R.p("Putting the surveyed work side by side leaves a clear gap. Supervised L2D methods are static and one-shot. Sequential and reinforcement learning methods ignore workload. Workload-aware methods treat it as a fixed cap. Urgency and delay cost are missing from most of them, risk-weighted error is at best cost-sensitive, and the option of AI plus Human Review is almost absent. No existing method combines dynamic workload, urgency and risk-weighted cost in a single learned policy. This project fills that gap with a sequential MDP in which fatigue is part of the state and the reward penalises both risky mistakes and unnecessary use of a tired human.")
