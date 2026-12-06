from report_refs import CITE
def C(*k): return ", ".join(f"[{CITE[x]}]" for x in k)

def build(R, D):
    FIG = "report/figures/"
    R.chapter("System Specifications")
    R.h1("Software Requirements")
    R.p("The whole project is written in Python, apart from the web front end, which is JavaScript. Table 3.1 lists the packages and the role each one plays.")
    R.table([["Component", "Version used", "Purpose"],
        ["Python", "3.10 – 3.13", "Language for the environment, agents and API"],
        ["Gymnasium", "1.4", "Environment API " + C("gym")],
        ["Stable-Baselines3", "2.9", "DQN and PPO implementations " + C("sb3")],
        ["PyTorch", "2.x", "Neural networks for the agents and the ResNet-18 " + C("torch")],
        ["torchvision", "0.2x", "CIFAR-10 loading and ResNet-18 definition"],
        ["NumPy, pandas", "2.x / 3.x", "Numerical code, result tables"],
        ["Matplotlib", "3.x", "Figures for the report and the notebook"],
        ["Flask, Flask-CORS", "3.x", "Web API with Server-Sent Events " + C("flask")],
        ["React, Vite, Recharts", "19 / 8 / 3", "Dashboard front end " + C("react")],
        ["Streamlit, Plotly", "1.6x / 7.x", "Earlier analysis dashboard (kept as an alternative)"],
        ["Jupyter / Google Colab", "–", "Self-contained training notebook"]],
        "Software packages and their roles", colw=[2.2, 1.6, 4], size=10)
    R.h1("Hardware Requirements")
    R.p("The project needs no special hardware. The state vector has six numbers and the networks have two hidden layers of 64 units, so training DQN or PPO for 100,000 steps takes about one minute on a single CPU core. The only heavy step is training the ResNet-18 for the CIFAR-10H experiment, which is comfortable on a GPU and workable, though slower, on a laptop CPU. Table 3.2 gives the machines we used.")
    R.table([["Machine", "Specification", "Used for"],
        ["Cloud container", "4 vCPU, 15 GB RAM, Linux, no GPU", "Environment tests, all synthetic-mode training and evaluation (60 runs), figures, report build"],
        ["Author's MacBook Air", "Apple silicon, CPU only", "CIFAR-10H experiment (ResNet-18 training, calibration, agent training)"],
        ["Google Colab (optional)", "Free CPU or T4 GPU", "Running the self-contained notebook"]],
        "Machines used in the project", colw=[2, 3.2, 4], size=10)
    R.h1("Functional and Non-Functional Requirements")
    R.bullets([
        "The environment must follow the Gymnasium API and pass the official checker.",
        "Every experiment must be reproducible from a seed, and all methods must be tested on identical task streams.",
        "The web application must stream one decision per task so that a viewer can watch a shift unfold in real time.",
        "Reward weights, workload level, risk scale, AI calibration and human accuracy must be configurable without editing the agents.",
        "Results must be exportable as plain CSV and JSON files that the dashboard, the notebook and this report all read.",
    ])

    # ------------------------------------------------------------------ Chapter 4
    R.chapter("System Design")
    R.h1("Architecture of the Proposed System")
    R.p("Fig. 4.1 shows the architecture. A task stream produces tasks described by complexity c, urgency u, risk ρ and AI confidence p_AI. A state encoder appends the two team variables, human fatigue h and queue length q, to form the six-number state. The reinforcement learning agent (DQN or PPO) maps the state to one of three actions. The environment then simulates the chosen action with the human model, the AI model, or both, and returns an outcome (was the answer correct, how long did it take). The reward function turns the outcome into a number, and that number is the learning signal that flows back to the agent, shown as the dashed arrow.")
    R.figure(FIG + "fig_architecture.png", "Architecture of the adaptive delegation system.", 6.3)
    R.p("The agent and the environment interact in the standard loop of Fig. 4.2. At every step the agent observes the state, picks an action, and receives a new state and a reward. A shift ends after 200 tasks. Because fatigue carries over from one task to the next, a decision affects not only the current reward but all later ones, which is why this is a sequential decision problem rather than 200 independent classification problems.")
    R.figure(FIG + "fig_agent_env_loop.png", "The agent-environment interaction loop used for training and evaluation.", 4.6)
    R.h1("MDP Formulation")
    R.h2("State space")
    R.p("The state is a vector s = [c, u, ρ, p_AI, h, q] with every component in [0, 1]. Complexity c measures how hard the task is. Urgency u scales the cost of delay. Risk ρ scales the cost of a mistake. AI confidence p_AI is the model's own score. Fatigue h is the human's current fatigue, and q is the number of pending tasks, capped at 20 and divided by 20.")
    R.h2("Action space")
    R.p("There are three discrete actions: 0, give the task to the Human; 1, give it to the AI; 2, let the AI answer and have the Human Review the answer. The review option is cheaper in human effort than doing the task from scratch, and it lets the human catch some AI mistakes. It is the third option that existing work usually lacks.")
    R.h2("Transition dynamics")
    R.p("When the human receives a task, fatigue rises in proportion to the task's complexity. When the human rests, fatigue decays. Writing β for the fatigue gain and λ for the recovery rate, the update is")
    R.equation("h' = min(1, h + β·c)  if a = Human;   h' = min(1, h + 0.5·β·c)  if a = Review;   h' = h·(1 − λ)  if a = AI", "4.1")
    R.p("The queue grows when the arrival rate is high compared with the time taken to finish a task. If a task takes time t and tasks arrive at rate Λ, then q' = max(0, q + Poisson(Λ·t) − 1). The AI takes almost no time, so using it lets the queue drain, while a tired human is slow and lets it grow.")
    R.h2("Human and AI models")
    R.p("The probability that the AI is correct falls with complexity, and the probability that the human is correct falls with both complexity and fatigue:")
    R.equation("P_AI(c) = clip(a_AI − k_AI·c),      P_H(c, h) = clip(a_H·(1 − k_H·c)·(1 − k_h·h))", "4.2")
    R.p("The default constants are a_AI = 0.97, k_AI = 0.75, a_H = 0.92, k_H = 0.05 and k_h = 0.35. Fig. 4.3 plots these curves. The AI is better than the human on easy tasks and worse on hard ones, and a tired human loses a lot of accuracy. When the action is Review, the answer is correct if the AI was correct and the reviewer did not spoil it (probability 1 − 0.02), or if the AI was wrong and the reviewer caught the mistake, which happens with probability 0.85·P_H.")
    R.figure(FIG + "fig_dynamics.png", "Left: probability of a correct answer for the AI and for the human at three fatigue levels. Middle: time per task grows with fatigue. Right: fatigue after a human works continuously versus works for 100 tasks and then rests.", 6.4)
    R.p("The right-hand panel of Fig. 4.3 shows why delegation is hard. A human who takes every task reaches full fatigue after about 75 tasks and stays there. A human who gets a rest recovers quickly. A good policy must spend the human's attention where it matters most, and rest the human otherwise.")
    R.h2("Reward function")
    R.p("The reward combines four terms with tunable weights:")
    R.equation("r = w₁·[correct] − w₂·delay·u − w₃·ρ·[error] − w₄·h·[a ∈ {Human, Review}]", "4.3")
    R.p("The first term rewards a correct answer. The second penalises delay, and it penalises it more for urgent tasks. The third penalises a mistake in proportion to the task's risk, so a wrong answer on a risky task hurts much more than on a harmless one. The last term is a workload penalty: using a tired human costs something even before any mistake is made. We use w₁ = 1.0, w₂ = 0.5, w₃ = 2.5 and w₄ = 0.3. These weights are value judgements, and we state them openly. Chapter 7 includes a sweep over the risk scale to show how sensitive the results are to such choices.")
    R.h2("Episodes and discount")
    R.p("One episode is a shift of 200 tasks. We use a discount factor γ = 0.97, which gives roughly a 30-task horizon: far enough for today's choices to account for tomorrow's fatigue, short enough to learn quickly.")
    R.h1("Environment Scenarios and Data Sources")
    R.h2("Synthetic mode")
    R.p("In synthetic mode the task features are sampled from Beta distributions: complexity from Beta(2, 3), urgency from Beta(2, 3) and risk from Beta(2, 4). AI confidence is the AI's true accuracy plus Gaussian noise (σ = 0.06). Fig. 4.4 shows the sampled distributions. Three workload scenarios use arrival rates of 1.0, 1.8 and 2.6 tasks per time unit (low, medium, high). A fourth scenario makes the AI over-confident by adding 0.2 to its reported confidence while leaving its true accuracy unchanged.")
    R.figure(FIG + "fig_features.png", "Distributions of the four sampled task features in synthetic mode.", 6.4)
    R.h2("CIFAR-10H mode")
    R.p("The second mode grounds the simulator in real data. CIFAR-10 contains 60,000 small colour images in ten classes " + C("cifar", "c10") + ". We train a ResNet-18 " + C("resnet") + " on the 50,000 training images and apply it to the 10,000 test images. Its softmax confidence is calibrated with temperature scaling " + C("guo") + ", so that a confidence of 0.8 means the model is right about 80% of the time. CIFAR-10H " + C("peterson", "c10h") + " provides about 511,000 human labels on exactly those 10,000 test images. For each image, the fraction of annotators who chose the true class is that image's human accuracy. The agent never sees a picture. A task in this mode is just the six numbers, but two of them (AI confidence and human accuracy) now come from a real model and from real people.")
    R.p("Urgency and risk are not part of CIFAR-10H, so we assign them by class. We pretend that the classes describe road-scene objects that a monitoring system must react to. Vehicles carry the highest risk and urgency (automobile 0.90 and 0.90, truck 0.80 and 0.80), animals that can appear on the road carry medium values (deer 0.55 and 0.70) and small animals carry the lowest (frog 0.10 and 0.10). This mapping is an assumption of ours, and it is stated as one in the limitations. Task complexity is derived from how hard people and the model found the image: c = clip(1 − human_acc + 0.5·(1 − confidence) + noise).")
    R.h1("Algorithms")
    R.h2("Deep Q-Network (DQN)")
    R.p("DQN " + C("dqn") + " learns an action-value function Q(s, a) with a neural network. It uses experience replay to break the correlation between consecutive samples and a periodically updated target network for stable targets. The action space is small and discrete, which suits value-based learning. We use the Stable-Baselines3 implementation " + C("sb3") + " with two hidden layers of 64 units, a replay buffer of 50,000 transitions and an exploration rate that falls from 1.0 to 0.05 over the first 40% of training.")
    R.h2("Proximal Policy Optimisation (PPO)")
    R.p("PPO " + C("ppo") + " is a policy-gradient method that limits how far each update can move the policy, which keeps training stable. We include it to check whether a different family of reinforcement learning algorithm changes the conclusions. It uses the same 64-64 network size and collects 1,000 steps per update.")
    R.h2("LinUCB contextual bandit")
    R.p("LinUCB " + C("linucb") + " keeps, for each action, a linear model of the immediate reward given the state, and picks the action with the highest upper confidence bound. It treats every task independently and never looks beyond the current reward, so it has no way to plan around fatigue. It is the control that tells us whether sequential reinforcement learning is really needed.")
    R.h2("Baselines")
    R.bullets(["**Always-AI** sends every task to the AI.", "**Always-Human** sends every task to the human.", "**Confidence-Threshold** uses the AI when its confidence is at least τ and the human otherwise. We tune τ on 100 separate validation episodes.", "**Random** chooses uniformly among the three actions and serves as a lower bound."])
    R.h1("Evaluation Metrics")
    R.table([["Metric", "Definition"],
        ["Task accuracy", "Fraction of tasks completed correctly"],
        ["Risk-weighted error", "Σ(ρ·error) / Σρ: the share of risk that ended in mistakes"],
        ["Completion time", "Average time per task including queue delay"],
        ["Cumulative reward", "Sum of rewards over a 200-task shift"],
        ["Deferral rate", "Share of tasks sent to the human or to review"],
        ["Human utilisation", "Mean and peak fatigue, and the fraction of time above the overload threshold of 0.7"]],
        "Evaluation metrics", colw=[2.2, 6], size=10)
    R.p("Every method is evaluated on the same 1,000 test shifts, generated from fixed seeds so that every method sees exactly the same sequence of tasks. RL agents are trained with five different random seeds and we report the mean and the standard deviation over those seeds.")
    R.h1("Web Application Design")
    R.p("The web application, shown schematically in Fig. 4.5, has a React front end and a Flask back end. When the user presses Start, the browser opens a Server-Sent Events connection to the Flask API. Flask loads the selected agent and a baseline, builds two copies of the environment with the same seed, and for every task sends one event that holds the task features, the decision of each policy, the outcome, the running reward and the agent's action values. The browser appends each event to its charts, so the user watches the shift develop task by task.")
    R.figure(FIG + "fig_software_architecture.png", "Software architecture of the web application.", 6.2)
