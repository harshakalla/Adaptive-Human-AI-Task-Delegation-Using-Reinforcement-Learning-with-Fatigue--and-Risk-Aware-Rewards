from report_refs import CITE
def C(*k): return ", ".join(f"[{CITE[x]}]" for x in k)

ENV_STEP = '''def step(self, action):
    cfg, w, task = self.cfg, self.cfg.weights, self.task
    a = int(action)
    c, u, rho = task["c"], task["u"], task["rho"]
    h_before = self.h
    ha = self._human_acc(c, self.h, task)
    aa = task["ai_acc"]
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
    reward = (w.w1 * correct - w.w2 * delay * u
              - w.w3 * rho * (not correct) - w.w4 * h_before * uses_human)
    ...  # fatigue and backlog updates, next task'''

LINUCB = '''class LinUCB(Policy):
    def __init__(self, n_actions=3, dim=6, alpha=0.5, seed=0):
        self.alpha, self.d = alpha, dim + 1
        self.A = np.stack([np.eye(self.d) for _ in range(n_actions)])
        self.b = np.zeros((n_actions, self.d))

    def _scores(self, X, explore=True):
        Ainv = np.linalg.inv(self.A)
        theta = np.einsum("nij,nj->ni", Ainv, self.b)
        mean = X @ theta.T
        if not explore: return mean
        var = np.einsum("Ni,nij,Nj->Nn", X, Ainv, X)
        return mean + self.alpha * np.sqrt(np.maximum(var, 0))

    def update(self, obs, a, r):
        x = self._x(np.asarray(obs)[None])[0]
        self.A[a] += np.outer(x, x); self.b[a] += r * x'''

EVAL = '''def evaluate(cfg, policy, episodes=1000, seed=10_000):
    envs = [DelegationEnv(cfg) for _ in range(episodes)]
    obs = np.stack([e.reset(seed=seed + i)[0] for i, e in enumerate(envs)])
    for t in range(cfg.episode_len):
        acts = np.asarray(policy.act_batch(obs)).astype(int)
        for i, e in enumerate(envs):
            o, r, _, _, info = e.step(int(acts[i]))
            ...  # store reward, correctness, delay, risk, fatigue
        obs = np.stack(next_obs)
    return pd.DataFrame({"reward": R.sum(1), "accuracy": C.mean(1),
                         "risk_weighted_error": (RK * err).sum(1) / RK.sum(1), ...})'''

TRAIN = '''model = DQN("MlpPolicy", env, learning_rate=1e-3, buffer_size=50_000,
            learning_starts=1000, batch_size=64, gamma=0.97, train_freq=4,
            target_update_interval=500, exploration_fraction=0.4,
            exploration_final_eps=0.05,
            policy_kwargs=dict(net_arch=[64, 64]), seed=seed, device="cpu")
model.learn(100_000, callback=CurveCallback())'''

SSE = '''@app.get("/api/stream")
def stream():
    ...
    def gen():
        pa, pb = get_policy(agent, sc, cal), get_policy(cmp_, sc, cal)
        ea, eb = DelegationEnv(cfg), DelegationEnv(cfg)
        oa, _ = ea.reset(seed=seed); ob, _ = eb.reset(seed=seed)
        for t in range(1, n + 1):
            aa, ab = pa.act(oa), pb.act(ob)
            na, ra, *_ , ia = ea.step(aa); nb, rb, *_, ib = eb.step(ab)
            yield f"data: {json.dumps(event)}\\n\\n"
            time.sleep(speed)
    return Response(gen(), mimetype="text/event-stream")'''

def build(R, D):
    FIG = "report/figures/"; SH = "report/shots/"
    R.chapter("System Implementation")
    R.h1("Project Structure")
    R.p("The code is organised as a small Python package called delegation, a Flask back end, a React front end, and a set of scripts that run the experiments and build the figures, the report and the notebook. Table 5.1 lists the main files.")
    R.table([["Path", "Role"],
        ["delegation/env.py", "Gymnasium environment: tasks, human and AI models, fatigue, queue, reward, both data modes"],
        ["delegation/policies.py", "Always-AI, Always-Human, Confidence-Threshold (with tuning), Random, LinUCB, wrapper for SB3 models"],
        ["delegation/train.py", "Trains DQN, PPO or LinUCB for one (scenario, algorithm, seed) and records a learning curve"],
        ["delegation/evaluate.py", "Lock-step batched evaluation over many shifts, returns the six metrics"],
        ["delegation/experiments.py", "Five-seed evaluation, O5 target check, sweeps, learning-curve and heatmap export"],
        ["scripts/train_all.sh", "Trains all 60 synthetic-mode runs in parallel"],
        ["scripts/run_cifar10h.py", "Full CIFAR-10H pipeline: ResNet-18, calibration, agents, evaluation"],
        ["backend/server.py", "Flask API with a Server-Sent Events stream"],
        ["frontend/src/App.jsx", "React dashboard: seven tabs"],
        ["tests/test_all.py", "28 automated tests"],
        ["RL_Delegation_Colab.ipynb", "Self-contained notebook that trains and evaluates everything"]],
        "Main files of the project", colw=[3, 6], size=10)
    R.h1("Environment Module")
    R.p("The environment is a subclass of gymnasium.Env. Its constructor takes an EnvConfig dataclass, which holds every constant: arrival rate, base accuracies, fatigue gain β, recovery rate λ, over-confidence, review parameters, reward weights and the data mode. A scenario is therefore just a different EnvConfig, and the sweeps in Chapter 7 are loops that change one field. The listing below shows the core of step().")
    R.code(ENV_STEP)
    R.p("The reward line is a direct transcription of equation (4.3). Two details are worth pointing out. First, fatigue enters the reward as h_before, the fatigue the human had when the task was handed over, so that the penalty reflects the state in which the decision was made. Second, the correctness outcome is sampled with the random generator of the environment, which is re-seeded at every reset. This makes any shift exactly reproducible from its seed.")
    R.h1("Agents and Baselines")
    R.p("DQN and PPO come from Stable-Baselines3 " + C("sb3") + ", configured as in Appendix B. A thin wrapper (SB3Policy) gives them the same act_batch interface as the rule-based baselines, so the evaluation code never needs to know which kind of policy it is calling. The baselines are a few lines each. Confidence-Threshold has a tuning function that evaluates twelve values of τ between 0.5 and 0.99 on 100 validation shifts and keeps the best one.")
    R.p("LinUCB is implemented from scratch with NumPy, because Stable-Baselines3 has no bandit algorithm. For each action it stores a matrix A (initially the identity) and a vector b, estimates the reward as xᵀθ with θ = A⁻¹b, and adds an exploration bonus α·sqrt(xᵀA⁻¹x). After each task it updates the matrix and the vector of the chosen action only. The core is shown below.")
    R.code(LINUCB)
    R.h1("Training and Evaluation")
    R.p("train.py trains one agent per call. For DQN and PPO it wraps the environment in a Monitor and registers a callback that records the reward of every finished episode against the number of steps taken so far, which gives the learning curves. The same function trains LinUCB by running it online for 500 shifts. scripts/train_all.sh feeds the 60 combinations to four worker processes with xargs, so the whole grid takes about 20 minutes on four CPU cores.")
    R.code(TRAIN)
    R.p("Evaluation is the part where an easy shortcut would have been slow. A naive loop that calls the agent once per step for 1,000 shifts of 200 tasks would invoke the network 200,000 times. evaluate() instead creates 1,000 environment copies and steps them in lock-step: at each of the 200 time steps it asks the policy for a vector of 1,000 actions in one forward pass and then advances every copy. That brings a full 1,000-shift evaluation of a neural policy down to a few seconds. A test in Chapter 6 confirms that the batched evaluation gives exactly the same totals as the sequential one.")
    R.code(EVAL)
    R.h1("CIFAR-10H Pipeline")
    R.p("scripts/run_cifar10h.py implements the real-data mode end to end. It downloads CIFAR-10 through torchvision and the CIFAR-10H annotator counts from the dataset repository " + C("c10h") + ". It adapts ResNet-18 to 32 × 32 images by replacing the first 7 × 7 stride-2 convolution with a 3 × 3 stride-1 convolution, and trains with SGD, Nesterov momentum, weight decay 5·10⁻⁴, random crops and flips, and a one-cycle learning-rate schedule. It then applies the network to the 10,000 test images and fits a single temperature T on the logits by minimising the cross-entropy with L-BFGS " + C("guo") + ". The calibrated confidence is the maximum of softmax(logits / T). The human accuracy of image i is counts[i, y_i] / Σ counts[i, :], that is, the share of annotators who chose the true class. The script saves the three arrays (confidence, human accuracy, class) in one file, which the environment samples from in cifar10h mode. It then trains and evaluates the agents with exactly the same code as in synthetic mode, writes the results, and reports the dataset statistics: test accuracy, temperature, expected calibration error before and after scaling, and the correlation between AI confidence and human accuracy.")
    R.h1("Web Application")
    R.p("The back end is a single Flask file. GET /api/meta lists agents and scenarios. GET /api/results returns the result tables. GET /api/policy_grids returns the heatmap data. POST /api/whatif returns every agent's decision for one hand-made task. The interesting endpoint is GET /api/stream, an event stream that plays one 200-task shift in real time. It is shown below in abridged form.")
    R.code(SSE)
    R.p("The React front end has seven tabs and a data-source selector that switches every tab between the synthetic simulator and the CIFAR-10H mode. The Live demo tab (Fig. 5.1) is the one we use for the project demonstration. The user selects the workload, whether the AI is calibrated or over-confident, the agent, the baseline to compare with, a seed and a speed, and presses Start. The page then shows the incoming task as six bars, the decision as a coloured badge, the agent's action values or probabilities that explain the decision, the cumulative reward of both policies, their fatigue curves, and a feed of the last ten decisions. The figure below is a real screenshot of a finished shift in which DQN is compared with Always-Human at high workload.")
    R.figure(SH + "ui_live.png", "The Live demo tab after a 200-task shift at high workload. DQN is compared with Always-Human on the same task stream.", 6.0)
    R.p("In Fig. 5.1 the agent ends the shift with a cumulative reward of 131.7, while Always-Human ends at −179.1. The fatigue panel explains why: the Always-Human curve hits 1.0 after about 70 tasks and stays there, while the DQN agent keeps the human around 0.3 by sending many tasks to the AI or to review. The “Why?” panel shows the three action values for the current task. For this task they are close (23.37, 23.41 and 23.55), which tells the viewer that the agent saw the choice as nearly a toss-up and picked the best of three similar options.")
    R.p("The Play vs agent tab (Fig. 5.2) turns the dashboard into a real-time testing tool. The user plays the delegator: for each incoming task the user presses Human, AI or AI + Review, and a chosen agent (DQN, PPO, LinUCB or the confidence threshold) receives exactly the same tasks from the same seed. After every choice the page updates both cumulative rewards, both accuracies and both fatigue values, and at the end of the 200-task shift it announces who earned more. A person who sends every task to the human quickly sees their own fatigue curve climb while the agent's stays low, which makes the idea of the project concrete.")
    R.figure(SH + "ui_play.png", "The Play vs agent tab after 85 tasks. The user (orange) has sent many tasks to the human, whose fatigue reaches 0.73, while DQN (dark red) keeps it near 0.22 and is ahead in reward.", 6.0)
    R.figure(SH + "ui_results.png", "The Results tab shows the reward and risk-weighted error of every method, the full metric table and the check of objective O5.", 6.0)
    R.p("The Results tab (Fig. 5.3) reads the summary files produced by the experiments and shows the same numbers that appear in Chapter 7. The Learned policy tab draws the heatmaps of Section 7.5, the Sensitivity tab draws the sweeps of Section 7.6, and the Learning curves tab shows convergence. The What-if tab lets a viewer move six sliders and see what every agent would do for that exact task, which is a quick way to test intuition: a viewer can raise the risk, lower the AI confidence, and watch the answer change from AI to AI + Review.")
    R.figure(SH + "ui_policy.png", "The Learned policy tab: for a fresh human (left) the DQN agent chooses AI + Review for every task; for a tired human (right) it moves most tasks to the AI.", 5.6)
    R.h1("Notebook")
    R.p("For people who prefer to run the experiment on Google Colab, RL_Delegation_Colab.ipynb contains the environment, the baselines, LinUCB, the training loop for 3 scenarios × 5 seeds × 3 agents, the evaluation, the plots, the sensitivity sweeps and the CIFAR-10H pipeline, all in code cells with no imports from the project package. The notebook is generated by scripts/build_notebook.py from the same source files, so it cannot drift from the code that produced the results in this report.")

    # ------------------------------------------------------------------ Chapter 6
    R.chapter("System Testing")
    R.h1("Testing Strategy")
    R.p("A reinforcement learning project can look fine while hiding a broken simulator, because a badly specified environment can still produce learning curves that rise. We therefore tested the environment, the baselines, the evaluation code and the API directly, before trusting any learning result. The 28 automated tests live in tests/test_all.py and run with pytest in about seven seconds. Table 6.1 groups them.")
    R.table([["Area", "What is checked", "Tests"],
        ["API compliance", "Official Gymnasium environment checker passes; reset gives a valid 6-vector in [0, 1] with zero fatigue and queue", "2"],
        ["Bounds and length", "Observations stay in [0, 1] over 2,000 random steps in each scenario; an episode lasts exactly 200 steps", "4"],
        ["Reproducibility", "Same seed gives an identical trajectory; different seeds differ", "2"],
        ["Fatigue dynamics", "Fatigue rises under Human, decays under AI, rises less under Review than Human, never increases when the AI is used", "3"],
        ["Reward", "Reward equals equation (4.3) recomputed from the logged outcome, over 60 mixed actions", "1"],
        ["Human and AI models", "AI beats the human on easy tasks and loses on hard ones; a tired human is less accurate; over-confidence inflates confidence but not accuracy", "3"],
        ["Statistical sanity", "Always-AI accuracy matches the analytical expectation within 0.01; Always-Human overloads at high workload", "2"],
        ["Queue", "A backlog adds delay", "1"],
        ["Evaluation code", "Batched evaluation equals the sequential loop to 1e-9; all metrics are present and bounded", "2"],
        ["Policies", "Threshold rule behaves correctly at its extremes; LinUCB learns to avoid a very tired human", "2"],
        ["Results", "Trained DQN beats the best baseline; the stored synthetic O5 check shows the target is met", "2"],
        ["Web API", "/api/meta, /api/whatif, /api/results, a 5-task stream and a full 200-task play session return the expected structure; unknown sessions return 404", "2"],
        ["CIFAR-10H mode", "Observations from the real-data environment stay in [0, 1]; the web API serves the CIFAR-10H results, policy grids and a play session", "2"]],
        "Automated tests by area", colw=[1.8, 6.3, 0.7], size=9)
    R.h1("Environment Tests")
    R.p("Several tests compare the simulator with something we can compute by hand. The test for Always-AI draws 20,000 tasks from the generator, averages the AI's true accuracy and compares this with the accuracy measured by the evaluation code over 200 shifts. The two agree to within 0.01, which shows that the correctness sampling and the accuracy bookkeeping use the same quantity. The reward test recomputes the reward for 60 steps using the four logged quantities (correctness, delay, urgency, risk, fatigue) and checks it against the value returned by the environment to nine decimal places. The fatigue tests confirm the three behaviours that the whole project rests on: the human tires, rests and tires less under review.")
    R.p("Two tests guard against silent modelling errors. One checks that the AI is more accurate than a fresh human at complexity 0 and less accurate at complexity 1, which is the crossover that makes delegation worthwhile. If that test failed, a trivial policy would win. The other confirms that the over-confident scenario raises the reported confidence by more than 0.1 but leaves the true accuracy unchanged; otherwise the scenario would not be testing calibration at all.")
    R.h1("Evaluation and Policy Tests")
    R.p("The lock-step evaluation is the one part of the code that is written for speed, so it is the part most likely to hide a bug. The test runs three shifts both ways, in the batched evaluate() and in an ordinary step-by-step loop, and requires the total rewards to match to 10⁻⁹. They do. A further test fits LinUCB for 60 shifts at high workload and then presents it with a very tired human (fatigue 0.95) and checks that it no longer chooses the human, which shows that the bandit does pick up the reward signal.")
    R.h1("Web Application Tests")
    R.p("The Flask test client calls the main endpoints in the automated suite. The stream test requests five tasks with Always-AI as the agent and Always-Human as the baseline and checks that five events arrive, that the first agent decision is AI and the first baseline decision is Human. The play session test sends 200 Human actions and checks that the shift ends after 200 tasks with the user's fatigue above 0.9, and that two sessions with the same seed start with the same task. We also ran the application in a real browser. Starting the server and loading each tab in headless Chrome found two real defects that no unit test would have caught: the bar charts on the Results tab were blank because of the way the coloured bars had been declared, and the Learned policy tab was empty because the API looked for the heatmap file relative to the wrong folder and returned an error. Both were fixed, and the screenshots in Chapter 5 are taken after the fixes. For the Play tab we drove a headless Chrome through its DevTools protocol, which clicked the Start button and then pressed the decision buttons 85 times. The page updated the scores and charts after every click without errors.")
    R.h1("Training Sanity Checks")
    R.p("Before the final runs we checked that the baselines behave as intuition predicts. Always-AI has a flat reward of about 77 whatever the workload, because the AI is never tired and never causes a queue. Always-Human collapses as the workload rises, from a mean reward of " + D["ah_low"] + " at low workload to " + D["ah_high"] + " at high workload. The tuned threshold lands at τ ≈ 0.59, below the 0.8 or 0.9 one might guess, probably because in this environment the AI is accurate on most tasks and the main cost of sending a task to the human is fatigue. These values are plausible, so we regarded the environment as sane. We also repeated the whole pipeline on a reduced budget of 8,000 steps and two seeds to check that every script runs from end to end before launching the full 60-run job.")
    R.h1("Test Results")
    R.p("All 28 tests pass. The full output is reproduced in Appendix D. Table 6.2 gives the timing of the main computational steps measured on the four-core cloud container.")
    R.table([["Step", "Typical time"],
        ["One DQN or PPO run, 100,000 steps", "about 50 – 60 s"],
        ["One LinUCB run (500 shifts)", "about 5 s"],
        ["All 60 synthetic-mode runs, 4 processes", "about 20 min"],
        ["Evaluating one policy on 1,000 shifts (200,000 steps)", "a few seconds"],
        ["Full 28-test suite", "about 7 s"],
        ["Streaming one shift at normal speed", "60 s (0.3 s per task)"]],
        "Computational cost of the main steps", colw=[5, 3], size=10)
