import os
def build(R, D):
    def appendix(letter, title):
        R.new_section(f"Appendix {letter}: {title}", page_fmt="decimal")
        p = R.doc.add_paragraph(); R._fmt(p, 1.5, 1, after=0); R._run(p, f"APPENDIX {letter}", bold=True, size=16)
        p = R.doc.add_paragraph(); R._fmt(p, 1.5, 1, after=12); R._run(p, title.upper(), bold=True, size=16)
        R.heads.append((0, f"APPENDIX {letter}  {title.upper()}", p))
    appendix("A", "Source Code of the Environment")
    R.p("The complete source of the environment module is reproduced below because it defines the simulator on which every result in this report depends. The remaining modules are in the project repository.")
    R.code(open("delegation/env.py").read(), size=7.5)
    appendix("B", "Hyper-parameters")
    R.table([["Parameter", "DQN", "PPO", "LinUCB"],
        ["Network", "MLP 64-64", "MLP 64-64 (policy and value)", "Linear, 7 features per action"],
        ["Learning rate", "1e-3", "3e-4", "–"],
        ["Discount γ", "0.97", "0.97", "–"],
        ["Batch size", "64", "100", "–"],
        ["Replay buffer", "50,000", "–", "–"],
        ["Train frequency", "every 4 steps", "every 1,000 steps", "online"],
        ["Target network update", "every 500 steps", "–", "–"],
        ["Exploration", "ε: 1.0 → 0.05 over 40% of training", "entropy coefficient 0.01", "α = 0.5"],
        ["Training budget", "100,000 steps", "100,000 steps", "500 shifts"],
        ["Seeds", "0 – 4", "0 – 4", "0 – 4"]], "Agent hyper-parameters", colw=[2.2, 2.6, 2.6, 2.4], size=9)
    R.table([["Environment constant", "Default"],
        ["Episode length", "200 tasks"], ["Arrival rate (low / medium / high)", "1.0 / 1.8 / 2.6"], ["Human base accuracy a_H", "0.92"], ["AI base accuracy a_AI, complexity drop k_AI", "0.97, 0.75"],
        ["Human complexity drop k_H, fatigue drop k_h", "0.05, 0.35"], ["Fatigue gain β, recovery λ", "0.035, 0.04"], ["Review catch rate, break rate", "0.85, 0.02"],
        ["Over-confidence (over-confident scenario)", "+0.2"], ["Reward weights w₁, w₂, w₃, w₄", "1.0, 0.5, 2.5, 0.3"], ["Overload threshold", "0.7"]], "Environment constants", colw=[4, 2.4], size=9)
    appendix("C", "User Guide for the Web Application")
    R.p("**Installation.** Install the Python packages with pip install -r requirements.txt flask flask-cors. The trained models and the result files are included in the project folder, so no training is needed to run the application.")
    R.p("**Starting the application.** From the project folder run python backend/server.py and open http://localhost:5000 in a browser. The Flask server also serves the pre-built React application from frontend/dist.")
    R.p("**Using the Live demo tab.** Choose the workload (low, medium or high), the AI calibration, the agent and the baseline. Pick a seed, so that the same shift can be repeated, and a speed. Press the Start button. The six bars at the top left show the incoming task, the coloured badge shows the decision, and the bars below it show the agent's action values. The two line charts show the cumulative reward and the human fatigue of the agent and the baseline. The table at the bottom lists the most recent ten decisions.")
    R.p("**Play vs agent tab.** Choose a workload, an agent to beat and a seed, then press Start. For every task press Human, AI or AI + Review. The agent receives the same tasks. The cards show both rewards, accuracies and fatigue levels, and the charts show how they develop. At the end of the shift the page says who earned more.")
    R.p("**Data source selector.** The drop-down at the right of the tab bar switches the whole application between the synthetic simulator and the CIFAR-10H mode. In the CIFAR-10H mode every tab uses the agents trained on real classifier confidences and annotator accuracies, a banner states that the 10% target is not met on this data, and the Sensitivity tab is disabled because the sweeps were run only in the simulator. The selector appears only when the CIFAR-10H result files are present.")
    R.p("**Other tabs.** The Results tab shows the evaluation tables. The Learning curves, Learned policy and Sensitivity tabs show the plots described in Chapter 7. In the What-if tab, move the six sliders to describe a task and read the decision of every agent.")
    R.p("**Credit line.** The footer of every page reads: Developed by Harshavardhan Kalla and Gajula Sujan Sagar, Guided by Dr. Bharath K P.")
    R.p("**Changing the front end.** Run npm install and npm run dev inside the frontend folder for a development server that proxies the API to Flask, and npm run build to refresh the production build.")
    appendix("D", "Automated Test Output")
    R.code(open("report/test_output.txt").read(), size=8)
