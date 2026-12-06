# The project explained from zero

This guide assumes you know nothing about reinforcement learning. Every technical word is explained the first time it appears, and there is a glossary at the end. Every number below comes from our own result files in `results/`.

---

## 1. The problem, in one picture

Imagine a hospital ward. New cases arrive all day. Each case can be handled in one of three ways:

* **Human**: a careful nurse. Accurate, but slow, and she gets tired. The more cases she does in a row, the slower and sloppier she gets.
* **AI**: a fast computer assistant. Instant and never tired, but it makes mistakes on hard or unusual cases.
* **AI + Review**: the AI answers first and the nurse checks the answer. Safer than the AI alone, and less tiring than doing the whole case herself.

Someone has to decide, for every single case, which of the three to use. That is **task delegation**, and it is the whole project: *learn a decision-maker that chooses well, case by case, while the human's tiredness changes during the day.*

Simple rules do not work well:

* "Always use the AI" makes too many mistakes on hard and risky cases.
* "Always use the human" works at first, then the human gets exhausted and the work piles up.
* "Use the AI only if it is confident" (a **confidence threshold**) is better, but it ignores how tired the human is and how many cases are waiting.

## 2. The idea: let a program learn by practice

**Reinforcement learning (RL)** is how you teach a program by practice and scores, like teaching someone a video game. The program (called the **agent**) tries something, gets points or loses points, and slowly learns which choices lead to higher scores in the long run. Nobody tells it the answer.

The key word is *long run*. If the agent gives a task to the human, that is good for this task but it makes the human more tired, which hurts the next tasks. A simple method that only looks at one task at a time cannot see that. An RL agent learns to plan ahead. This is the main reason we use RL here.

## 3. What exactly we built

We turned the story into a precise game that a computer can play. This is called an **environment**. Ours follows the standard Gymnasium rules, so any RL library can use it.

**What the agent sees before each task (6 numbers, each between 0 and 1):**

1. How **complex** the task is.
2. How **urgent** it is (delay costs more).
3. How **risky** it is (a mistake costs more).
4. How **confident** the AI is.
5. How **tired** the human is right now.
6. How many tasks are **waiting** in the queue (the backlog).

**What it chooses:** Human, AI, or AI + Review.

**How it is scored (the reward):**

* plus points for a correct answer;
* minus points for delay, more so when the task is urgent;
* minus extra points for a mistake, more so when the task is risky;
* minus a small penalty for using a tired human.

The weights we chose are 1, 0.5, 2.5 and 0.3. They are our own judgement and they are written down openly so anyone can change them.

**How the world behaves (the rules we wrote):**

* A work "shift" is 200 tasks.
* The AI's accuracy falls as tasks get harder (about 0.97 minus 0.75 times the complexity), so it beats the human on easy tasks and loses on hard ones.
* The human's accuracy also falls with difficulty, and falls further as they get tired.
* Fatigue goes up when the human works (half as much when they only review) and slowly goes down when the AI does the work.
* A human who is slow while tasks keep arriving creates a backlog, which adds delay.
* When the human reviews the AI's answer, they catch an AI mistake with a probability of 0.85 times their own accuracy on that task.

We made three workloads (**low**, **medium**, **high**: a new task about every 1.0, 1.8 or 2.6 time units arrives) and one extra scenario with an **over-confident AI**, where the AI reports higher confidence than it deserves.

## 4. The models (the agents) and the baselines

**The three learning agents:**

* **DQN** (Deep Q-Network). It learns a number, called a Q-value, for each of the three choices in each situation: "how many points can I expect in the long run if I choose this?" It then picks the highest. It uses a small neural network (two layers of 64 units). It is our main agent. A **neural network** is just a large formula with adjustable numbers that the training process tunes.
* **PPO** (Proximal Policy Optimization). A different RL family: instead of scoring choices it directly learns the probability of picking each one and nudges those probabilities toward better outcomes. We use it as a comparison.
* **LinUCB** (a contextual bandit). It learns from the reward of the *current* task only and does not plan ahead. We include it on purpose: it sees exactly the same information as the others, so if it does worse, the reason is the lack of planning.

**The four simple baselines (no learning):**

* **Always-AI**: every task goes to the AI.
* **Always-Human**: every task goes to the human.
* **Confidence-Threshold**: use the AI if its confidence is above a cut-off, else the human. We tuned the cut-off on separate practice shifts (not the test shifts), so it is a fair, strong baseline. The best cut-off turned out to be about 0.59 in the simulator.
* **Random**: pick anything. This is the floor.

## 5. How we trained and tested (and why you can trust it)

* Each learning agent was trained **5 separate times** with different random seeds, for each workload. RL results vary from run to run, so one run proves little. We report the average and the spread.
* In the simulator DQN and PPO each trained for 100,000 steps. LinUCB trained for 500 shifts.
* Every method was then tested on **1,000 fresh shifts of 200 tasks** that were never used for training. All methods saw identical task streams, so the comparison is fair.
* The cut-off for the Confidence-Threshold was tuned on 100 *different* shifts, so the baseline did not see the test data either.

**Checks that the simulator itself is correct** (28 automated tests, all pass):

* The environment passes the official Gymnasium checker.
* Observations always stay between 0 and 1 over thousands of random steps.
* The same random seed gives exactly the same run, and different seeds differ.
* Fatigue rises when the human works and falls when the AI works.
* The reward matches the formula recomputed by hand.
* The AI really is better than a fresh human on easy tasks and worse on hard ones.
* Always-AI's measured accuracy matches the value computed by hand from the formulas.
* The fast batch evaluation gives the same totals as a slow one-by-one loop.
* The web service returns the right data, and a full 200-task game session works.
* Two further tests cover the real-data mode.

We also opened the web app in a real browser and checked every tab. That found two real bugs (blank bar charts and an empty policy tab), which we fixed.

## 6. The datasets

**Dataset 1: the simulator.** No outside data. We generate tasks from probability distributions and the human and AI follow the formulas above. Its advantage is that we control everything, so we can test heavy workloads and over-confident AI. Its weakness is that the world is our invention.

**Dataset 2: CIFAR-10 and CIFAR-10H (real data).** To check that the results do not depend only on our own formulas, we added a mode that uses real data.

* **CIFAR-10** is a standard collection of 60,000 tiny colour pictures in ten classes (airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck). We train an image classifier, a **ResNet-18**, on the 50,000 training pictures. It is the "AI". On the 10,000 test pictures it reaches **88.07% accuracy** after 10 training rounds.
* The classifier also says how sure it is. Raw confidence is usually a bit off, so we fix it with **temperature scaling** (one number, 1.145, that rescales the confidence). This lowered the calibration error from 0.0198 to 0.0077. "Calibrated" means that when the model says 80% sure, it is right about 80% of the time.
* **CIFAR-10H** is a set of about 511,000 real human answers on those same 10,000 test pictures, roughly 50 different people per picture. For each picture, the share of people who got it right is that picture's **human accuracy**. The average is **0.952**.
* The agent never sees pictures. A task is still the same 6 numbers, but now the AI confidence comes from the real classifier and the human accuracy from real people.
* The two do not move together much: the correlation between AI confidence and human accuracy is only 0.28. So a picture the AI is unsure about is not always hard for people. That is the gap a smart delegator could use.
* **What we assumed:** CIFAR-10H does not say how risky or urgent a picture is, so we gave each class a fixed value. This is our assumption, and the report says so.

## 7. What we found

**In the simulator (medium workload, average of 5 runs; higher reward is better):**

| Method | Reward | Risk-weighted error (lower is better) |
|---|---|---|
| Always-Human | -50.6 | 0.356 |
| Always-AI | 77.2 | 0.329 |
| Random | 94.0 | 0.220 |
| Confidence-Threshold (best simple rule) | 104.9 | 0.227 |
| LinUCB (no planning) | 104.5 | 0.147 |
| DQN | 119.5 | 0.162 |
| PPO | 126.0 | 0.142 |

* **Risk-weighted error** counts mistakes more heavily when the task was risky.
* The goal in the proposal was: at least **10% more reward than the best simple rule, and a lower risk-weighted error**. In the simulator DQN gets **+21.0%** (high workload), **+17.3%** (low), **+13.9%** (medium) and **+21.5%** (over-confident AI). It also lowers the risk-weighted error by about 29–37%. **The target is met in the simulator.**
* PPO is as good as DQN or slightly better, and steadier from run to run.
* LinUCB, which does not plan, loses in reward: it sends about 89% of tasks to the human, who then becomes exhausted. This supports the main idea of the project, that planning for fatigue matters.
* The learned behaviour is sensible: when the human is fresh, the agent uses AI + Review a lot; as the human tires, it hands more tasks to the AI and keeps the human for the riskier ones.
* We also stress-tested the agents on conditions they were not trained on (heavier workloads, riskier tasks, an over-confident AI). The learned agents mostly kept their lead. The exception: at a much heavier workload than training, DQN lost its advantage while PPO held up.

**On the real data (CIFAR-10H, average of 5 runs):**

| Workload | Best simple rule | LinUCB | PPO | DQN | DQN gain |
|---|---|---|---|---|---|
| Low | 170.3 | 168.8 | 173.8 | 172.7 | +1.4% |
| Medium | 170.0 | 173.7 | 172.7 | 170.7 | +0.4% |
| High | 169.6 | 169.1 | 173.3 | 173.9 | +2.5% |

* **The 10% target is not met on real data.** DQN still beats the best simple rule, and its risk-weighted error is 15–17% lower in all three workloads, but the reward gain is small (0.4% to 2.5%).
* The three learned agents are close, and the gaps between them are about as large as the run-to-run variation. We therefore do **not** claim that any one of them is better on this data.
* **Do not compare the reward numbers between the simulator and the real-data mode.** The task mixes are different, so the absolute scores are not on the same scale.
* **Why is the gain smaller on real data?** We did not run an experiment to find out. Two features of the data fit the result: the classifier is well calibrated and accurate, so a simple threshold already captures much of the benefit, and the human annotators are accurate on most pictures. These are plausible reasons, not proven ones.
* One more oddity explained: Always-Human gets only 81.5% accuracy even though the real annotators are right 95.2% of the time. That is because, in our simulator, a person who does every single task gets tired (average fatigue about 0.4) and tiredness lowers accuracy. The number describes our simulated worker, not the real annotators.

## 8. What we are claiming and what we are not

**We can say:**

* A learned policy can beat fixed rules at delegation when the human tires, and planning ahead is the reason (shown by the LinUCB comparison).
* The result holds across workloads in the simulator and survives several stress tests.
* On real model confidences and real human labels, the learned agents still do a little better, with clearly fewer risk-weighted errors, but the reward gain is small.

**We cannot say:**

* That this works with real people at a real company. The human and the AI are both simulated (the real data only supplies two of the six numbers).
* That our reward weights and fatigue rules are the "right" ones. They are our choices.
* That DQN is better than PPO. They are equal within the noise.
* That the real-data gain is meaningful beyond "small and consistent in risk-weighted error".

## 9. The web application (what you demo)

A web page, built with React (the screen) and Flask (the server behind it), where you can watch the agent work.

* **Live demo**: pick a workload, an agent and a baseline, press Start, and watch 200 tasks arrive one by one. For each task you see the six numbers, the choice made, whether it was right, the "why" (the scores behind the choice), and live charts of reward and human fatigue against the baseline.
* **Play vs agent**: you make the delegation choices yourself on the same tasks and see whether you beat the agent.
* **Results, Learning curves, Learned policy, Sensitivity, What-if task**: the result tables, training curves, colour maps of what the agent learned, the stress tests, and a tool where you design any task and see what each agent would do.
* **Data source** (top right): switches the whole app between the simulator and the real CIFAR-10H data.
* The footer reads: Developed by Harshavardhan Kalla and Gajula Sujan Sagar, Guided by Dr. Bharath K P.

Run it with `python backend/server.py` and open http://localhost:5000.

## 10. Where things are

* `delegation/`: the environment, the policies, training and evaluation code.
* `scripts/run_cifar10h.py`: the whole real-data pipeline (train ResNet-18, calibrate, train agents, evaluate). `RL_Delegation_Colab.ipynb`: a notebook that trains everything inside it.
* `results/`: all result tables (`summary_metrics.csv`, `cifar10h_summary.csv`, and others). Every number and graph in the report, paper and slides comes from these files.
* `models/`: the trained agents. `backend/` and `frontend/`: the web app. `tests/`: the 28 tests.
* `report/`: the final report and the conference paper. The slides are `Final_Review_Adaptive_Human_AI_Delegation.pptx`.

## 11. Questions a reviewer might ask

* **Why reinforcement learning and not a simple threshold?** A threshold looks at one task and ignores that the human's tiredness and the queue carry over to later tasks. RL plans across the whole shift.
* **Why is DQN not clearly better than PPO?** The problem has only 6 numbers and 3 choices, so both reach about the same level. DQN was our main agent and still clears the 10% target in the simulator.
* **Is the 10% target met?** In the simulator, yes (+14% to +22%). On real data, no (+0.4% to +2.5%), and we say so.
* **Is this real-world proof?** No. The human and the AI are simulated, so this shows the method works, not that it works on real people. A study with real people is the natural next step.
* **How do you know the simulator is not broken?** 28 automated tests, including hand calculations of the reward and of the AI accuracy, plus testing the web app in a real browser.
* **Where does the real data come from, and what did you assume?** CIFAR-10 images and CIFAR-10H human answers. We assumed the risk and urgency of each class ourselves.
* **Why was the threshold baseline tuned?** So that the baseline is strong and the comparison is fair.

## 12. Glossary

* **Agent**: the program that makes the decisions.
* **Environment**: the simulated world the agent practises in.
* **Reward**: the score the agent gets after each decision.
* **Policy**: the agent's rule for choosing, given what it sees.
* **Episode / shift**: one run of 200 tasks.
* **DQN, PPO, LinUCB**: the three learning methods described in section 4.
* **Neural network**: an adjustable formula that learns from examples.
* **Seed**: the starting number of a random process. Different seeds give different runs.
* **Baseline**: a simple method we compare against.
* **Fatigue**: how tired the simulated human is (0 fresh, 1 exhausted).
* **Calibrated**: the stated confidence matches how often the model is actually right.
* **Risk-weighted error**: mistakes counted more when the task was risky.
* **Backlog / queue**: tasks waiting because the human is too slow.
* **CIFAR-10 / CIFAR-10H**: the picture dataset, and the human answers on its test pictures.
