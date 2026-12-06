# Results summary (synthetic mode, 1,000 test episodes of 200 tasks, 5 training seeds)

| Scenario | Best baseline (Confidence-Threshold) reward | DQN reward | Gain | Risk-weighted error: baseline → DQN |
|---|---|---|---|---|
| Low workload | 104.5 | 122.6 | +17.3% | 0.229 → 0.159 |
| Medium workload | 104.9 | 119.5 | +13.9% | 0.227 → 0.162 |
| High workload | 103.9 | 125.6 | +21.0% | 0.229 → 0.157 |
| Medium, over-confident AI | 103.4 | 125.7 | +21.5% | 0.237 → 0.150 |

O5 target (≥10% higher reward and lower risk-weighted error) is met in all four scenarios (`o5_target_check.csv`).

Other findings (see `summary_metrics.csv`, `sweeps.csv`):
* PPO matches or slightly beats DQN here (≈126 reward, lower seed variance); DQN has higher variance across seeds (std up to 8 in medium).
* LinUCB reaches high accuracy but relies on the human (≈90% deferral), ending with high fatigue and high variance, so it is worse than DQN/PPO on reward: planning around fatigue helps.
* Always-Human collapses as workload rises (queue delay + fatigue); Always-AI is flat but inaccurate on complex tasks.
* Learned policy: with a fresh human the agent sends nearly everything to AI + Review; when fatigue is high it shifts mostly to the AI (policy heatmaps).
* Caveat: results are from a simulator whose constants are my modelling choices; they demonstrate feasibility only.
