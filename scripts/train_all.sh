#!/usr/bin/env bash
# Train DQN, PPO, LinUCB for 3 workload scenarios x 5 seeds (+ over-confident-AI medium scenario).
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PY:-python}
STEPS=${STEPS:-100000}
{
for sc in low medium high; do for s in 0 1 2 3 4; do for a in dqn ppo linucb; do
  echo "--scenario $sc --algo $a --seed $s --steps $STEPS"; done; done; done
for s in 0 1 2 3 4; do for a in dqn ppo linucb; do
  echo "--scenario medium --algo $a --seed $s --steps $STEPS --overconfident"; done; done
} | xargs -P ${JOBS:-4} -L 1 sh -c "$PY -W ignore -m delegation.train \$0 \$@"
