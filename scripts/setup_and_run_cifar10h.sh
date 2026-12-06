#!/usr/bin/env bash
# Run from the project root on your Mac: creates a venv, installs dependencies, runs the full CIFAR-10H experiment.
set -e
python3 -m venv .venv && source .venv/bin/activate
pip install -q torch torchvision gymnasium stable-baselines3 pandas numpy
python scripts/run_cifar10h.py --epochs ${EPOCHS:-10} --steps ${STEPS:-60000} --seeds ${SEEDS:-5} --jobs ${JOBS:-4}
