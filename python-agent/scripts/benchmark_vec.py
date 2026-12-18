"""Throughput through Stable-Baselines3's SubprocVecEnv (what a real training loop sees).

    python -m scripts.benchmark_vec --n 5 --seconds 40
"""
import argparse
import time

import numpy as np
from stable_baselines3.common.vec_env import SubprocVecEnv

from src.env.cuphead_env import make_env_fns

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--base-port", type=int, default=5000)
    ap.add_argument("--seconds", type=float, default=40)
    ap.add_argument("--frame-skip", type=int, default=4)
    args = ap.parse_args()

    venv = SubprocVecEnv(make_env_fns(range(args.base_port, args.base_port + args.n), frame_skip=args.frame_skip))
    venv.reset()
    steps, episodes, t0 = 0, 0, time.perf_counter()
    while time.perf_counter() - t0 < args.seconds:
        _, _, dones, _ = venv.step(np.stack([venv.action_space.sample() for _ in range(args.n)]))
        steps += args.n
        episodes += int(dones.sum())
    dt = time.perf_counter() - t0
    venv.close()
    print(f"SubprocVecEnv n={args.n}: {steps / dt:.1f} env steps/s ({episodes} episodes, resets included)")
