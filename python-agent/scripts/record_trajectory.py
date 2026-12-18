"""Play a seeded random action sequence and save the state trajectory, to compare game instances or
plugin settings (e.g. full rendering vs observation-only). The simulation is deterministic, so two
runs with the same seed must produce identical trajectories.

    python -m scripts.record_trajectory --port 5000 --steps 400 --out a.json
    python -m scripts.record_trajectory --compare a.json b.json
"""
import argparse
import json
import random
import sys

from src.env.cuphead_client import Button, CupheadClient

BUTTONS = [Button.JUMP, Button.SHOOT, Button.DASH, Button.LOCK, Button.EX]


def record(port, steps, seed, frame_skip):
    rng = random.Random(seed)
    traj = []
    with CupheadClient(port=port) as game:
        obs = game.reset()
        for _ in range(steps):
            buttons = sum(b for b in BUTTONS if rng.random() < 0.5)
            obs = game.step(rng.choice((-1, 0, 1)), rng.choice((-1, 0, 1)), buttons, frame_skip)
            traj.append({k: v for k, v in obs.info().items() if k != "id"})
            if obs.dead or obs.level_ending:
                break
    return traj


def compare(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        diff = {k: (x[k], y[k]) for k in x if x[k] != y[k]}
        if diff:
            print(f"DIVERGED at step {i}: {diff}")
            return False
    if len(a) != len(b):
        print(f"DIVERGED: lengths {len(a)} vs {len(b)}")
        return False
    print(f"IDENTICAL: {len(a)} steps, final frame {a[-1]['frame']}, hp {a[-1]['hp']}, boss {a[-1]['boss_hp']}")
    return True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frame-skip", type=int, default=4)
    ap.add_argument("--out")
    ap.add_argument("--compare", nargs=2)
    args = ap.parse_args()
    if args.compare:
        a, b = (json.load(open(p)) for p in args.compare)
        sys.exit(0 if compare(a, b) else 1)
    t = record(args.port, args.steps, args.seed, args.frame_skip)
    json.dump(t, open(args.out, "w"))
    print(f"recorded {len(t)} steps to {args.out}")
