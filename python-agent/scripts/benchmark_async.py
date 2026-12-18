"""Throughput of AsyncCollector with random actions (compare with scripts/benchmark_vec.py).

    python -m scripts.benchmark_async --ports 5000 5001 5002 5003 5004 --seconds 40
"""
import argparse
import time

import numpy as np

from src.env.async_collector import AsyncCollector

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ports", type=int, nargs="+", default=[5000])
    ap.add_argument("--seconds", type=float, default=40)
    ap.add_argument("--frame-skip", type=int, default=4)
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    c = AsyncCollector(args.ports, frame_skip=args.frame_skip)
    c.reset_all()
    t0, batches = time.perf_counter(), 0
    while time.perf_counter() - t0 < args.seconds:
        b = c.recv()
        batches += 1
        m = b.needs_action
        n = int(m.sum())
        if n:
            a = np.stack([rng.integers(0, k, n) for k in c.action_spec.nvec], 1)
            c.send(b.env_ids[m], a)
    dt = time.perf_counter() - t0
    print(f"AsyncCollector n={len(args.ports)}: {c.total_steps / dt:.1f} env steps/s, {c.episodes} episodes, "
          f"avg batch {c.total_steps / max(1, batches):.1f}")
    c.close()
