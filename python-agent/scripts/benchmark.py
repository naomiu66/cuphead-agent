"""Throughput benchmark: random actions against one or more running game instances.

    python -m scripts.benchmark --ports 5000 5001 --seconds 60 --frame-skip 4

Each port is driven from its own thread (socket I/O releases the GIL), so the aggregate number is what
a vectorized env would see, minus policy inference time. Episode resets are included in the timing.
"""
import argparse
import random
import threading
import time

from src.env.cuphead_client import Button, CupheadClient

BUTTONS = [Button.JUMP, Button.SHOOT, Button.DASH, Button.LOCK, Button.EX]


def worker(port, frame_skip, seconds, out, seed):
    rng = random.Random(seed)
    steps = frames = resets = 0
    reset_time = 0.0
    with CupheadClient(port=port) as game:
        game.reset()
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < seconds:
            buttons = sum(b for b in BUTTONS if rng.random() < 0.5)
            obs = game.step(rng.choice((-1, 0, 1)), rng.choice((-1, 0, 1)), buttons, frame_skip)
            steps += 1
            if obs.dead or obs.level_ending:
                frames += obs.frame
                tr = time.perf_counter()
                game.reset()
                reset_time += time.perf_counter() - tr
                resets += 1
        frames += obs.frame if not (obs.dead or obs.level_ending) else 0
        out[port] = dict(steps=steps, frames=frames, resets=resets, reset_time=reset_time,
                         elapsed=time.perf_counter() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ports", type=int, nargs="+", default=[5000])
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--frame-skip", type=int, default=4)
    args = ap.parse_args()

    out = {}
    threads = [threading.Thread(target=worker, args=(p, args.frame_skip, args.seconds, out, i))
               for i, p in enumerate(args.ports)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    total_steps = total_frames = total_pure = 0
    for port in args.ports:
        r = out[port]
        sps, fps = r["steps"] / r["elapsed"], r["frames"] / r["elapsed"]
        pure = r["steps"] / (r["elapsed"] - r["reset_time"])
        total_steps += sps
        total_frames += fps
        total_pure += pure
        avg_reset = r["reset_time"] / max(1, r["resets"])
        print(f"port {port}: {sps:6.1f} steps/s  {fps:6.0f} game frames/s  | without resets {pure:6.1f} steps/s | "
              f"{r['resets']} resets, {avg_reset:.2f}s each ({100 * r['reset_time'] / r['elapsed']:.0f}% of time)")
    print(f"TOTAL {len(args.ports)} env(s), frame_skip={args.frame_skip}: {total_steps:.1f} steps/s, "
          f"{total_frames:.0f} game frames/s ({total_frames / 60:.1f}x real time); without resets {total_pure:.1f} steps/s")


if __name__ == "__main__":
    main()
