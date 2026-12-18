"""Live check against the running game (Cuphead with the plugin installed).

    cd python-agent && python -m scripts.smoke_test [--port 5000] [--save-dir data]

Verifies: handshake, reset, that movement/jump/shoot inputs reach the player, image capture,
throughput, and a second reset. Exit code 0 if every check passed.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

from src.env.cuphead_client import Button, CupheadClient

results = []


def check(name, ok, detail=""):
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--save-dir", default="data")
    args = ap.parse_args()
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    with CupheadClient(port=args.port, connect_timeout=120) as game:
        print(f"connected: protocol v{game.version}, image {game.width}x{game.height}x{game.channels}")

        t = time.perf_counter()
        obs = game.reset()
        check("reset", obs.id == 0 and obs.frame == 0, f"{time.perf_counter() - t:.1f}s")
        check("level started after reset", obs.level_started)
        check("player alive with hp", not obs.dead and obs.hp > 0, f"hp {obs.hp}/{obs.hp_max}")
        check("boss health available", obs.boss_hp_max > 0, f"{obs.boss_hp}/{obs.boss_hp_max}")
        check("image not blank", obs.image.std() > 5, f"std {obs.image.std():.1f}")
        _save(obs.image, save_dir / "smoke_reset.png")

        # Frame counting: each step must simulate exactly `frames` frames.
        obs = game.step(frames=10)
        check("step simulates exact frame count", obs.frame == 10, f"frame {obs.frame}")

        # Movement (axis path).
        x0 = obs.pos_x
        for _ in range(15):
            obs = game.step(h=-1, frames=4)
        x1 = obs.pos_x
        for _ in range(15):
            obs = game.step(h=1, frames=4)
        check("move left / right", x1 < x0 - 20 and obs.pos_x > x1 + 20,
              f"x {x0:.0f} -> {x1:.0f} -> {obs.pos_x:.0f}")

        # Jump (Rewired button-down path).
        obs = game.step(frames=10)
        airborne = False
        obs = game.step(buttons=Button.JUMP, frames=4)
        for _ in range(10):
            airborne |= not obs.grounded
            obs = game.step(buttons=Button.JUMP, frames=2)
        check("jump leaves the ground", airborne)
        for _ in range(30):
            obs = game.step(frames=4)
            if obs.grounded:
                break

        # Shooting (Rewired held-button path). Botanic Panic: the boss pops up after a few seconds.
        hp0 = obs.boss_hp
        for _ in range(150):
            obs = game.step(buttons=Button.SHOOT, frames=4)
            if obs.dead or obs.boss_hp < hp0:
                break
        check("shooting damages the boss", obs.boss_hp < hp0, f"boss hp {hp0} -> {obs.boss_hp}")
        kinds = obs.entities[:, 0] if len(obs.entities) else []
        check("hazards reported (boss body present)", 0 in kinds,
              f"{len(obs.entities)} entities, {int(sum(k == 1 for k in kinds))} projectiles")
        _save(obs.image, save_dir / "smoke_fight.png")

        # Throughput.
        n, t = 100, time.perf_counter()
        for i in range(n):
            obs = game.step(h=(i // 10) % 2 * 2 - 1, buttons=Button.SHOOT, frames=4)
            if obs.dead or obs.level_ending:
                break
        dt = time.perf_counter() - t
        print(f"throughput: {(i + 1) / dt:.0f} steps/s, {(obs.frame and (i + 1) * 4 / dt):.0f} game frames/s "
              f"(real time = 60)")

        obs = game.reset()
        check("second reset", obs.id == 0 and obs.level_started and obs.boss_hp == obs.boss_hp_max,
              f"boss {obs.boss_hp}/{obs.boss_hp_max}")

    print(f"\n{sum(results)}/{len(results)} checks passed; images in {save_dir.resolve()}")
    return 0 if all(results) else 1


def _save(img: np.ndarray, path: Path):
    try:
        from PIL import Image
        Image.fromarray(img.squeeze(-1) if img.shape[-1] == 1 else img).resize((img.shape[1] * 3, img.shape[0] * 3), Image.NEAREST).save(path)
    except ImportError:
        np.save(path.with_suffix(".npy"), img)


if __name__ == "__main__":
    sys.exit(main())
