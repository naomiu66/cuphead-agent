"""A stand-in for the game: speaks the plugin's protocol with a toy simulation.

Useful for tests and for developing the training loop without launching Cuphead:

    python -m src.env.fake_server --port 5000
"""
from __future__ import annotations

import argparse
import socket
import threading
import time

import numpy as np

from .protocol import (CMD_RESET, CMD_STEP, COMMAND, HELLO, MAGIC, VERSION, Button, Observation,
                       encode_observation)


class FakeGame:
    """Toy dynamics: shooting damages the boss, the boss hits you every `hit_every` frames unless
    you are dashing. Row 0 of the image is red (top marker), the last row blue (bottom marker)."""

    def __init__(self, width=128, height=128, boss_hp=600.0, hp=3, hit_every=120, reset_delay=0.0, channels=3):
        self.width, self.height, self.channels = width, height, channels
        self.reset_delay = reset_delay  # seconds a reset takes, to imitate level loading
        self.boss_hp_max, self.hp_max, self.hit_every = boss_hp, hp, hit_every
        self.commands: list[tuple[int, int, int, int, int]] = []
        self.reset()

    def reset(self):
        self.id = 0
        self.frame = 0
        self.hp = self.hp_max
        self.boss_hp = self.boss_hp_max
        self.x = self.y = 0.0
        self.won = self.dead = False
        self.buttons = 0
        self.h = self.v = 0

    def step(self, frames, h, v, buttons):
        self.h, self.v, self.buttons = h, v, buttons
        for _ in range(frames):
            self.frame += 1
            self.x = float(np.clip(self.x + 5 * h, -600, 600))
            if buttons & Button.SHOOT:
                self.boss_hp = max(0.0, self.boss_hp - 1.0)
            if self.frame % self.hit_every == 0 and not buttons & Button.DASH:
                self.hp -= 1
            self.dead = self.hp <= 0
            self.won = self.boss_hp <= 0
            if self.dead or self.won:
                break

    def observation(self) -> Observation:
        img = np.zeros((self.height, self.width, self.channels), np.uint8)
        img[0, :, 0] = 255
        img[-1, :, -1] = 255 if self.channels == 3 else 128
        img[1:-1, :, min(1, self.channels - 1)] = self.frame % 256
        obs = Observation(
            id=self.id, frame=self.frame, hp=max(self.hp, 0), hp_max=self.hp_max, dead=self.dead,
            level_started=True, level_ending=self.dead or self.won, won=self.won,
            pos_x=self.x, pos_y=self.y, hit=False, dashing=bool(self.buttons & Button.DASH),
            grounded=True, ducking=self.v < 0, locked=bool(self.buttons & Button.LOCK), parrying=False,
            dash_direction=0, look_x=self.h, look_y=self.v, move_x=self.h, move_y=0,
            super_meter=0.0, super_meter_max=50.0, boss_hp=self.boss_hp, boss_hp_max=self.boss_hp_max,
            image=img, entities=self.entities())
        self.id += 1
        return obs

    def entities(self) -> np.ndarray:
        """A boss body at x=400 and one parryable projectile flying left (world units, per second)."""
        proj_x = 300.0 - 10.0 * (self.frame % 60)
        return np.array([
            [1, 1, 1, proj_x, 0.0, 10.0, 10.0, -600.0, 0.0],      # kind, parryable, harmful, cx, cy, hw, hh, vx, vy
            [0, 0, 1, 400.0, 0.0, 100.0, 200.0, 0.0, 0.0],
        ], np.float32)


class FakeServer:
    def __init__(self, port: int = 0, game: FakeGame | None = None):
        self.game = game or FakeGame()
        self.listener = socket.create_server(("127.0.0.1", port))
        self.port = self.listener.getsockname()[1]
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._running = True

    def start(self) -> "FakeServer":
        self._thread.start()
        return self

    def _serve(self):
        while self._running:
            try:
                conn, _ = self.listener.accept()
            except OSError:
                return
            with conn:
                conn.sendall(HELLO.pack(MAGIC, VERSION, self.game.width, self.game.height, self.game.channels))
                try:
                    while True:
                        data = _recv_exact(conn, COMMAND.size)
                        if data is None:
                            break
                        cmd, frames, h, v, buttons = COMMAND.unpack(data)
                        self.game.commands.append((cmd, frames, h, v, buttons))
                        if cmd == CMD_RESET:
                            if self.game.reset_delay:
                                time.sleep(self.game.reset_delay)
                            self.game.reset()
                        elif cmd == CMD_STEP:
                            self.game.step(max(1, frames), h, v, buttons)
                        else:
                            continue
                        conn.sendall(encode_observation(self.game.observation()))
                except OSError:
                    pass

    def close(self):
        self._running = False
        self.listener.close()


def _recv_exact(conn, n):
    buf = b""
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            return None
        buf += chunk
    return buf


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()
    server = FakeServer(args.port).start()
    print(f"Fake Cuphead server on 127.0.0.1:{server.port}, Ctrl+C to stop")
    try:
        server._thread.join()
    except KeyboardInterrupt:
        server.close()
