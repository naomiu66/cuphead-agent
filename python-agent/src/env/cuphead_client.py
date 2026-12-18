"""Low-level TCP client for the Cuphead RL plugin.

    with CupheadClient() as game:
        obs = game.reset()
        obs = game.step(h=1, buttons=Button.SHOOT | Button.JUMP, frames=4)

The game is frozen between calls; every call simulates exactly `frames` game frames
(1/60 s each with the default plugin config) and returns the state after them.
"""
from __future__ import annotations

import socket
import time

from .protocol import (CMD_RESET, CMD_STEP, HELLO, LENGTH, Button, Observation, decode_hello,
                       decode_observation, encode_command)

__all__ = ["CupheadClient", "Button", "Observation"]


class CupheadClient:
    def __init__(self, host: str = "127.0.0.1", port: int = 5000, *,
                 timeout: float = 120.0, connect_timeout: float = 30.0):
        """Connect to the plugin, retrying for up to `connect_timeout` seconds while the game starts.

        `timeout` bounds every call; a reset (scene load + intro) can take several seconds.
        """
        self.host, self.port, self.timeout = host, port, timeout
        self.sock = self._connect(connect_timeout)
        try:
            self.version, self.width, self.height, self.channels = decode_hello(self._recv_exact(HELLO.size))
        except Exception:
            self.sock.close()
            raise

    def _connect(self, connect_timeout: float) -> socket.socket:
        deadline = time.monotonic() + connect_timeout
        while True:
            try:
                sock = socket.create_connection((self.host, self.port), timeout=5.0)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise ConnectionError(
                        f"could not connect to Cuphead RL plugin at {self.host}:{self.port}; "
                        "is the game running with the plugin installed?") from None
                time.sleep(0.5)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.settimeout(self.timeout)
        return sock

    def _recv_exact(self, n: int) -> bytes:
        buf = bytearray(n)
        view, got = memoryview(buf), 0
        while got < n:
            try:
                r = self.sock.recv_into(view[got:], n - got)
            except socket.timeout:
                raise TimeoutError(f"no answer from the game within {self.timeout}s") from None
            if r == 0:
                raise ConnectionError("game closed the connection")
            got += r
        return bytes(buf)

    def _observation(self) -> Observation:
        (length,) = LENGTH.unpack(self._recv_exact(LENGTH.size))
        return decode_observation(self._recv_exact(length), self.width, self.height, self.channels)

    def reset(self) -> Observation:
        """Reload the level; returns once the player can act (after the intro)."""
        self.sock.sendall(encode_command(CMD_RESET))
        return self._observation()

    def step(self, h: int = 0, v: int = 0, buttons: int = Button.NONE, frames: int = 4) -> Observation:
        """Hold direction (h, v in {-1, 0, 1}, v=1 is up) and `buttons` for `frames` game frames.

        Buttons held in consecutive steps stay held, so a jump/dash/EX only triggers again after
        a step in which it was released. The step ends early if the player dies or the level ends.
        """
        if not 1 <= frames <= 255:
            raise ValueError("frames must be in [1, 255]")
        self.sock.sendall(encode_command(CMD_STEP, frames, h, v, buttons))
        return self._observation()

    def close(self) -> None:
        self.sock.close()

    def __enter__(self) -> "CupheadClient":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
