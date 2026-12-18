"""Gymnasium environment on top of CupheadClient.

    env = CupheadEnv(frame_skip=4)
    obs, info = env.reset()
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())

Action  MultiDiscrete [3, 3, 2, 2, 2, 2] (default, always_shoot=True):
        horizontal (0 left, 1 none, 2 right), vertical (0 down, 1 none, 2 up),
        jump, dash, lock, ex (0 released, 1 held); shoot is held on every step.
        With always_shoot=False: [3, 3, 2, 2, 2, 2, 2] = ..., jump, shoot, dash, lock, ex.
Observation Dict:
        "image":    (H, W, C) uint8, C = 3 (RGB) or 1 (grayscale), set by the plugin
        "state":    float32 vector, see STATE_FEATURES
        "entities": (max_entities, len(ENTITY_FEATURES)) float32, hazards nearest to the player first,
                    positions relative to the player; unused rows are all zero (present = 0)

The observation / reward / termination logic lives in module-level functions so the async
collector (async_collector.py) produces exactly the same data as this env.
"""
from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .cuphead_client import CupheadClient
from .protocol import KIND_PROJECTILE, Button, Observation

BUTTONS = (Button.JUMP, Button.SHOOT, Button.DASH, Button.LOCK, Button.EX)


class ActionSpec:
    """Maps MultiDiscrete actions to (h, v, buttons).

    always_shoot=True (default) holds SHOOT on every step and drops it from the action space. Not
    shooting is never useful with the default Peashooter: firing doesn't slow movement or block jump,
    dash, parry or EX, and hits fill the super meter. Use always_shoot=False with the Charge weapon,
    which only fires when the button is released.
    """

    def __init__(self, always_shoot: bool = True):
        self.always_shoot = always_shoot
        self.buttons = tuple(b for b in BUTTONS if not (always_shoot and b == Button.SHOOT))
        self.held = Button.SHOOT if always_shoot else Button.NONE
        self.nvec = [3, 3] + [2] * len(self.buttons)
        self.space = spaces.MultiDiscrete(self.nvec)

    def decode(self, action) -> tuple[int, int, int]:
        a = np.asarray(action, dtype=np.int64).reshape(-1)
        if len(a) != len(self.nvec):
            raise ValueError(f"action has {len(a)} components, expected {len(self.nvec)}")
        h, v = int(a[0]) - 1, int(a[1]) - 1
        buttons = int(self.held)
        for pressed, bit in zip(a[2:], self.buttons):
            if pressed:
                buttons |= bit
        return h, v, buttons

    def encode(self, h: int = 0, v: int = 0, buttons: int = 0) -> np.ndarray:
        """Inverse of decode (held buttons are implied), handy for scripted / human-demo policies."""
        return np.array([h + 1, v + 1] + [int(bool(buttons & b)) for b in self.buttons], dtype=np.int64)


ACTION_NVEC = ActionSpec().nvec  # default layout

STATE_FEATURES = (
    "hp_frac", "pos_x", "pos_y", "hit", "dashing", "grounded", "ducking", "locked", "parrying",
    "dash_direction", "look_x", "look_y", "move_x", "move_y", "super_frac", "boss_hp_frac",
)
ENTITY_FEATURES = (
    "present", "is_projectile", "parryable", "harmful",
    "dx", "dy", "half_w", "half_h", "vx", "vy",
)

# Approximate half-size of the level camera view in world units, used to bring positions to ~[-1, 1].
_POS_SCALE_X = 640.0
_POS_SCALE_Y = 360.0
_STATE_LIMIT = 10.0


@dataclass
class RewardConfig:
    damage: float = 10.0       # reward for taking the boss from full health to zero
    hp_loss: float = 1.0       # penalty per hit point lost
    win: float = 10.0          # bonus for winning
    death: float = 2.0         # extra penalty for dying
    time: float = 0.0          # penalty per env step (encourages fast kills)


# ---- shared logic ----------------------------------------------------------------------------------

def observation_space(height: int, width: int, max_entities: int, channels: int = 3) -> spaces.Dict:
    return spaces.Dict({
        "image": spaces.Box(0, 255, (height, width, channels), np.uint8),
        "state": spaces.Box(-_STATE_LIMIT, _STATE_LIMIT, (len(STATE_FEATURES),), np.float32),
        "entities": spaces.Box(-_STATE_LIMIT, _STATE_LIMIT, (max_entities, len(ENTITY_FEATURES)), np.float32),
    })


def state_vector(o: Observation) -> np.ndarray:
    return np.array([
        o.hp / o.hp_max if o.hp_max else 0.0,
        o.pos_x / _POS_SCALE_X,
        o.pos_y / _POS_SCALE_Y,
        o.hit, o.dashing, o.grounded, o.ducking, o.locked, o.parrying,
        o.dash_direction, o.look_x, o.look_y, o.move_x, o.move_y,
        o.super_meter / o.super_meter_max if o.super_meter_max else 0.0,
        o.boss_hp / o.boss_hp_max if o.boss_hp_max else 0.0,
    ], dtype=np.float32).clip(-_STATE_LIMIT, _STATE_LIMIT)


def entity_matrix(o: Observation, max_entities: int) -> np.ndarray:
    """Fixed-size (max_entities, len(ENTITY_FEATURES)) matrix, positions relative to the player."""
    out = np.zeros((max_entities, len(ENTITY_FEATURES)), np.float32)
    e = o.entities[:max_entities]
    n = len(e)
    if n:
        # columns of e: kind, parryable, harmful, cx, cy, half_w, half_h, vx, vy
        out[:n, 0] = 1.0
        out[:n, 1] = e[:, 0] == KIND_PROJECTILE
        out[:n, 2] = e[:, 1]
        out[:n, 3] = e[:, 2]
        out[:n, 4] = (e[:, 3] - o.pos_x) / _POS_SCALE_X
        out[:n, 5] = (e[:, 4] - o.pos_y) / _POS_SCALE_Y
        out[:n, 6] = e[:, 5] / _POS_SCALE_X
        out[:n, 7] = e[:, 6] / _POS_SCALE_Y
        out[:n, 8] = e[:, 7] / _POS_SCALE_X
        out[:n, 9] = e[:, 8] / _POS_SCALE_Y
        np.clip(out, -_STATE_LIMIT, _STATE_LIMIT, out=out)
    return out


def make_observation(o: Observation, max_entities: int) -> dict:
    return {"image": o.image.copy(), "state": state_vector(o), "entities": entity_matrix(o, max_entities)}


def compute_reward(prev: Observation, o: Observation, rc: RewardConfig) -> tuple[float, float]:
    """Returns (reward, boss damage dealt this step)."""
    damage = max(0.0, prev.boss_hp - o.boss_hp)
    reward = rc.damage * damage / o.boss_hp_max if o.boss_hp_max > 0 else 0.0
    reward -= rc.hp_loss * max(0, prev.hp - o.hp)
    reward -= rc.time
    if o.won and not prev.won:
        reward += rc.win
    if o.dead and not prev.dead:
        reward -= rc.death
    return float(reward), float(damage)


def is_terminal(o: Observation) -> bool:
    return bool(o.dead or o.level_ending)


def make_info(o: Observation, damage: float, episode_step: int) -> dict:
    info = o.info()
    info["damage_dealt"] = damage
    info["episode_step"] = episode_step
    info["entity_count"] = len(o.entities)
    return info


# ---- gymnasium env ---------------------------------------------------------------------------------

class CupheadEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 15}

    state_vector = staticmethod(state_vector)

    def __init__(self, host: str = "127.0.0.1", port: int = 5000, *, frame_skip: int = 4,
                 max_episode_steps: int | None = 10_000, reward: RewardConfig | None = None,
                 max_entities: int = 16, always_shoot: bool = True, render_mode: str | None = None,
                 client_timeout: float = 120.0):
        super().__init__()
        if not 1 <= frame_skip <= 255:
            raise ValueError("frame_skip must be in [1, 255]")
        self.host, self.port, self.client_timeout = host, port, client_timeout
        self.frame_skip = frame_skip
        self.max_episode_steps = max_episode_steps
        self.reward_config = reward or RewardConfig()
        self.max_entities = max_entities
        self.render_mode = render_mode

        self.client: CupheadClient | None = None
        self._connect()

        self.action_spec = ActionSpec(always_shoot)
        self.action_space = self.action_spec.space
        self.observation_space = observation_space(self.client.height, self.client.width, max_entities,
                                                   self.client.channels)

        self._last: Observation | None = None
        self._steps = 0

    def _connect(self) -> None:
        if self.client is not None:
            self.client.close()
        self.client = CupheadClient(self.host, self.port, timeout=self.client_timeout)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        try:
            obs = self.client.reset()
        except (ConnectionError, OSError):
            self._connect()  # the game was restarted or the socket dropped: reconnect once
            obs = self.client.reset()
        self._last = obs
        self._steps = 0
        return make_observation(obs, self.max_entities), make_info(obs, 0.0, 0)

    def step(self, action):
        if self._last is None:
            raise RuntimeError("call reset() before step()")
        h, v, buttons = self.action_spec.decode(action)
        prev = self._last
        obs = self.client.step(h, v, buttons, self.frame_skip)
        self._last = obs
        self._steps += 1

        reward, damage = compute_reward(prev, obs, self.reward_config)
        terminated = is_terminal(obs)
        truncated = (not terminated and self.max_episode_steps is not None
                     and self._steps >= self.max_episode_steps)
        return (make_observation(obs, self.max_entities), reward, terminated, truncated,
                make_info(obs, damage, self._steps))

    def decode_action(self, action) -> tuple[int, int, int]:
        return self.action_spec.decode(action)

    def encode_action(self, h: int = 0, v: int = 0, buttons: int = 0) -> np.ndarray:
        return self.action_spec.encode(h, v, buttons)

    def render(self):
        if self.render_mode == "rgb_array" and self._last is not None:
            return self._last.image.copy()
        return None

    def close(self):
        if self.client is not None:
            self.client.close()
            self.client = None


def make_env_fns(ports, **kwargs):
    """One env constructor per game instance, for vectorized envs:

        gym.vector.AsyncVectorEnv(make_env_fns([5000, 5001, 5002]))
        stable_baselines3.common.vec_env.SubprocVecEnv(make_env_fns(range(5000, 5005)))

    Start the instances with `python -m scripts.launch_games --n N`. For training without
    reset stalls, see async_collector.AsyncCollector instead.
    """
    def make(port):
        return lambda: CupheadEnv(port=port, **kwargs)
    return [make(p) for p in ports]
