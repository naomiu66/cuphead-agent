"""Asynchronous data collection over several game instances, without reset stalls.

A synchronous vector env (SubprocVecEnv, gym.vector.*) steps every env together, so each level reload
(~0.5 s) stops all of them. Here every game runs independently: `recv()` returns whichever envs have a
result ready, and an env that is reloading simply doesn't appear until it's done.

    collector = AsyncCollector(ports=range(5000, 5005), frame_skip=4)
    collector.reset_all()
    while training:
        batch = collector.recv()                       # some subset of envs
        actions = policy(batch.obs)                    # one action per returned env
        collector.send(batch.env_ids, actions)         # ignored for envs that just ended (auto-reset)

Per returned env, a batch row is one of:
  * first=True:  the first observation of a new episode (after reset); reward 0, not done.
  * first=False: the result of the previous action: reward, terminated, truncated.
    If terminated or truncated, the collector has already started a reset; `obs` is the final
    observation (use it to bootstrap the value on truncation) and the env's next row will be first=True.

`batch.obs` arrays are views into buffers that are preallocated once and reused by the next recv():
copy what you keep (the replay buffer and AsyncRolloutStore copy their rows).

`AsyncRolloutStore` turns this stream back into per-env trajectories with GAE for PPO-style training.
Everything runs in one process with plain sockets; image decoding is ~0.1 ms per observation.
"""
from __future__ import annotations

import selectors
import time
from dataclasses import dataclass, field

import numpy as np

from .cuphead_client import CupheadClient
from .cuphead_env import (ActionSpec, RewardConfig, compute_reward, entity_matrix, is_terminal, make_info,
                          observation_space, state_vector)
from .protocol import CMD_RESET, CMD_STEP, Observation, encode_command

_IDLE, _RESETTING, _STEPPING, _AWAITING_ACTION = range(4)


@dataclass
class Batch:
    env_ids: np.ndarray           # (n,) int64
    obs: dict                     # each value stacked along axis 0; views into a reused buffer
    rewards: np.ndarray           # (n,) float32
    terminated: np.ndarray        # (n,) bool
    truncated: np.ndarray         # (n,) bool
    first: np.ndarray             # (n,) bool, obs starts a new episode
    infos: list = field(default_factory=list)

    def __len__(self):
        return len(self.env_ids)

    @property
    def needs_action(self) -> np.ndarray:
        """Rows whose env waits for an action (everything except finished episodes)."""
        return ~(self.terminated | self.truncated)


class AsyncCollector:
    def __init__(self, ports, host: str = "127.0.0.1", *, frame_skip: int = 4,
                 max_episode_steps: int | None = 10_000, reward: RewardConfig | None = None,
                 max_entities: int = 16, always_shoot: bool = True, timeout: float = 120.0,
                 batch_window: float = 0.004):
        """`batch_window`: after the first env is ready, wait up to this long (s) for the other stepping envs
        to join the batch, so the policy runs on bigger batches. Envs that are reloading are never waited for."""
        self.ports = list(ports)
        self.num_envs = len(self.ports)
        self.frame_skip = frame_skip
        self.max_episode_steps = max_episode_steps
        self.reward_config = reward or RewardConfig()
        self.max_entities = max_entities
        self.timeout = timeout
        self.batch_window = batch_window

        self.clients = [CupheadClient(host, p, timeout=timeout) for p in self.ports]
        c0 = self.clients[0]
        if any((c.width, c.height, c.channels) != (c0.width, c0.height, c0.channels) for c in self.clients):
            raise ValueError("all game instances must use the same image size and channels")
        self.single_observation_space = observation_space(c0.height, c0.width, max_entities, c0.channels)
        self.action_spec = ActionSpec(always_shoot)
        self.single_action_space = self.action_spec.space

        # Preallocated batch buffers: rows are written in place, recv() returns views of the first n rows.
        self._buf = {k: np.zeros((self.num_envs, *sp.shape), sp.dtype)
                     for k, sp in self.single_observation_space.spaces.items()}

        self._selector = selectors.DefaultSelector()
        for i, c in enumerate(self.clients):
            self._selector.register(c.sock, selectors.EVENT_READ, i)
        self._state = [_IDLE] * self.num_envs
        self._last: list[Observation | None] = [None] * self.num_envs
        self._steps = [0] * self.num_envs
        self._return = [0.0] * self.num_envs

        self.total_steps = 0          # env steps completed (not counting resets)
        self.episodes = 0

    # ---- control -----------------------------------------------------------------------------------

    def reset_all(self) -> None:
        for i in range(self.num_envs):
            self._start_reset(i)

    def _start_reset(self, i: int) -> None:
        self.clients[i].sock.sendall(encode_command(CMD_RESET))
        self._state[i] = _RESETTING

    def send(self, env_ids, actions) -> None:
        """Send one action per env id. Rows of finished episodes are ignored (that env is resetting)."""
        for i, a in zip(np.asarray(env_ids).reshape(-1), actions):
            i = int(i)
            if self._state[i] == _RESETTING:
                continue
            if self._state[i] != _AWAITING_ACTION:
                raise RuntimeError(f"env {i} is not waiting for an action (state {self._state[i]})")
            h, v, buttons = self.action_spec.decode(a)
            self.clients[i].sock.sendall(encode_command(CMD_STEP, self.frame_skip, h, v, buttons))
            self._state[i] = _STEPPING

    def recv(self, timeout: float | None = None) -> Batch:
        """Block until at least one env has a result, then gather every env ready within batch_window."""
        busy = [i for i, s in enumerate(self._state) if s in (_RESETTING, _STEPPING)]
        stepping = {i for i in busy if self._state[i] == _STEPPING}  # the only ones worth waiting for
        if not busy:
            raise RuntimeError("no env is running: call reset_all() or send() first")
        timeout = self.timeout if timeout is None else timeout

        ready: list[int] = []
        deadline = time.monotonic() + timeout
        window_end = None
        while True:
            # Block only until the first env is ready (select wakes up on readiness). During the batch
            # window, poll without sleeping: on Windows a select() timeout below ~15.6 ms is rounded up
            # to a full timer tick, which would cost more than the window itself.
            wait = 0.0 if window_end is not None else max(0.0, deadline - time.monotonic())
            for key, _ in self._selector.select(wait):
                i = key.data
                if i not in ready and self._state[i] in (_RESETTING, _STEPPING):
                    ready.append(i)
            if ready and window_end is None:
                window_end = time.monotonic() + self.batch_window
            if ready and (stepping.issubset(ready) or time.monotonic() >= window_end):
                break
            if not ready and time.monotonic() >= deadline:
                raise TimeoutError(f"no env answered within {timeout}s")

        ready.sort()
        n = len(ready)
        rewards = np.zeros(n, np.float32)
        terminated = np.zeros(n, bool)
        truncated = np.zeros(n, bool)
        first = np.zeros(n, bool)
        infos = []
        for row, i in enumerate(ready):
            o, rewards[row], terminated[row], truncated[row], first[row], info = self._receive(i)
            self._buf["image"][row] = o.image
            self._buf["state"][row] = state_vector(o)
            self._buf["entities"][row] = entity_matrix(o, self.max_entities)
            infos.append(info)
        return Batch(env_ids=np.array(ready, np.int64), obs={k: v[:n] for k, v in self._buf.items()},
                     rewards=rewards, terminated=terminated, truncated=truncated, first=first, infos=infos)

    def _receive(self, i: int):
        o = self.clients[i]._observation()
        state = self._state[i]
        if state == _RESETTING:
            self._last[i], self._steps[i], self._return[i] = o, 0, 0.0
            self._state[i] = _AWAITING_ACTION
            return o, 0.0, False, False, True, make_info(o, 0.0, 0)

        prev = self._last[i]
        reward, damage = compute_reward(prev, o, self.reward_config)
        self._last[i] = o
        self._steps[i] += 1
        self._return[i] += reward
        self.total_steps += 1
        terminated = is_terminal(o)
        truncated = (not terminated and self.max_episode_steps is not None
                     and self._steps[i] >= self.max_episode_steps)
        info = make_info(o, damage, self._steps[i])
        if terminated or truncated:
            info["episode"] = {"r": self._return[i], "l": self._steps[i]}
            self.episodes += 1
            self._start_reset(i)  # auto-reset: starts loading now, the others keep running
        else:
            self._state[i] = _AWAITING_ACTION
        return o, reward, terminated, truncated, False, info

    def close(self) -> None:
        self._selector.close()
        for c in self.clients:
            c.close()


class AsyncRolloutStore:
    """Rebuilds per-env trajectories from AsyncCollector batches and computes GAE for PPO.

        batch = collector.recv()
        values = critic(batch.obs)                       # V(obs) for every row
        store.add_results(batch, values)                 # closes the previous step of these envs
        m = batch.needs_action
        actions, logp = actor(batch.obs, rows=m)
        store.add_actions(batch.env_ids[m], select(batch.obs, m), actions, logp, values[m])
        collector.send(batch.env_ids[m], actions)
        if store.num_steps >= n_steps:
            data = store.build(gamma, gae_lambda)        # flat arrays, ready for minibatches

    A step is "closed" once its reward is known. Its bootstrap value is V(next obs), which is 0 if
    the episode terminated and V(final obs) if it was truncated. Steps still waiting for their
    result stay open across build() calls.
    """

    def __init__(self, num_envs: int):
        self.num_envs = num_envs
        self._open: list[dict | None] = [None] * num_envs
        self._closed: list[list[dict]] = [[] for _ in range(num_envs)]
        self.num_steps = 0

    def add_results(self, batch: Batch, values: np.ndarray) -> None:
        values = np.asarray(values, np.float32).reshape(-1)
        for row, i in enumerate(batch.env_ids):
            i = int(i)
            if batch.first[row]:
                self._open[i] = None  # a step left open by an interrupted episode can't be completed
                continue
            step = self._open[i]
            if step is None:
                continue  # result of an action sent before this store existed
            terminated, truncated = bool(batch.terminated[row]), bool(batch.truncated[row])
            step["reward"] = float(batch.rewards[row])
            step["next_value"] = 0.0 if terminated else float(values[row])
            step["end"] = terminated or truncated
            self._closed[i].append(step)
            self._open[i] = None
            self.num_steps += 1

    def add_actions(self, env_ids, obs: dict, actions, logp, values) -> None:
        for row, i in enumerate(np.asarray(env_ids).reshape(-1)):
            self._open[int(i)] = {
                "obs": {k: v[row].copy() for k, v in obs.items()},  # batch obs are reused buffers
                "action": np.asarray(actions[row]), "logp": float(logp[row]), "value": float(values[row]),
            }

    def build(self, gamma: float = 0.99, gae_lambda: float = 0.95) -> dict:
        """GAE over every env's closed steps; returns flat arrays and clears the closed steps."""
        out = {"obs": [], "action": [], "logp": [], "value": [], "advantage": [], "return": []}
        for i in range(self.num_envs):
            steps = self._closed[i]
            adv = np.zeros(len(steps), np.float32)
            next_adv = 0.0
            for t in range(len(steps) - 1, -1, -1):
                s = steps[t]
                last = t == len(steps) - 1
                delta = s["reward"] + gamma * s["next_value"] - s["value"]
                next_adv = delta + (0.0 if (s["end"] or last) else gamma * gae_lambda * next_adv)
                adv[t] = next_adv
            for s, a in zip(steps, adv):
                out["obs"].append(s["obs"])
                out["action"].append(s["action"])
                out["logp"].append(s["logp"])
                out["value"].append(s["value"])
                out["advantage"].append(a)
                out["return"].append(a + s["value"])
            self._closed[i] = []
        self.num_steps = 0
        obs = {k: np.stack([o[k] for o in out["obs"]]) for k in out["obs"][0]} if out["obs"] else {}
        return {"obs": obs, "action": np.stack(out["action"]) if out["action"] else np.zeros((0,)),
                **{k: np.asarray(out[k], np.float32) for k in ("logp", "value", "advantage", "return")}}
