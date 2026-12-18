"""Prioritized n-step replay with frame stacking, all in preallocated numpy arrays.

Memory layout
  * Frames: one row per observation that arrives from a game (image uint8, state, entities), in a
    ring of `frame_capacity` rows addressed by a global frame id (gid). Each row also stores the gids
    of its frame stack (oldest..current); at an episode start the first frame is repeated.
  * Transitions: (obs gid, next obs gid, action, n-step return, discount) in a ring of `capacity`
    rows, with a sum tree of priorities.
  Each frame is stored once, though it serves as "obs" of one transition and "next obs" of another
  and appears in several stacks. That halves memory compared with storing obs/next_obs pairs.
  84x84 grayscale: ~7 KB per frame, so 100k transitions is about 0.85 GB.

Data arrives per env, in order (see AsyncCollector rows):
    replay.add(env, image, state, entities, reward, terminated, truncated, first, action)
where `action` is the action the actor took on this observation (None if the episode ended).
n-step targets are assembled per env; truncated episodes bootstrap from their final observation,
terminated ones get discount 0.
"""
from __future__ import annotations

from collections import deque

import numpy as np


class SumTree:
    """Sum tree over `capacity` leaves with vectorized update and search."""

    def __init__(self, capacity: int):
        self.size = 1
        while self.size < capacity:
            self.size *= 2
        self.capacity = capacity
        self.tree = np.zeros(2 * self.size, np.float64)

    @property
    def total(self) -> float:
        return float(self.tree[1])

    def leaves(self, idx: np.ndarray) -> np.ndarray:
        return self.tree[idx + self.size]

    def update(self, idx: np.ndarray, values: np.ndarray) -> None:
        pos = np.asarray(idx, np.int64) + self.size
        self.tree[pos] = values
        pos = np.unique(pos // 2)
        while pos[0] >= 1:
            self.tree[pos] = self.tree[2 * pos] + self.tree[2 * pos + 1]
            if pos[0] == 1:
                break
            pos = np.unique(pos // 2)

    def find(self, values: np.ndarray) -> np.ndarray:
        """Leaf index for each prefix-sum value in [0, total)."""
        values = np.asarray(values, np.float64).copy()
        idx = np.ones(len(values), np.int64)
        while idx[0] < self.size:
            left = self.tree[2 * idx]
            right = values >= left
            values -= left * right
            idx = 2 * idx + right
        return np.minimum(idx - self.size, self.capacity - 1)


class PrioritizedReplay:
    def __init__(self, capacity: int, num_envs: int, image_shape: tuple | None, state_dim: int,
                 entity_shape: tuple, num_branches: int, *, stack: int = 4, n_step: int = 3,
                 gamma: float = 0.99, alpha: float = 0.5, eps: float = 1e-6, seed: int = 0):
        self.capacity = capacity
        self.stack = stack
        self.n_step = n_step
        self.gamma = gamma
        self.alpha = alpha
        self.eps = eps
        self.rng = np.random.default_rng(seed)

        # Frames must outlive every transition that references them (incl. its stack).
        # Episodes have one more frame than transitions (the final frame), hence the 10% headroom.
        self.frame_capacity = int(capacity * 1.1) + num_envs * (n_step + stack + 2) + 1024
        fc = self.frame_capacity
        self.image_shape = tuple(image_shape) if image_shape is not None else None
        self.images = np.zeros((fc, *image_shape), np.uint8) if image_shape is not None else None
        self.states = np.zeros((fc, state_dim), np.float32)
        self.entities = np.zeros((fc, *entity_shape), np.float32)
        self.stack_ids = np.zeros((fc, stack), np.int64)
        self.frame_count = 0

        self.t_obs = np.zeros(capacity, np.int64)
        self.t_next = np.zeros(capacity, np.int64)
        self.t_action = np.zeros((capacity, num_branches), np.int64)
        self.t_return = np.zeros(capacity, np.float32)
        self.t_discount = np.zeros(capacity, np.float32)
        self.t_count = 0
        self.tree = SumTree(capacity)
        self.max_priority = 1.0

        self._last_stack: list[np.ndarray | None] = [None] * num_envs
        self._pending: list[deque] = [deque() for _ in range(num_envs)]

    def __len__(self) -> int:
        return min(self.t_count, self.capacity)

    @property
    def memory_bytes(self) -> int:
        arrays = [self.states, self.entities, self.stack_ids, self.t_obs, self.t_next, self.t_action,
                  self.t_return, self.t_discount, self.tree.tree]
        if self.images is not None:
            arrays.append(self.images)
        return sum(a.nbytes for a in arrays)

    # ---- writing -----------------------------------------------------------------------------------

    def _add_frame(self, env: int, image, state, entities, first: bool) -> int:
        gid = self.frame_count
        slot = gid % self.frame_capacity
        if self.images is not None:
            self.images[slot] = image
        self.states[slot] = state
        self.entities[slot] = entities
        last = self._last_stack[env]
        stack = np.full(self.stack, gid, np.int64) if (first or last is None) else np.append(last[1:], gid)
        self.stack_ids[slot] = stack
        self._last_stack[env] = stack
        self.frame_count += 1
        return gid

    def add(self, env: int, image, state, entities, reward: float, terminated: bool, truncated: bool,
            first: bool, action=None) -> None:
        gid = self._add_frame(env, image, state, entities, first)
        pending = self._pending[env]
        if first:
            pending.clear()  # anything left belongs to an episode that was cut off without a final row
        else:
            for p in pending:                       # p = [obs gid, action, return, k]
                p[2] += (self.gamma ** p[3]) * reward
                p[3] += 1
            if terminated:
                for p in pending:
                    self._emit(p[0], p[1], p[2], 0.0, gid)
                pending.clear()
            elif truncated:
                for p in pending:
                    self._emit(p[0], p[1], p[2], self.gamma ** p[3], gid)
                pending.clear()
            elif pending and pending[0][3] >= self.n_step:
                p = pending.popleft()
                self._emit(p[0], p[1], p[2], self.gamma ** p[3], gid)
        if action is not None and not (terminated or truncated):
            pending.append([gid, np.asarray(action, np.int64), 0.0, 0])

    def _emit(self, obs_gid, action, ret, discount, next_gid) -> None:
        i = self.t_count % self.capacity
        self.t_obs[i] = obs_gid
        self.t_next[i] = next_gid
        self.t_action[i] = action
        self.t_return[i] = ret
        self.t_discount[i] = discount
        self.tree.update(np.array([i]), np.array([self.max_priority ** self.alpha]))
        self.t_count += 1

    # ---- sampling ----------------------------------------------------------------------------------

    def _valid(self, idx: np.ndarray) -> np.ndarray:
        oldest = self.stack_ids[self.t_obs[idx] % self.frame_capacity, 0]
        return (self.frame_count - oldest < self.frame_capacity) & (self.frame_count - self.t_obs[idx] < self.frame_capacity)

    def _gather(self, gids: np.ndarray) -> dict:
        slots = gids % self.frame_capacity
        out = {"state": self.states[slots], "entities": self.entities[slots]}
        if self.images is not None:
            out["image"] = self.images[self.stack_ids[slots] % self.frame_capacity]  # (B, stack, H, W, C)
        return out

    def sample(self, batch_size: int, beta: float) -> dict:
        n = len(self)
        if n == 0:
            raise ValueError("replay is empty")
        idx = None
        for _ in range(10):
            total = self.tree.total
            u = (np.arange(batch_size) + self.rng.random(batch_size)) * (total / batch_size)
            idx = self.tree.find(u)
            idx = np.where(idx < n, idx, self.rng.integers(0, n, batch_size))
            bad = ~self._valid(idx)
            if not bad.any():
                break
            self.tree.update(idx[bad], np.zeros(int(bad.sum())))  # frames overwritten: retire for good
        probs = self.tree.leaves(idx) / max(self.tree.total, 1e-12)
        weights = (n * np.maximum(probs, 1e-12)) ** (-beta)
        weights /= weights.max()
        return {
            "idx": idx,
            "obs": self._gather(self.t_obs[idx]),
            "next_obs": self._gather(self.t_next[idx]),
            "action": self.t_action[idx],
            "return": self.t_return[idx],
            "discount": self.t_discount[idx],
            "weight": weights.astype(np.float32),
        }

    def update_priorities(self, idx: np.ndarray, priorities: np.ndarray) -> None:
        p = np.abs(np.asarray(priorities, np.float64)) + self.eps
        self.tree.update(idx, p ** self.alpha)
        self.max_priority = max(self.max_priority, float(p.max()))
