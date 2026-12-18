"""Offline tests for AsyncCollector / AsyncRolloutStore against fake game servers."""
import time
import unittest

import numpy as np

from src.env.async_collector import AsyncCollector, AsyncRolloutStore, Batch
from src.env.cuphead_env import ENTITY_FEATURES
from src.env.fake_server import FakeGame, FakeServer
from src.env.protocol import Button


def random_actions(n, rng, nvec=(3, 3, 2, 2, 2, 2)):
    return np.stack([rng.integers(0, k, n) for k in nvec], 1).astype(np.int64)  # n may be 0


class CollectorTest(unittest.TestCase):
    def setUp(self):
        # Player dies every 20 frames (5 steps at frame_skip 4) -> frequent resets.
        self.servers = [FakeServer(game=FakeGame(hp=1, hit_every=20, boss_hp=1e9, reset_delay=d)).start()
                        for d in (0.0, 0.0, 0.3)]
        self.collector = AsyncCollector([s.port for s in self.servers], timeout=5, max_entities=4)

    def tearDown(self):
        self.collector.close()
        for s in self.servers:
            s.close()

    def run_for(self, seconds, no_dash=True):
        rng = np.random.default_rng(0)
        rows = []
        self.collector.reset_all()
        t0 = time.monotonic()
        while time.monotonic() - t0 < seconds:
            b = self.collector.recv()
            rows.extend(zip(b.env_ids.tolist(), b.first.tolist(), b.terminated.tolist(), b.rewards.tolist()))
            m = b.needs_action
            spec = self.collector.action_spec
            actions = random_actions(int(m.sum()), rng, spec.nvec)
            if no_dash:
                actions[:, 2 + spec.buttons.index(Button.DASH)] = 0  # dashing dodges the fake hits
            self.collector.send(b.env_ids[m], actions)
        return rows

    def test_slow_reset_does_not_stall_others(self):
        rows = self.run_for(1.5)
        steps = {i: sum(1 for r in rows if r[0] == i and not r[1]) for i in range(3)}
        # The slow env needs 0.3 s per 5-step episode (<= ~25 steps in 1.5 s). In a lockstep vec env the
        # fast envs could never get ahead of it.
        self.assertLessEqual(steps[2], 30, steps)
        self.assertGreater(steps[0], 5 * steps[2], steps)
        self.assertGreater(steps[1], 5 * steps[2], steps)

    def test_episode_boundaries(self):
        rows = self.run_for(0.5)
        for env in range(3):
            seq = [r for r in rows if r[0] == env]
            self.assertTrue(seq[0][1], "an env's first row must be a reset observation")
            for prev, cur in zip(seq, seq[1:]):
                if prev[2]:
                    self.assertTrue(cur[1], "after a terminal row the next row must be first=True")
            for r in seq:
                if r[1]:
                    self.assertEqual(r[3], 0.0)

    def test_observation_layout(self):
        self.collector.reset_all()
        b = self.collector.recv()
        self.assertEqual(b.obs["image"].shape[1:], (128, 128, 3))
        self.assertEqual(b.obs["entities"].shape[1:], (4, len(ENTITY_FEATURES)))
        ent = b.obs["entities"][0]
        self.assertEqual(ent[:2, 0].tolist(), [1.0, 1.0])     # two entities present
        self.assertEqual(ent[2:, 0].tolist(), [0.0, 0.0])     # padding
        self.assertEqual(ent[0, 1:3].tolist(), [1.0, 1.0])    # first: projectile, parryable
        self.assertTrue(self.collector.single_observation_space.contains({k: v[0] for k, v in b.obs.items()}))

    def test_shoot_held_by_default(self):
        self.collector.reset_all()
        b = self.collector.recv()
        self.collector.send(b.env_ids, random_actions(len(b), np.random.default_rng(0)))
        self.collector.recv()
        for s in self.servers:
            if s.game.commands[-1][0] == 0:
                self.assertTrue(s.game.commands[-1][4] & Button.SHOOT)

    def test_send_validation(self):
        self.collector.reset_all()
        b = self.collector.recv()
        self.collector.send(b.env_ids[:1], random_actions(1, np.random.default_rng(0)))
        with self.assertRaises(RuntimeError):
            self.collector.send(b.env_ids[:1], random_actions(1, np.random.default_rng(0)))


def make_batch(env, reward=0.0, terminated=False, truncated=False, first=False):
    return Batch(env_ids=np.array([env]), obs={"state": np.zeros((1, 2), np.float32)},
                 rewards=np.array([reward], np.float32), terminated=np.array([terminated]),
                 truncated=np.array([truncated]), first=np.array([first]))


class RolloutStoreTest(unittest.TestCase):
    def act(self, store, env, value):
        store.add_actions([env], {"state": np.zeros((1, 2), np.float32)}, np.zeros((1, 7)), [0.0], [value])

    def test_gae_matches_hand_computation(self):
        g, lam = 0.9, 0.8
        s = AsyncRolloutStore(2)
        # env 0: V = 1.0, 2.0, 3.0 with rewards 1, 2, 3; the last step terminates.
        s.add_results(make_batch(0, first=True), [1.0]); self.act(s, 0, 1.0)
        s.add_results(make_batch(0, reward=1.0), [2.0]); self.act(s, 0, 2.0)
        s.add_results(make_batch(0, reward=2.0), [3.0]); self.act(s, 0, 3.0)
        s.add_results(make_batch(0, reward=3.0, terminated=True), [9.0])
        # env 1: one step, truncated: bootstrap with V(final obs) = 5.
        s.add_results(make_batch(1, first=True), [0.5]); self.act(s, 1, 0.5)
        s.add_results(make_batch(1, reward=1.0, truncated=True), [5.0])
        self.assertEqual(s.num_steps, 4)

        d = s.build(g, lam)
        d2 = 3.0 + 0.0 - 3.0
        d1 = 2.0 + g * 3.0 - 2.0
        d0 = 1.0 + g * 2.0 - 1.0
        a2 = d2
        a1 = d1 + g * lam * a2
        a0 = d0 + g * lam * a1
        a_trunc = 1.0 + g * 5.0 - 0.5
        np.testing.assert_allclose(d["advantage"], [a0, a1, a2, a_trunc], rtol=1e-6)
        np.testing.assert_allclose(d["return"], d["advantage"] + np.array([1, 2, 3, 0.5]), rtol=1e-6)
        self.assertEqual(s.num_steps, 0)

    def test_open_steps_survive_build(self):
        s = AsyncRolloutStore(1)
        s.add_results(make_batch(0, first=True), [1.0]); self.act(s, 0, 1.0)
        s.add_results(make_batch(0, reward=1.0), [2.0]); self.act(s, 0, 2.0)
        d = s.build(0.99, 0.95)
        self.assertEqual(len(d["advantage"]), 1)
        np.testing.assert_allclose(d["advantage"], [1.0 + 0.99 * 2.0 - 1.0], rtol=1e-6)  # bootstrapped
        s.add_results(make_batch(0, reward=5.0, terminated=True), [0.0])
        self.assertEqual(len(s.build()["advantage"]), 1)


if __name__ == "__main__":
    unittest.main()
