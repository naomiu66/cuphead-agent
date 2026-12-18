"""Offline tests for the protocol, client and Gymnasium env against the fake server.

    cd python-agent && python -m unittest discover -s tests -v
"""
import unittest

import numpy as np
from gymnasium.utils.env_checker import check_env

from src.env.cuphead_client import CupheadClient
import gymnasium as gym

from src.env.cuphead_env import STATE_FEATURES, ActionSpec, CupheadEnv, RewardConfig, make_env_fns
from src.env.fake_server import FakeGame, FakeServer
from src.env.protocol import (COMMAND, HELLO, STATE, Button, decode_observation, encode_command,
                              encode_observation)


class ProtocolTest(unittest.TestCase):
    def test_sizes_match_plugin(self):
        self.assertEqual(HELLO.size, 12)
        self.assertEqual(COMMAND.size, 6)      # ActionCommand.Size in Protocol.cs
        self.assertEqual(STATE.size, 74)

    def test_command_encoding(self):
        raw = encode_command(0, 4, -1, 1, Button.JUMP | Button.EX)
        self.assertEqual(raw, bytes([0, 4, 0xFF, 1, 17, 0]))
        with self.assertRaises(ValueError):
            encode_command(0, 4, 2, 0, 0)
        with self.assertRaises(ValueError):
            encode_command(0, 256, 0, 0, 0)

    def test_observation_roundtrip(self):
        obs = FakeGame(width=16, height=8).observation()
        raw = encode_observation(obs)
        self.assertEqual(int.from_bytes(raw[:4], "little"), len(raw) - 4)
        back = decode_observation(raw[4:], 16, 8)
        self.assertEqual(back.info(), obs.info())
        np.testing.assert_array_equal(back.image, obs.image)
        with self.assertRaises(ValueError):
            decode_observation(raw[4:-1], 16, 8)


class ClientTest(unittest.TestCase):
    def setUp(self):
        self.server = FakeServer().start()
        self.client = CupheadClient(port=self.server.port, timeout=5)

    def tearDown(self):
        self.client.close()
        self.server.close()

    def test_hello_and_reset(self):
        self.assertEqual((self.client.width, self.client.height, self.client.channels), (128, 128, 3))
        obs = self.client.reset()
        self.assertEqual(obs.id, 0)
        self.assertEqual(obs.frame, 0)
        self.assertEqual(obs.image.shape, (128, 128, 3))
        self.assertEqual(obs.image[0, 0, 0], 255)   # top row marker
        self.assertEqual(obs.image[-1, 0, 2], 255)  # bottom row marker

    def test_step_sends_inputs(self):
        self.client.reset()
        obs = self.client.step(h=1, v=-1, buttons=Button.SHOOT | Button.DASH, frames=7)
        self.assertEqual(self.server.game.commands[-1], (0, 7, 1, -1, 6))
        self.assertEqual(obs.id, 1)
        self.assertEqual(obs.frame, 7)
        self.assertEqual(obs.boss_hp, obs.boss_hp_max - 7)
        with self.assertRaises(ValueError):
            self.client.step(frames=0)


class EnvTest(unittest.TestCase):
    def setUp(self):
        self.server = FakeServer(game=FakeGame(boss_hp=40, hp=3, hit_every=30)).start()
        self.env = CupheadEnv(port=self.server.port, frame_skip=4, client_timeout=5,
                              reward=RewardConfig(damage=10, hp_loss=1, win=10, death=2))

    def tearDown(self):
        self.env.close()
        self.server.close()

    def test_gymnasium_api(self):
        check_env(self.env, skip_render_check=True)

    def test_spaces(self):
        obs, info = self.env.reset()
        self.assertTrue(self.env.observation_space.contains(obs))
        self.assertEqual(obs["state"].shape, (len(STATE_FEATURES),))
        self.assertEqual(info["hp"], 3)

    def test_action_codec(self):
        # default: SHOOT is always held and not part of the action
        self.assertEqual(list(self.env.action_space.nvec), [3, 3, 2, 2, 2, 2])
        a = self.env.encode_action(-1, 1, Button.JUMP | Button.EX)
        self.assertEqual(self.env.decode_action(a), (-1, 1, int(Button.JUMP | Button.EX | Button.SHOOT)))
        self.assertTrue(self.env.action_space.contains(a))
        self.assertEqual(self.env.decode_action([1, 1, 0, 0, 0, 0]), (0, 0, int(Button.SHOOT)))
        # opt-out: the agent controls SHOOT
        spec = ActionSpec(always_shoot=False)
        self.assertEqual(spec.nvec, [3, 3, 2, 2, 2, 2, 2])
        self.assertEqual(spec.decode([1, 1, 0, 0, 0, 0, 0]), (0, 0, 0))
        self.assertEqual(spec.decode(spec.encode(1, -1, Button.SHOOT | Button.DASH)), (1, -1, int(Button.SHOOT | Button.DASH)))
        with self.assertRaises(ValueError):
            self.env.decode_action([1, 1, 0, 0, 0, 0, 0])

    def test_shoot_is_sent_every_step(self):
        self.env.reset()
        for a in ([0, 1, 0, 0, 0, 0], [2, 0, 1, 1, 1, 1]):
            self.env.step(a)
            self.assertTrue(self.server.game.commands[-1][4] & Button.SHOOT)

    def test_win_episode_rewards(self):
        self.env.reset()
        shoot_and_dash = self.env.encode_action(0, 0, Button.DASH)  # SHOOT is implied
        total, terminated, steps = 0.0, False, 0
        while not terminated:
            _, r, terminated, truncated, info = self.env.step(shoot_and_dash)
            total += r
            steps += 1
            self.assertFalse(truncated)
        self.assertTrue(info["won"])
        self.assertEqual(steps, 10)                 # 40 hp / (4 frames * 1 dmg)
        self.assertAlmostEqual(total, 10 + 10)      # full damage + win bonus

    def test_death_episode_rewards(self):
        self.env.close()  # the fake server serves one client at a time
        self.env = env = CupheadEnv(port=self.server.port, frame_skip=4, client_timeout=5, always_shoot=False,
                                    reward=RewardConfig(damage=10, hp_loss=1, win=10, death=2))
        env.reset()
        idle = env.encode_action(0, 0, 0)
        total, terminated = 0.0, False
        while not terminated:
            _, r, terminated, _, info = env.step(idle)
            total += r
        self.assertTrue(info["dead"])
        self.assertFalse(info["won"])
        self.assertAlmostEqual(total, -3 - 2)       # 3 hp lost + death penalty

    def test_truncation(self):
        self.env.max_episode_steps = 3
        self.env.reset()
        dash = self.env.encode_action(0, 0, Button.DASH)
        results = [self.env.step(dash)[3] for _ in range(3)]
        self.assertEqual(results, [False, False, True])

    def test_reconnect_on_reset(self):
        self.env.reset()
        self.env.client.sock.close()
        obs, info = self.env.reset()
        self.assertEqual(info["id"], 0)


class VectorEnvTest(unittest.TestCase):
    def test_one_env_per_instance(self):
        servers = [FakeServer().start() for _ in range(3)]
        try:
            venv = gym.vector.SyncVectorEnv(make_env_fns([s.port for s in servers], client_timeout=5))
            obs, _ = venv.reset(seed=0)
            self.assertEqual(obs["image"].shape, (3, 128, 128, 3))
            actions = np.stack([ActionSpec().encode(h, 0, 0) for h in (-1, 0, 1)])
            obs, rewards, *_ = venv.step(actions)
            self.assertEqual(obs["state"].shape, (3, len(STATE_FEATURES)))
            self.assertEqual([s.game.commands[-1][2] for s in servers], [-1, 0, 1])  # each env hit its own port
            self.assertTrue(all(s.game.commands[-1][4] & Button.SHOOT for s in servers))
            venv.close()
        finally:
            for s in servers:
                s.close()


class GrayscaleTest(unittest.TestCase):
    def test_gray_84(self):
        server = FakeServer(game=FakeGame(width=84, height=84, channels=1)).start()
        try:
            env = CupheadEnv(port=server.port, client_timeout=5)
            obs, _ = env.reset()
            self.assertEqual(obs["image"].shape, (84, 84, 1))
            self.assertTrue(env.observation_space.contains(obs))
            env.close()
        finally:
            server.close()


if __name__ == "__main__":
    unittest.main()
