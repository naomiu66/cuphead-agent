import unittest

import numpy as np
import torch

from src.rl.networks import BranchingRainbow, RandomShift, project_distribution, rainbow_loss
from src.rl.replay import PrioritizedReplay, SumTree

NVEC = [3, 3, 2, 2, 2, 2]


def make_replay(capacity=100, n_step=3, gamma=0.9, stack=4, image=(2, 2, 1), num_envs=2):
    return PrioritizedReplay(capacity, num_envs, image, 3, (2, 10), len(NVEC), stack=stack, n_step=n_step,
                             gamma=gamma, seed=0)


def feed(r, env, rewards, end="terminated", start_value=0, action=None):
    """One episode: first frame, then one row per reward. Frame image/state = running counter."""
    v = start_value
    a = np.zeros(len(NVEC), np.int64) if action is None else action
    r.add(env, np.full((2, 2, 1), v % 256, np.uint8), np.full(3, v, np.float32), np.zeros((2, 10)), 0.0, False, False,
          True, a)
    for k, rew in enumerate(rewards):
        v += 1
        last = k == len(rewards) - 1
        term, trunc = (last and end == "terminated"), (last and end == "truncated")
        r.add(env, np.full((2, 2, 1), v % 256, np.uint8), np.full(3, v, np.float32), np.zeros((2, 10)), rew, term, trunc,
              False, None if (term or trunc) else a)
    return v


def transitions(r):
    n = len(r)
    return sorted((float(r.states[r.t_obs[i] % r.frame_capacity, 0]), float(r.states[r.t_next[i] % r.frame_capacity, 0]),
                   round(float(r.t_return[i]), 6), round(float(r.t_discount[i]), 6)) for i in range(n))


class SumTreeTest(unittest.TestCase):
    def test_find_and_total(self):
        t = SumTree(5)
        t.update(np.arange(5), np.array([1.0, 0.0, 2.0, 3.0, 4.0]))
        self.assertAlmostEqual(t.total, 10.0)
        self.assertEqual(t.find(np.array([0.5, 1.0, 2.9, 3.0, 5.99, 6.0, 9.99])).tolist(), [0, 2, 2, 3, 3, 4, 4])
        t.update(np.array([4]), np.array([0.0]))
        self.assertAlmostEqual(t.total, 6.0)

    def test_sampling_follows_priorities(self):
        t = SumTree(4)
        t.update(np.arange(4), np.array([1.0, 2.0, 3.0, 4.0]))
        u = np.random.default_rng(0).random(100_000) * t.total
        freq = np.bincount(t.find(u), minlength=4) / 100_000
        np.testing.assert_allclose(freq, [0.1, 0.2, 0.3, 0.4], atol=0.01)


class ReplayTest(unittest.TestCase):
    def test_nstep_terminated(self):
        r = make_replay(n_step=3, gamma=0.5)
        feed(r, 0, [1, 2, 4, 8])            # frames 0..4, terminal at 4
        g = 0.5
        self.assertEqual(transitions(r), [
            (0.0, 3.0, 1 + g * 2 + g * g * 4, g ** 3),
            (1.0, 4.0, 2 + g * 4 + g * g * 8, 0.0),
            (2.0, 4.0, 4 + g * 8, 0.0),
            (3.0, 4.0, 8.0, 0.0),
        ])

    def test_nstep_truncated_bootstraps(self):
        r = make_replay(n_step=3, gamma=0.5)
        feed(r, 0, [1, 1], end="truncated")
        self.assertEqual(transitions(r), [(0.0, 2.0, 1.5, 0.25), (1.0, 2.0, 1.0, 0.5)])

    def test_interleaved_envs_and_cut_episode(self):
        r = make_replay(n_step=2, gamma=1.0)
        # env 1's episode is cut off (no terminal row) by a new first row: its open steps are dropped
        r.add(1, np.zeros((2, 2, 1)), np.full(3, 100.0), np.zeros((2, 10)), 0, False, False, True, np.zeros(6))
        r.add(1, np.zeros((2, 2, 1)), np.full(3, 101.0), np.zeros((2, 10)), 5, False, False, False, np.zeros(6))
        feed(r, 0, [1, 1, 1])
        feed(r, 1, [2], start_value=200)
        self.assertEqual(transitions(r), [(0.0, 2.0, 2.0, 1.0), (1.0, 3.0, 2.0, 0.0), (2.0, 3.0, 1.0, 0.0),
                                          (200.0, 201.0, 2.0, 0.0)])

    def test_frame_stacks_repeat_first_frame(self):
        r = make_replay(stack=4)
        feed(r, 0, [0, 0, 0, 0, 0])          # frames 0..5
        s = r.sample(64, beta=0.4)
        for img, nxt, st in zip(s["obs"]["image"], s["next_obs"]["image"], s["obs"]["state"]):
            cur = int(st[0])
            expect = [max(0, cur - 3 + k) for k in range(4)]
            self.assertEqual(img[:, 0, 0, 0].tolist(), expect)
            self.assertEqual(int(nxt[-1, 0, 0, 0]), min(5, cur + 3))
        self.assertEqual(s["obs"]["image"].shape, (64, 4, 2, 2, 1))

    def test_ring_overwrite_never_returns_stale_frames(self):
        r = make_replay(capacity=50, n_step=3, gamma=0.9)
        v = 0
        for ep in range(60):
            v = feed(r, ep % 2, [0.1] * 7, start_value=v + 1)
        s = r.sample(256, beta=1.0)
        self.assertEqual(len(r), 50)
        for st, nst in zip(s["obs"]["state"][:, 0], s["next_obs"]["state"][:, 0]):
            self.assertTrue(0 < nst - st <= 3, (st, nst))   # next frame is 1..n steps later, same episode
        for img, st in zip(s["obs"]["image"], s["obs"]["state"][:, 0]):
            self.assertEqual(int(img[-1, 0, 0, 0]), int(st) % 256)

    def test_priorities(self):
        r = make_replay()
        feed(r, 0, [0] * 10)
        r.update_priorities(np.arange(len(r)), np.r_[np.zeros(len(r) - 1), 100.0])
        s = r.sample(32, beta=0.4)
        self.assertGreater((s["idx"] == len(r) - 1).mean(), 0.8)
        self.assertAlmostEqual(float(s["weight"].max()), 1.0, places=5)


class NetworkTest(unittest.TestCase):
    def make(self, **kw):
        kw.setdefault("image_shape", (84, 84, 1))
        return BranchingRainbow(nvec=NVEC, state_dim=16, entity_shape=(16, 10), stack=4, **kw)

    def obs(self, b, image=True):
        o = {"state": torch.randn(b, 16), "entities": torch.randn(b, 16, 10)}
        if image:
            o["image"] = torch.randint(0, 255, (b, 4, 84, 84, 1), dtype=torch.uint8)
        return o

    def test_shapes_and_masking(self):
        net = self.make()
        logits = net(self.obs(5))
        self.assertEqual(tuple(logits.shape), (5, 6, 3, 51))
        q = net.q_values(logits)
        self.assertTrue(torch.isinf(q[:, 2:, 2]).all())           # binary branches have no 3rd action
        self.assertTrue(torch.isfinite(q[:, :2]).all())
        a = net.act(self.obs(5))
        self.assertTrue((a[:, 2:] < 2).all() and (a < 3).all())
        no_img = self.make(image_shape=None, noisy=False)
        self.assertEqual(tuple(no_img(self.obs(3, image=False)).shape), (3, 6, 3, 51))

    def test_noise_resampling(self):
        net = self.make(image_shape=None)
        o = self.obs(4, image=False)
        net.reset_noise()
        a = net(o)
        self.assertTrue(torch.equal(a, net(o)))                    # same noise -> same output
        net.reset_noise()
        self.assertFalse(torch.allclose(a, net(o)))                # new noise -> different output
        copy = self.make(image_shape=None)
        copy.load_state_dict(net.state_dict())                     # weights + current noise
        self.assertTrue(torch.allclose(copy(o), net(o)))
        copy.reset_noise()                                          # still resamples after a load
        self.assertFalse(torch.allclose(copy(o), net(o)))
        plain = self.make(image_shape=None, noisy=False)
        plain.reset_noise()
        self.assertTrue(torch.equal(plain(o), plain(o)))

    def test_projection(self):
        support = torch.linspace(-10, 10, 51)
        p = torch.softmax(torch.randn(4, 51), -1)
        p[1] = 0.0
        p[1, 20:30] = 0.1  # away from the edges, so the shifted mass isn't clipped
        m = project_distribution(p, torch.tensor([0.0, 0.3, 50.0, -1.0]), torch.tensor([1.0, 1.0, 0.9, 0.0]), support)
        np.testing.assert_allclose(m.sum(-1).numpy(), 1.0, atol=1e-5)
        np.testing.assert_allclose(m[0].numpy(), p[0].numpy(), atol=1e-6)      # identity shift
        mean = (m * support).sum(-1)
        self.assertAlmostEqual(mean[1].item(), (p[1] * support).sum().item() + 0.3, places=4)
        self.assertAlmostEqual(m[2, -1].item(), 1.0, places=5)                  # clipped to v_max
        self.assertAlmostEqual(mean[3].item(), -1.0, places=4)                  # terminal: delta at r

    def test_random_shift(self):
        x = torch.arange(16.0).view(1, 1, 4, 4).repeat(64, 1, 1, 1)
        y = RandomShift(1)(x)
        self.assertEqual(y.shape, x.shape)
        # every output is the input shifted by an integer offset in [-1, 1] with edge replication
        padded = torch.nn.functional.pad(x[:1], (1, 1, 1, 1), mode="replicate")[0, 0]
        crops = {tuple(padded[i:i + 4, j:j + 4].flatten().tolist()) for i in range(3) for j in range(3)}
        outs = {tuple(o.flatten().round().tolist()) for o in y[:, 0]}
        self.assertTrue(outs <= crops)
        self.assertGreater(len(outs), 4)

    def test_learns_branch_values(self):
        """Contextual bandit: reward 1 iff branch 0 picks the action given by sign(state[0]) and branch 2 jumps."""
        torch.manual_seed(0)
        net = self.make(image_shape=None, noisy=False, v_min=-2, v_max=2, atoms=21)
        target = self.make(image_shape=None, noisy=False, v_min=-2, v_max=2, atoms=21)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        rng = np.random.default_rng(0)
        for _ in range(1500):
            obs = self.obs(64, image=False)
            a = torch.as_tensor(rng.integers(0, NVEC, (64, 6)))
            good = torch.where(obs["state"][:, 0] > 0, 2, 0)
            r = ((a[:, 0] == good) & (a[:, 2] == 1)).float()
            batch = {"obs": obs, "next_obs": obs, "action": a, "return": r, "discount": torch.zeros(64),
                     "weight": torch.ones(64)}
            target.load_state_dict(net.state_dict())
            loss, _ = rainbow_loss(net, target, batch)
            opt.zero_grad(); loss.backward(); opt.step()
        test = self.obs(1024, image=False)
        clear = test["state"][:, 0].abs() > 0.6           # away from the decision boundary
        greedy = net.act(test)
        good = torch.where(test["state"][:, 0] > 0, 2, 0)
        self.assertGreater((greedy[clear, 0] == good[clear]).float().mean().item(), 0.98)
        self.assertGreater((greedy[:, 2] == 1).float().mean().item(), 0.95)
        with torch.no_grad():
            q = net.q_values(net(test))
        # P(r=1 | right a0) = P(jump) = 0.5 and P(r=1 | jump) = P(right a0) = 1/3; otherwise 0
        q_right = q[clear, 0].gather(1, good[clear, None]).mean().item()
        self.assertAlmostEqual(q_right, 0.5, delta=0.1)
        self.assertAlmostEqual(q[:, 2, 1].mean().item(), 1 / 3, delta=0.1)
        self.assertLess(q[:, 2, 0].mean().item(), 0.1)


class ApexEndToEndTest(unittest.TestCase):
    """Real actor process + learner against fake games (CPU, small)."""

    def run_train(self, **overrides):
        import tempfile
        from src.env.fake_server import FakeGame, FakeServer
        from src.rl.apex import Config, train
        servers = [FakeServer(game=FakeGame(width=84, height=84, channels=1)).start() for _ in range(3)]
        try:
            with tempfile.TemporaryDirectory() as tmp:
                values = dict(ports=[s.port for s in servers], total_steps=1500, learning_starts=300, capacity=2000,
                              batch_size=16, device="cpu", actor_device="cpu", log_every=1e9,
                              save=f"{tmp}/model.pt")
                cfg = Config(**{**values, **overrides})
                logs = []
                learner = train(cfg, log=logs.append)
                saved = torch.load(cfg.save, weights_only=False)
            return cfg, learner, logs, saved
        finally:
            for s in servers:
                s.close()

    def test_classic_image(self):
        cfg, learner, logs, saved = self.run_train(replay_ratio=0.5, target_update=50, weight_sync=20)
        self.assertGreaterEqual(learner.env_steps, 1500)
        expected = cfg.replay_ratio * (learner.env_steps - cfg.learning_starts)
        self.assertLessEqual(abs(learner.updates - expected), 30, (learner.updates, expected))
        self.assertGreater(learner.replay.t_count, 1000)
        self.assertEqual(saved["updates"], learner.updates)
        self.assertIn("done:", logs[-1])

    def test_efficient_state_only(self):
        from src.rl.apex import Config
        preset = dict(Config.PRESETS["efficient"], learning_starts=300)
        cfg, learner, _, _ = self.run_train(use_image=False, **preset)
        expected = cfg.replay_ratio * (learner.env_steps - cfg.learning_starts)
        # high replay ratio: the actor is throttled so the ratio holds within the actor's slack
        self.assertLessEqual(abs(learner.updates - expected), cfg.replay_ratio * 40, (learner.updates, expected))
        self.assertIsNone(learner.replay.images)


if __name__ == "__main__":
    unittest.main()
