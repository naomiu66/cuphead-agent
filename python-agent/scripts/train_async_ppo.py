"""Minimal PPO on top of AsyncCollector (example / baseline, CleanRL-style, single file).

    python -m scripts.launch_games --n 5
    python -m scripts.train_async_ppo --ports 5000 5001 5002 5003 5004 --total-steps 2000000
    python -m scripts.train_async_ppo --no-image ...      # state + entities only (fast MLP)

Policy: CNN on the image (optional) + MLP on state and entity features -> MultiDiscrete heads.
Collection never waits for a game that is reloading its level; see src/env/async_collector.py.
"""
import argparse
import collections
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src.env.async_collector import AsyncCollector, AsyncRolloutStore
from src.env.cuphead_env import RewardConfig


class Agent(nn.Module):
    def __init__(self, obs_space, nvec, use_image=True):
        super().__init__()
        self.nvec = list(nvec)
        self.use_image = use_image
        vec_dim = obs_space["state"].shape[0] + int(np.prod(obs_space["entities"].shape))
        self.vec = nn.Sequential(nn.Linear(vec_dim, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU())
        trunk_in = 256
        if use_image:
            h, w, c = obs_space["image"].shape
            self.cnn = nn.Sequential(
                nn.Conv2d(c, 32, 8, 4), nn.ReLU(), nn.Conv2d(32, 64, 4, 2), nn.ReLU(),
                nn.Conv2d(64, 64, 3, 1), nn.ReLU(), nn.Flatten())
            with torch.no_grad():
                n = self.cnn(torch.zeros(1, c, h, w)).shape[1]
            self.cnn_fc = nn.Sequential(nn.Linear(n, 512), nn.ReLU())
            trunk_in += 512
        self.trunk = nn.Sequential(nn.Linear(trunk_in, 512), nn.ReLU())
        self.actor = nn.Linear(512, sum(self.nvec))
        self.critic = nn.Linear(512, 1)
        nn.init.orthogonal_(self.actor.weight, 0.01)
        nn.init.zeros_(self.actor.bias)

    def forward(self, obs):
        vec = torch.cat([obs["state"], obs["entities"].flatten(1)], 1)
        feats = [self.vec(vec)]
        if self.use_image:
            img = obs["image"].permute(0, 3, 1, 2).float() / 255.0
            feats.append(self.cnn_fc(self.cnn(img)))
        z = self.trunk(torch.cat(feats, 1))
        return self.actor(z), self.critic(z).squeeze(-1)

    # MultiDiscrete heads by hand, padded to one (batch, heads, max_n) tensor so sampling is a handful of
    # kernels. torch.distributions.Categorical validates its arguments with GPU syncs and cost ~9 ms per
    # batch for 7 heads (4x the network itself).
    def _head_logp(self, logits):
        b = logits.shape[0]
        k = max(self.nvec)
        padded = logits.new_full((b, len(self.nvec), k), -1e9)
        off = 0
        for i, n in enumerate(self.nvec):
            padded[:, i, :n] = logits[:, off:off + n]
            off += n
        return torch.log_softmax(padded, -1)

    def act(self, obs):
        logits, value = self(obs)
        lp = self._head_logp(logits)
        gumbel = -torch.log(-torch.log(torch.rand_like(lp).clamp_(1e-10, 1.0)))
        actions = (lp + gumbel).argmax(-1)
        logp = lp.gather(2, actions[..., None]).squeeze(-1).sum(1)
        return actions, logp, value

    def evaluate(self, obs, actions):
        logits, value = self(obs)
        lp = self._head_logp(logits)
        logp = lp.gather(2, actions[..., None]).squeeze(-1).sum(1)
        ent = -(lp.exp() * lp).sum((1, 2))
        return logp, ent, value


def to_torch(obs, device, rows=None):
    out = {}
    for k, v in obs.items():
        if rows is not None:
            v = v[rows]
        out[k] = torch.as_tensor(v, device=device)
    return out


def ppo_update(agent, opt, data, args, device):
    n = len(data["advantage"])
    adv = data["advantage"]
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    stats = collections.defaultdict(list)
    for _ in range(args.epochs):
        for idx in np.array_split(np.random.permutation(n), max(1, n // args.minibatch)):
            obs = to_torch(data["obs"], device, idx)
            actions = torch.as_tensor(data["action"][idx], device=device, dtype=torch.int64)
            old_logp = torch.as_tensor(data["logp"][idx], device=device)
            mb_adv = torch.as_tensor(adv[idx], device=device)
            ret = torch.as_tensor(data["return"][idx], device=device)

            logp, ent, value = agent.evaluate(obs, actions)
            ratio = (logp - old_logp).exp()
            pg = -torch.min(ratio * mb_adv, ratio.clamp(1 - args.clip, 1 + args.clip) * mb_adv).mean()
            vf = 0.5 * ((value - ret) ** 2).mean()
            loss = pg + args.vf_coef * vf - args.ent_coef * ent.mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
            opt.step()
            stats["pg"].append(pg.item())
            stats["vf"].append(vf.item())
            stats["ent"].append(ent.mean().item())
            stats["clipfrac"].append(((ratio - 1).abs() > args.clip).float().mean().item())
    return {k: float(np.mean(v)) for k, v in stats.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ports", type=int, nargs="+", default=[5000])
    ap.add_argument("--total-steps", type=int, default=1_000_000)
    ap.add_argument("--n-steps", type=int, default=2048, help="env steps per PPO update (all envs)")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--frame-skip", type=int, default=4)
    ap.add_argument("--max-entities", type=int, default=16)
    ap.add_argument("--no-image", action="store_true")
    ap.add_argument("--no-always-shoot", action="store_true", help="let the agent control SHOOT (Charge weapon)")
    ap.add_argument("--save", default="checkpoints/async_ppo.pt")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    collector = AsyncCollector(args.ports, frame_skip=args.frame_skip, max_entities=args.max_entities,
                               always_shoot=not args.no_always_shoot, reward=RewardConfig())
    agent = Agent(collector.single_observation_space, collector.action_spec.nvec,
                  use_image=not args.no_image).to(device)
    opt = torch.optim.Adam(agent.parameters(), lr=args.lr, eps=1e-5)
    store = AsyncRolloutStore(collector.num_envs)
    episodes = collections.deque(maxlen=20)

    collector.reset_all()
    t_start = time.perf_counter()
    collect_time = 0.0
    updates = 0
    while collector.total_steps < args.total_steps:
        t0 = time.perf_counter()
        while store.num_steps < args.n_steps:
            b = collector.recv()
            if args.no_image:
                b.obs.pop("image")  # don't ship or store 49 KB per step that the policy never reads
            obs_t = to_torch(b.obs, device)
            with torch.no_grad():
                actions, logp, values = agent.act(obs_t)
            values = values.cpu().numpy()
            store.add_results(b, values)
            m = b.needs_action
            if m.any():
                a = actions.cpu().numpy()[m]
                store.add_actions(b.env_ids[m], {k: v[m] for k, v in b.obs.items()}, a,
                                  logp.cpu().numpy()[m], values[m])
                collector.send(b.env_ids[m], a)
            for info in b.infos:
                if "episode" in info:
                    episodes.append((info["episode"]["r"], info["episode"]["l"], info["boss_hp_max"] - info["boss_hp"]))
        collect_time += time.perf_counter() - t0

        data = store.build(args.gamma, args.gae_lambda)
        stats = ppo_update(agent, opt, data, args, device)
        updates += 1
        elapsed = time.perf_counter() - t_start
        ep = np.array(episodes) if episodes else np.zeros((1, 3))
        print(f"update {updates:4d} | steps {collector.total_steps:8d} | "
              f"{collector.total_steps / elapsed:6.1f} steps/s overall, {collector.total_steps / collect_time:6.1f} collecting | "
              f"episodes {collector.episodes:5d} return {ep[:, 0].mean():7.2f} len {ep[:, 1].mean():6.0f} "
              f"boss dmg {ep[:, 2].mean():6.0f} | ent {stats['ent']:.2f} vf {stats['vf']:.3f} clip {stats['clipfrac']:.2f}",
              flush=True)

    Path(args.save).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": agent.state_dict(), "args": vars(args)}, args.save)
    print(f"saved {args.save}")
    collector.close()


if __name__ == "__main__":
    main()
