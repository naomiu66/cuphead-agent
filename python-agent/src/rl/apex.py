"""Ape-X style Rainbow on one machine: an actor process plays, the learner process trains.

    actor process                                   learner process (main)
    -------------                                   ----------------------
    AsyncCollector over N games                     PrioritizedReplay (preallocated numpy)
    copy of the network (noisy / eps-greedy)  --->  rows: frame, reward, done flags, action
    frame stacks per env                      <---  weights every `weight_sync` updates
    throttled so that updates/steps ~= replay_ratio  BranchingRainbow + target net, C51 double-DQN loss

Collection and learning run at the same time; the actor never waits for gradient steps unless it gets
ahead of the replay ratio (high replay ratios are learner-bound, then the games idle while frozen).

Replay ratio = gradient updates per environment step (each with `batch_size` samples):
    0.25  classic Rainbow / Ape-X-like (1 update every 4 steps)
    1-2   data-efficient (DER / DrQ territory); use with --augment
Differences from the Ape-X paper: actors don't compute initial priorities (new transitions get the
current max priority, as in Rainbow), and there is one actor process driving all games.
"""
from __future__ import annotations

import multiprocessing as mp
import queue
import time
import traceback
from dataclasses import dataclass, field

import numpy as np
import torch

from ..env.async_collector import AsyncCollector
from ..env.cuphead_env import RewardConfig
from .networks import BranchingRainbow, RandomShift, rainbow_loss
from .replay import PrioritizedReplay


@dataclass
class Config:
    ports: list = field(default_factory=lambda: [5000])
    total_steps: int = 2_000_000
    time_limit: float = 0.0            # seconds of wall-clock training (0 = no limit); stops cleanly and saves
    frame_skip: int = 4
    max_entities: int = 16
    always_shoot: bool = True
    use_image: bool = True
    stack: int = 4
    # learning
    replay_ratio: float = 0.25
    batch_size: int = 32
    lr: float = 6.25e-5
    adam_eps: float = 1.5e-4
    gamma: float = 0.99
    n_step: int = 3
    target_update: int = 2000          # updates between target-net copies (1 = no target net, DER/DrQ)
    learning_starts: int = 20_000      # env steps before the first update
    capacity: int = 100_000            # transitions
    alpha: float = 0.5
    beta0: float = 0.4
    atoms: int = 51
    v_min: float = -10.0
    v_max: float = 10.0
    noisy: bool = True
    augment: bool = False              # DrQ random shifts on images
    grad_clip: float = 10.0
    # actor
    eps_base: float = 0.0              # Ape-X per-env epsilon ladder: eps_i = eps_base ** (1 + 7 i / (N - 1))
                                       # (0.4 in the paper); before learning_starts every env acts randomly
    weight_sync: int = 200             # updates between weight pushes to the actor
    actor_device: str = "cuda" if torch.cuda.is_available() else "cpu"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    # bookkeeping
    log_every: float = 10.0
    save: str = "checkpoints/apex_rainbow.pt"
    save_every: int = 50_000           # updates
    seed: int = 0

    PRESETS = {
        "classic": {},
        "efficient": dict(replay_ratio=2.0, n_step=10, target_update=1, augment=True, lr=1e-4,
                          learning_starts=5_000, noisy=False, eps_base=0.4),
    }


def build_net(cfg: Config, spec: dict) -> BranchingRainbow:
    net = BranchingRainbow(nvec=spec["nvec"], state_dim=spec["state_dim"], entity_shape=spec["entity_shape"],
                           image_shape=spec["image_shape"] if cfg.use_image else None, stack=cfg.stack,
                           atoms=cfg.atoms, v_min=cfg.v_min, v_max=cfg.v_max, noisy=cfg.noisy)
    if cfg.augment:
        net.augment = RandomShift(4)
    return net


def epsilons(cfg: Config, n: int) -> np.ndarray:
    if cfg.eps_base <= 0:
        return np.zeros(n)
    if n == 1:
        return np.array([cfg.eps_base])
    return np.array([cfg.eps_base ** (1 + 7 * i / (n - 1)) for i in range(n)])


def _to_torch(obs: dict, device) -> dict:
    return {k: torch.as_tensor(v, device=device) for k, v in obs.items()}


# ---- actor ------------------------------------------------------------------------------------------

def actor_main(cfg: Config, data_q: mp.Queue, weight_q: mp.Queue, updates: mp.Value, stop: mp.Event):
    try:
        _actor(cfg, data_q, weight_q, updates, stop)
    except Exception:
        data_q.put(("error", traceback.format_exc()))


def _actor(cfg, data_q, weight_q, updates, stop):
    torch.set_num_threads(2)
    rng = np.random.default_rng(cfg.seed + 1)
    collector = AsyncCollector(cfg.ports, frame_skip=cfg.frame_skip, max_entities=cfg.max_entities,
                               always_shoot=cfg.always_shoot, reward=RewardConfig())
    sp = collector.single_observation_space
    spec = {"nvec": collector.action_spec.nvec, "state_dim": sp["state"].shape[0],
            "entity_shape": sp["entities"].shape, "image_shape": sp["image"].shape}
    data_q.put(("spec", spec))

    device = torch.device(cfg.actor_device)
    net = build_net(cfg, spec).to(device).eval()
    net.load_state_dict(weight_q.get())  # initial weights from the learner
    n_envs, nvec = collector.num_envs, np.array(collector.action_spec.nvec)
    eps = epsilons(cfg, n_envs)
    stacks = np.zeros((n_envs, cfg.stack, *spec["image_shape"]), np.uint8) if cfg.use_image else None
    throttled = 0.0

    parent = mp.parent_process()
    collector.reset_all()
    while not stop.is_set():
        if parent is not None and not parent.is_alive():
            break  # learner was killed without cleanup: don't keep the games (and its pipes) busy
        # replay-ratio throttle: don't run more than `slack` steps ahead of what the learner has consumed
        if cfg.replay_ratio > 0:
            t0 = time.perf_counter()
            while (collector.total_steps > cfg.learning_starts + updates.value / cfg.replay_ratio + 4 * n_envs
                   and not stop.is_set() and (parent is None or parent.is_alive())):
                time.sleep(0.0005)
            throttled += time.perf_counter() - t0

        b = collector.recv()
        ids = b.env_ids
        if cfg.use_image:
            img = b.obs["image"]
            for row, i in enumerate(ids):
                if b.first[row]:
                    stacks[i] = img[row]                    # repeat the first frame, like the replay
                else:
                    stacks[i, :-1] = stacks[i, 1:]
                    stacks[i, -1] = img[row]

        m = b.needs_action
        actions = np.zeros((len(ids), len(nvec)), np.int64)
        if m.any():
            obs = {"state": b.obs["state"][m], "entities": b.obs["entities"][m]}
            if cfg.use_image:
                obs["image"] = stacks[ids[m]]
            net.reset_noise()
            greedy = net.act(_to_torch(obs, device)).cpu().numpy()
            warmup = collector.total_steps < cfg.learning_starts   # uniform random until learning starts
            explore = np.ones(len(greedy), bool) if warmup else rng.random(len(greedy)) < eps[ids[m]]
            if explore.any():
                greedy[explore] = rng.integers(0, nvec, (int(explore.sum()), len(nvec)))
            actions[m] = greedy
            collector.send(ids[m], greedy)

        episodes = [(i["episode"]["r"], i["episode"]["l"], i["boss_hp_max"] - i["boss_hp"], bool(i["won"]))
                    for i in b.infos if "episode" in i]
        msg = {"env_ids": ids.copy(), "state": b.obs["state"].copy(), "entities": b.obs["entities"].copy(),
               "reward": b.rewards, "terminated": b.terminated, "truncated": b.truncated, "first": b.first,
               "action": actions, "has_action": m, "episodes": episodes, "throttled": throttled,
               "total_steps": collector.total_steps}
        if cfg.use_image:
            msg["image"] = b.obs["image"].copy()
        data_q.put(("data", msg))

        latest = None
        while True:
            try:
                latest = weight_q.get_nowait()
            except queue.Empty:
                break
        if latest is not None:
            net.load_state_dict(latest)
    collector.close()


# ---- learner ----------------------------------------------------------------------------------------

class Learner:
    def __init__(self, cfg: Config, spec: dict):
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        torch.manual_seed(cfg.seed)
        self.online = build_net(cfg, spec).to(self.device)
        self.target = build_net(cfg, spec).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.requires_grad_(False)
        self.opt = torch.optim.Adam(self.online.parameters(), lr=cfg.lr, eps=cfg.adam_eps,
                                    fused=self.device.type == "cuda")  # one kernel for all parameters
        self.replay = PrioritizedReplay(
            cfg.capacity, len(cfg.ports), spec["image_shape"] if cfg.use_image else None, spec["state_dim"],
            spec["entity_shape"], len(spec["nvec"]), stack=cfg.stack, n_step=cfg.n_step, gamma=cfg.gamma,
            alpha=cfg.alpha, seed=cfg.seed)
        self.updates = 0
        self.env_steps = 0

    def cpu_weights(self) -> dict:
        return {k: v.detach().cpu() for k, v in self.online.state_dict().items()}

    def add(self, msg: dict) -> None:
        r = self.replay
        img = msg.get("image")
        for row, env in enumerate(msg["env_ids"]):
            r.add(int(env), img[row] if img is not None else None, msg["state"][row], msg["entities"][row],
                  float(msg["reward"][row]), bool(msg["terminated"][row]), bool(msg["truncated"][row]),
                  bool(msg["first"][row]), msg["action"][row] if msg["has_action"][row] else None)
            if not msg["first"][row]:
                self.env_steps += 1

    def wants_update(self) -> bool:
        c = self.cfg
        return (len(self.replay) >= c.batch_size and self.env_steps >= c.learning_starts
                and self.updates < c.replay_ratio * (self.env_steps - c.learning_starts) + 1)

    def update(self) -> float:
        c = self.cfg
        beta = min(1.0, c.beta0 + (1.0 - c.beta0) * self.env_steps / max(1, c.total_steps))
        s = self.replay.sample(c.batch_size, beta)
        dev = self.device
        batch = {"obs": _to_torch(s["obs"], dev), "next_obs": _to_torch(s["next_obs"], dev),
                 "action": torch.as_tensor(s["action"], device=dev),
                 "return": torch.as_tensor(s["return"], device=dev),
                 "discount": torch.as_tensor(s["discount"], device=dev),
                 "weight": torch.as_tensor(s["weight"], device=dev)}
        self.online.reset_noise()
        self.target.reset_noise()
        loss, per_sample = rainbow_loss(self.online, self.target, batch, augment=c.augment)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online.parameters(), c.grad_clip)
        self.opt.step()
        self.replay.update_priorities(s["idx"], per_sample.cpu().numpy())
        self.updates += 1
        if self.updates % c.target_update == 0:
            self.target.load_state_dict(self.online.state_dict())
        return float(loss.item())

    def save(self, path: str, spec: dict) -> None:
        from pathlib import Path
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": self.online.state_dict(), "spec": spec, "config": vars(self.cfg),
                    "updates": self.updates, "env_steps": self.env_steps}, path)


def train(cfg: Config, log=print) -> Learner:
    ctx = mp.get_context("spawn")
    data_q, weight_q = ctx.Queue(maxsize=256), ctx.Queue()
    updates_shared, stop = ctx.Value("q", 0), ctx.Event()
    actor = ctx.Process(target=actor_main, args=(cfg, data_q, weight_q, updates_shared, stop), daemon=True)
    actor.start()
    learner = None
    try:
        kind, spec = data_q.get(timeout=180)
        if kind == "error":
            raise RuntimeError(f"actor failed:\n{spec}")
        learner = Learner(cfg, spec)
        log(f"replay: {cfg.capacity:,} transitions, {learner.replay.memory_bytes / 2**30:.2f} GiB preallocated; "
            f"actions {spec['nvec']}, image {spec['image_shape'] if cfg.use_image else 'off'} x{cfg.stack} stack")
        weight_q.put(learner.cpu_weights())

        t_start = last_log = time.perf_counter()
        steps_at_log, updates_at_log = 0, 0
        episodes, losses, throttled = [], [], 0.0
        t_update = t_ingest = 0.0
        while learner.env_steps < cfg.total_steps:
            if cfg.time_limit and time.perf_counter() - t_start >= cfg.time_limit:
                log(f"time limit of {cfg.time_limit:.0f}s reached")
                break
            if not actor.is_alive():
                raise RuntimeError("actor process died")
            # take everything that has arrived; block briefly only if there's nothing to learn from
            block = not learner.wants_update()
            t0 = time.perf_counter()
            while True:
                try:
                    kind, msg = data_q.get(timeout=0.05) if block else data_q.get_nowait()
                except queue.Empty:
                    break
                if kind == "error":
                    raise RuntimeError(f"actor failed:\n{msg}")
                learner.add(msg)
                episodes.extend(msg["episodes"])
                throttled = msg["throttled"]
                block = False
            t1 = time.perf_counter()
            t_ingest += t1 - t0
            if learner.wants_update():
                losses.append(learner.update())
                t_update += time.perf_counter() - t1
                updates_shared.value = learner.updates
                if learner.updates % cfg.weight_sync == 0:
                    weight_q.put(learner.cpu_weights())
                if learner.updates % cfg.save_every == 0:
                    learner.save(cfg.save, spec)

            now = time.perf_counter()
            if now - last_log >= cfg.log_every:
                dt = now - last_log
                ep = np.array([e[:3] for e in episodes[-50:]]) if episodes else np.full((1, 3), np.nan)
                wins = sum(e[3] for e in episodes)
                log(f"steps {learner.env_steps:9,d} | {(learner.env_steps - steps_at_log) / dt:6.1f} steps/s "
                    f"{(learner.updates - updates_at_log) / dt:6.1f} updates/s | actor throttled "
                    f"{throttled:6.1f}s total | episodes {len(episodes):5d} (wins {wins}) "
                    f"return {np.nanmean(ep[:, 0]):6.2f} len {np.nanmean(ep[:, 1]):5.0f} "
                    f"boss dmg {np.nanmean(ep[:, 2]):5.0f} | loss {np.mean(losses) if losses else float('nan'):.3f} | "
                    f"learner time: updates {100 * t_update / dt:3.0f}% "
                    f"({1000 * t_update / max(1, learner.updates - updates_at_log):5.1f} ms each), "
                    f"waiting/ingesting {100 * t_ingest / dt:3.0f}%")
                last_log, steps_at_log, updates_at_log, losses = now, learner.env_steps, learner.updates, []
                t_update = t_ingest = 0.0
        learner.save(cfg.save, spec)
        log(f"done: {learner.env_steps:,} steps, {learner.updates:,} updates in "
            f"{time.perf_counter() - t_start:.0f}s; saved {cfg.save}")
        return learner
    finally:
        stop.set()
        actor.join(timeout=10)
        if actor.is_alive():
            actor.terminate()
