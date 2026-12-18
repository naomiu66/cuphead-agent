# Cuphead RL environment

The BepInEx plugin (`unity-plugin/CupheadRLPlugin`) turns Cuphead into a lockstep environment server
on `127.0.0.1:5000`. This package is the Python side.

## Running the game

1. Build and deploy the plugin: `unity-plugin/CupheadRLPlugin/build.ps1`.
2. Start `Cuphead.exe` **directly** (not from Steam). Steam must be running.
   The game folder needs a `steam_appid.txt` file containing `268910`. Without it, Steam replaces the
   process with its own copy, and that copy doesn't load BepInEx.
3. The plugin loads the configured level once the game finishes starting up. Connect any time after that.

While no client is connected, the game runs normally with your keyboard or gamepad. While a client is
connected, the game is frozen between commands and only the agent's inputs count.

## Interface

```python
from src.env.cuphead_env import CupheadEnv, RewardConfig

env = CupheadEnv(frame_skip=4, max_episode_steps=10_000, reward=RewardConfig())
obs, info = env.reset()                 # reloads the level, returns after "Ready? Wallop!"
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

| | |
|---|---|
| action | `MultiDiscrete([3, 3, 2, 2, 2, 2])`: horizontal (0 left / 1 none / 2 right), vertical (0 down / 1 none / 2 up), jump, dash, lock, ex. SHOOT is held on every step (`always_shoot=True`): with the default Peashooter, not shooting is never better (a random agent deals ~1.6× more damage this way). Pass `always_shoot=False` for `[3, 3, 2, 2, 2, 2, 2]` with shoot as the 4th component, e.g. for the Charge weapon, which fires on release |
| `obs["image"]` | `(H, W, C)` uint8, the full 16:9 view scaled to a square, row 0 = top. Default `(128, 128, 3)` RGB; `launch_games --image 84x84 --gray` gives `(84, 84, 1)` luminance |
| `obs["state"]` | float32 vector, see `STATE_FEATURES`: hp, position, motor flags, look/move direction, super meter, boss hp |
| `obs["entities"]` | `(16, 10)` float32, everything that can hurt you (boss bodies + projectiles), nearest first: present, is_projectile, parryable, harmful, position relative to the player, half-size, velocity (`ENTITY_FEATURES`); unused rows are zero |
| reward | `10 * boss damage / boss max hp` − `1` per HP lost + `10` on win − `2` on death (`RewardConfig`) |
| terminated | player dead or level ending (win/lose) |
| truncated | `max_episode_steps` reached |
| info | every raw field of `Observation` (`hp`, `boss_hp`, `won`, `frame`, ...) + `damage_dealt` |

One step simulates exactly `frame_skip` game frames of 1/60 s each. A step ends early if the player
dies or the level ends. Game time advances by a fixed timestep regardless of real FPS, so the game
runs faster than real time (≈ 220 frames/s ≈ 55 steps/s at `frame_skip=4` on an RTX 4060 laptop).
The same inputs reproduce the same trajectory. Buttons held in consecutive steps stay held, so jump,
dash and EX only fire again after a step in which they were released.

Without Gymnasium, `CupheadClient` gives you the raw protocol:

```python
from src.env.cuphead_client import CupheadClient, Button
with CupheadClient() as game:
    o = game.reset()
    o = game.step(h=1, v=0, buttons=Button.SHOOT | Button.JUMP, frames=4)
    print(o.hp, o.boss_hp, o.image.shape)
```

## Speed and parallel instances

```
python -m scripts.launch_games --n 5 --render observation [--reset-fps 15]
```

```python
from stable_baselines3.common.vec_env import SubprocVecEnv
from src.env.cuphead_env import make_env_fns
venv = SubprocVecEnv(make_env_fns(range(5000, 5005), frame_skip=4))
```

Each instance gets its own port (`--cupheadrl-port`) and runs in a small window. With
`--render observation`, all game cameras are turned off while an agent is connected, and only the
128×128 observation is rendered. I checked that this gives bit-identical trajectories to full
rendering; the game window just stops updating. Measured on an i5-12500H + RTX 4060 laptop,
`frame_skip=4`, random agent:

| setup | steps/s (resets included) | steps/s without resets |
|---|---|---|
| 1 instance, full rendering | 54–60 | 76 |
| 1 instance, observation-only | 85–92 | 123 |
| 5 instances, raw clients (`scripts/benchmark.py`) | 233–243 | 348–378 |
| 5 instances, `SubprocVecEnv` (`scripts/benchmark_vec.py`) | 90 (118 with `--reset-fps 15`) | |

- Scaling across instances is close to linear. A 6th instance never started on this machine, so 5
  is the current limit; I haven't found the cause yet.
- `SubprocVecEnv` steps all envs in lockstep, so every reset (about 0.5 s: 0.13 s level load +
  0.36 s intro) stalls all of them. A random agent dies every ~100 steps, so resets dominate.
  A better agent survives longer, and the vectorized rate moves toward the raw rate.
- `--reset-fps 15` plays the reset intro with bigger time steps: about 0.3 s per reset instead of
  0.5 s. The start state is slightly different (boss timers drift), still deterministic and valid
  gameplay, but not identical to a normal start.
- While an agent is connected, the plugin does not write your save file. Level win/lose normally
  saves to the current slot and Steam Cloud.

## Async collection (recommended for training)

`SubprocVecEnv` waits for every env on every step, so each level reload stalls all of them.
`AsyncCollector` (`src/env/async_collector.py`) drives all instances from one process and returns
whichever envs are ready. A reloading env just doesn't appear in the batch until it's back:

```python
collector = AsyncCollector(range(5000, 5005), frame_skip=4)
collector.reset_all()
while True:
    b = collector.recv()                       # b.env_ids, b.obs, b.rewards, b.terminated, b.truncated, b.first
    actions = policy(b.obs)
    collector.send(b.env_ids[b.needs_action], actions[b.needs_action])
```

- Finished episodes are reset automatically. The terminal row carries the final observation (for
  bootstrapping on truncation), and that env's next row has `first=True`.
- `AsyncRolloutStore` rebuilds per-env trajectories from this stream and computes GAE.
- `scripts/train_async_ppo.py` is a complete single-file PPO on top of both (CNN + MLP, or
  `--no-image` for state + entities only). Use it as a baseline or as a template.

5 instances, same machine state, random actions:

| collection | steps/s |
|---|---|
| `SubprocVecEnv` | 77–91 |
| `AsyncCollector` | 173–225 (≈ 87–94% of independent raw clients) |
| `train_async_ppo.py`, image policy, including PPO updates | 123 (152 while collecting) |
| `train_async_ppo.py --no-image` | 136 (162 while collecting) |

## Ape-X branching Rainbow (off-policy, recommended next to PPO)

```
python -m scripts.launch_games --n 5 --image 84x84 --gray
python -m scripts.train_apex_rainbow --ports 5000 5001 5002 5003 5004                       # classic
python -m scripts.train_apex_rainbow --ports ... --batch-size 128 --replay-ratio 0.0625 --target-update 500
python -m scripts.train_apex_rainbow --ports ... --preset efficient                          # DrQ-like
python -m scripts.train_apex_rainbow --ports ... --no-image --time-limit 21600               # state + hazards, 6 h
```

* **Ape-X layout** (`src/rl/apex.py`): an actor process drives all games through `AsyncCollector`
  and acts with a copy of the network. The learner process (main) trains nonstop and pushes weights to
  the actor every `--weight-sync` updates. A shared update counter throttles the actor so that
  updates per env step stay at `--replay-ratio`. The log shows how long the actor was throttled and how
  the learner spends its time, so you can see which side is the bottleneck.
* **Network** (`src/rl/networks.py`): action branching (one Q-head per action component, the
  `[3, 3, 2, 2, 2, 2]` space has no 144-way output), dueling, C51 distributional, noisy layers,
  double-DQN targets with BDQ's mean-over-branches target, and optional DrQ random shifts. Image:
  Nature-DQN CNN over a 4-frame stack; state and hazards: MLP.
* **Replay** (`src/rl/replay.py`): preallocated numpy arrays, prioritized (sum tree), n-step returns
  assembled per env. Each frame is stored once and stacks are rebuilt by index, about 8.9 KB per
  transition at 84×84 gray (0.85 GiB per 100k). 128×128 RGB would need 5.4 GiB per 100k.
* **Presets**:
  * `classic`: Rainbow defaults, replay ratio 0.25, batch 32, n=3, noisy nets.
  * `efficient`: replay ratio 2, n=10, target copy every update, DrQ shifts, Ape-X epsilon ladder.
  * Every `Config` field is also a flag (`--n-step 5`, `--v-min -20`, ...).
  * Before `--learning-starts`, all envs act uniformly at random.

Measured with 5 games on this laptop (CPU throttled to ~2 GHz during the runs, so treat these as
lower bounds):

| setting | env steps/s | learner |
|---|---|---|
| classic (batch 32, ratio 0.25) | 85–90 | ~42 ms/update, the bottleneck |
| batch 128, ratio 1/16 (same 8 samples per env step) | 128–145 | ~65–80 ms/update, 50–65% busy |
| efficient (ratio 2) | 12–14 | ~35 ms/update, the bottleneck |

The learner's cost is mostly per-operation overhead of a small network at batch 32. That's why a
4× bigger batch costs only ~1.6× more per update.

## Plugin settings

`BepInEx/config/com.naomiu66.cupheadrl.cfg` (created on first launch): port, `Level` (any name from the
game's `Levels` enum: `Veggies`, `Slime`, `Frogs`, `Flower`, ...), image size, `CaptureFramerate`,
`MaxFps`, `RenderObservationOnly`, `ResetCaptureFramerate`, `CommandWaitMs`, `MaxEntities` (hazards sent
per observation, default 32), and `DebugFramePath`.
Command-line overrides per instance: `--cupheadrl-port N`, `--cupheadrl-render observation|full`,
`--cupheadrl-reset-fps N`, `--cupheadrl-image WxH`, `--cupheadrl-gray` (`Observation.Grayscale` in the cfg).
Protocol version 3: HELLO carries the channel count. Update plugin and Python together.

While it waits for a command, the game blocks on its socket for up to `CommandWaitMs` per frame
instead of spinning empty frames. Before this fix, 5 idle connected games used about 10.7 CPU cores;
now they use about 0.5.

## Tests

```
python -m unittest discover -s tests -v     # offline, uses src/env/fake_server.py
python -m scripts.smoke_test                 # live, with the game running
python -m scripts.benchmark --ports 5000 5001   # raw throughput per instance
python -m scripts.benchmark_async --ports 5000 5001   # AsyncCollector throughput
python -m scripts.record_trajectory --port 5000 --out a.json   # determinism checks (--compare a.json b.json)
```

`python -m src.env.fake_server` starts a toy server on port 5000 that speaks the same protocol, so you
can develop training code without the game.
