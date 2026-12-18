# cuphead-agent

Reinforcement learning for Cuphead boss fights. A BepInEx plugin turns the game into a deterministic,
lockstep environment server. A Python package connects to it over TCP and trains agents (PPO and an
Ape-X branching Rainbow).

```
┌──────────────── Cuphead.exe (Unity, BepInEx) ───────────────┐        ┌────────────── python-agent ─────────────┐
│ CupheadRLPlugin                                             │  TCP   │ CupheadClient   raw protocol             │
│   Collectors: player, level/boss, hazards, 128×128 image    │◀──────▶│ CupheadEnv      Gymnasium env            │
│   InputBridge: virtual controller (Rewired)                 │ :5000+ │ AsyncCollector  N games, no lockstep     │
│   Frozen between commands, N frames per step at 1/60 s      │        │ train_async_ppo / train_apex_rainbow     │
└─────────────────────────────────────────────────────────────┘        └──────────────────────────────────────────┘
```

## Features

- **Lockstep and deterministic.** The game is frozen between commands. A step simulates exactly
  `frame_skip` frames with a fixed timestep, so the same inputs reproduce the same trajectory, and the
  game runs faster than real time.
- **Rich observations.** A downscaled screen image (RGB or grayscale), a state vector (HP, position,
  motor flags, super meter, boss HP) and a list of nearby hazards (boss parts and projectiles, with
  position, size, velocity and parryability).
- **Parallel instances.** Run several games, each on its own port. An observation-only rendering mode
  turns off the game cameras so only the observation is drawn.
- **Training code.** A single-file async PPO baseline, and Ape-X branching Rainbow (dueling, C51,
  noisy nets, prioritized n-step replay, optional DrQ).
- **Offline development.** A fake server speaks the same protocol, so you can test without the game.

## Repository layout

| path | contents |
|---|---|
| `unity-plugin/CupheadRLPlugin/` | BepInEx plugin (C#, .NET Framework 4.8): TCP server, state collectors, virtual input, Harmony patches |
| `python-agent/src/env/` | protocol, `CupheadClient`, Gymnasium `CupheadEnv`, `AsyncCollector`, fake server |
| `python-agent/src/rl/` | branching Rainbow network, prioritized replay, Ape-X actor/learner |
| `python-agent/scripts/` | launching games, training, benchmarks, smoke test, determinism checks |
| `python-agent/tests/` | offline unit tests |

## Requirements

- Cuphead (Steam) with [BepInEx 5](https://github.com/BepInEx/BepInEx) installed
- .NET SDK, to build the plugin (it targets `net48`)
- Python 3.10+ with `numpy`, `torch`, `gymnasium`, and optionally `stable-baselines3`

## Quick start

1. **Build the plugin.** The `HintPath`s in `CupheadRLPlugin.csproj` point at the game folder
   (`E:\SteamLibrary\steamapps\common\Cuphead`). Change them if your install is elsewhere, then:

   ```
   cd unity-plugin/CupheadRLPlugin
   dotnet build -c Release
   ```

   Copy `bin/Release/net48/CupheadRLPlugin.dll` into `<Cuphead>/BepInEx/plugins/`.

2. **Launch the game.** Put a `steam_appid.txt` containing `268910` in the game folder, keep Steam
   running, and start `Cuphead.exe` directly (not through Steam). Otherwise Steam restarts the game
   without BepInEx. To start several instances on ports 5000, 5001, ...:

   ```
   cd python-agent
   python -m scripts.launch_games --n 5 --render observation
   ```

3. **Connect.**

   ```python
   from src.env.cuphead_env import CupheadEnv

   env = CupheadEnv(frame_skip=4)
   obs, info = env.reset()
   obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
   ```

4. **Train.**

   ```
   python -m scripts.train_async_ppo --ports 5000 5001 5002 5003 5004
   python -m scripts.train_apex_rainbow --ports 5000 5001 5002 5003 5004
   ```

The level, image size, port and rendering mode are set in `BepInEx/config/com.naomiu66.cupheadrl.cfg`
(created on first launch) or with `--cupheadrl-*` command-line flags per instance.

## Tests

```
cd python-agent
python -m unittest discover -s tests -v   # offline, against the fake server
python -m scripts.smoke_test              # live, with the game running
```

## More documentation

[`python-agent/README.md`](python-agent/README.md) covers the full environment interface (action and
observation spaces, reward), the wire protocol, plugin settings, the training algorithms and
throughput measurements.
