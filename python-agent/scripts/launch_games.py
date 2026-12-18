"""Start N Cuphead instances for parallel environments, on ports base_port .. base_port+N-1.

    python -m scripts.launch_games --n 4 [--render observation|full] [--game-dir E:/SteamLibrary/steamapps/common/Cuphead]

Steam must be running and the game folder must contain steam_appid.txt (268910); otherwise Steam
replaces each instance with one that does not load BepInEx. Each instance is verified with a real
reset; an instance that fails (rare startup hang) is killed and started again.
"""
import argparse
import socket
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.env.cuphead_client import CupheadClient  # noqa: E402


def listening(port):
    with socket.socket() as s:
        s.settimeout(0.2)
        return s.connect_ex(("127.0.0.1", port)) == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--base-port", type=int, default=5000)
    ap.add_argument("--render", choices=["observation", "full"], default="observation")
    ap.add_argument("--game-dir", default="E:/SteamLibrary/steamapps/common/Cuphead")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--timeout", type=float, default=120)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--image", default=None, help="observation size WxH, e.g. 84x84 (plugin default 128x128)")
    ap.add_argument("--gray", action="store_true", help="grayscale observations (1 channel)")
    ap.add_argument("--reset-fps", type=int, default=None,
                    help="game-time resolution while resetting (plugin default 60); lower = faster resets")
    args = ap.parse_args()

    game_dir = Path(args.game_dir)
    if not (game_dir / "steam_appid.txt").exists():
        sys.exit(f"{game_dir / 'steam_appid.txt'} is missing (needed so Steam does not relaunch without BepInEx)")

    ports = [args.base_port + i for i in range(args.n)]
    busy = [p for p in ports if listening(p)]
    if busy:
        sys.exit(f"ports already in use: {busy}")

    def start(port):
        return subprocess.Popen([str(game_dir / "Cuphead.exe"), "--cupheadrl-port", str(port),
                                 "--cupheadrl-render", args.render, "-screen-fullscreen", "0",
                                 "-screen-width", str(args.width), "-screen-height", str(args.height)]
                                + (["--cupheadrl-reset-fps", str(args.reset_fps)] if args.reset_fps else [])
                                + (["--cupheadrl-image", args.image] if args.image else [])
                                + (["--cupheadrl-gray"] if args.gray else []),
                                cwd=game_dir)

    procs = {}
    for port in ports:
        procs[port] = start(port)
        time.sleep(3)  # staggered start: all instances share one config/log folder

    for port in ports:
        for attempt in range(args.retries + 1):
            if verify(port, args.timeout):
                print(f"port {port}: ready (pid {procs[port].pid})")
                break
            print(f"port {port}: no successful reset, restarting the instance")
            procs[port].kill()
            procs[port].wait()
            time.sleep(2)
            procs[port] = start(port)
        else:
            sys.exit(f"port {port}: failed after {args.retries} restarts")
    print(f"{args.n} instance(s) ready on ports {ports}")


def verify(port, timeout):
    """Wait for the port, then do one reset: proves the plugin is alive and the level loads."""
    deadline = time.monotonic() + timeout
    while not listening(port):
        if time.monotonic() > deadline:
            return False
        time.sleep(1)
    try:
        with CupheadClient(port=port, timeout=max(5.0, deadline - time.monotonic())) as game:
            obs = game.reset()
            return obs.level_started and obs.hp > 0
    except (OSError, ConnectionError, TimeoutError):
        return False


if __name__ == "__main__":
    main()
