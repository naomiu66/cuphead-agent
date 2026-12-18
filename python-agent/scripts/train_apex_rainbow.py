"""Ape-X style branching Rainbow (see src/rl/apex.py).

    python -m scripts.launch_games --n 5 --image 84x84 --gray
    python -m scripts.train_apex_rainbow --ports 5000 5001 5002 5003 5004                     # classic
    python -m scripts.train_apex_rainbow --ports 5000 5001 5002 5003 5004 --preset efficient  # DrQ-like
    python -m scripts.train_apex_rainbow --ports ... --no-image          # state + hazards only (MLP)

Any Config field can be overridden after the preset, e.g. --replay-ratio 1 --n-step 5.
"""
import argparse
import dataclasses

from src.rl.apex import Config, train


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=sorted(Config.PRESETS), default="classic")
    ap.add_argument("--no-image", action="store_true", help="state + hazard features only, no CNN")
    ap.add_argument("--no-always-shoot", action="store_true")
    defaults = Config()
    for f in dataclasses.fields(Config):
        if f.name in ("use_image", "always_shoot"):
            continue
        flag = "--" + f.name.replace("_", "-")
        value = getattr(defaults, f.name)
        if f.name == "ports":
            ap.add_argument(flag, type=int, nargs="+", default=None)
        elif isinstance(value, bool):
            ap.add_argument(flag, type=lambda s: s.lower() in ("1", "true", "yes", "on"), default=None,
                            metavar="BOOL")
        else:
            ap.add_argument(flag, type=type(value), default=None)
    args = ap.parse_args()

    values = dict(Config.PRESETS[args.preset])
    for f in dataclasses.fields(Config):
        v = getattr(args, f.name, None)
        if v is not None:
            values[f.name] = v
    values["use_image"] = not args.no_image
    values["always_shoot"] = not args.no_always_shoot
    cfg = Config(**values)
    print("config:", {k: v for k, v in dataclasses.asdict(cfg).items()}, flush=True)
    train(cfg, log=lambda s: print(s, flush=True))


if __name__ == "__main__":
    main()
