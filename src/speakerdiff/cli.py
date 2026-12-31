"""Side-effect-free CLI until an explicit synthetic command is requested."""
import argparse
import json
from .data import Normalizer, split_dataset, synthetic


def main(argv=None):
    parser = argparse.ArgumentParser(description="SpeakerDiff synthetic research utilities")
    sub = parser.add_subparsers(dest="command", required=True)
    data = sub.add_parser("fixture", help="Inspect invented fixture/split/scaler counts")
    data.add_argument("--seed", type=int, default=42)
    data.add_argument("--dimension", type=int, default=64, choices=[64, 128, 704])
    smoke = sub.add_parser("smoke", help="Run bounded CPU-only PyTorch synthetic training")
    smoke.add_argument("--seed", type=int, default=42)
    smoke.add_argument("--dimension", type=int, default=64, choices=[64, 128, 704])
    smoke.add_argument("--architecture", choices=["mlp", "unet"], default="mlp")
    args = parser.parse_args(argv)
    if args.command == "fixture":
        dataset = synthetic(seed=args.seed, dimension=args.dimension)
        split = split_dataset(dataset, seed=args.seed)
        scaler = Normalizer.fit_training(dataset, split)
        result = {
            "fixture_only": True, "dimension": dataset.dimension,
            "train_rows": len(split.train), "val_rows": len(split.validation),
            "test_rows": len(split.test), "speaker_disjoint": split.group_disjoint,
            "scale_dimension": len(scaler.scale),
        }
    else:
        try:
            from .smoke import run_smoke
        except ModuleNotFoundError as exc:
            if exc.name == "torch":
                parser.error("PyTorch unavailable; follow the documented CPU install")
            raise
        result = run_smoke(args.seed, args.dimension, args.architecture)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0
