"""Side-effect-free CLI until an explicit synthetic command is requested."""
import argparse
import hashlib
import json
from pathlib import Path
from .data import Normalizer, audit_json, split_dataset, synthetic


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
    train = sub.add_parser("train-fixture", help="Train/resume an invented-data CPU checkpoint")
    train.add_argument("--steps", type=int, required=True, help="Total completed optimizer steps, max 50")
    train.add_argument("--checkpoint", type=Path, required=True, help="New local JSON path")
    train.add_argument("--resume", type=Path)
    train.add_argument("--resume-sha256")
    train.add_argument("--seed", type=int)
    train.add_argument("--dimension", type=int, choices=[64, 128, 704])
    train.add_argument("--architecture", choices=["mlp", "unet"])
    generate = sub.add_parser("generate-fixture", help="Generate from approved local synthetic checkpoint")
    generate.add_argument("--checkpoint", type=Path, required=True)
    generate.add_argument("--sha256", required=True, help="Expected checkpoint payload SHA-256")
    generate.add_argument("--seed", type=int, default=42)
    generate.add_argument("--count", type=int, default=4)
    generate.add_argument("--method", choices=["ddpm", "ddim"], default="ddpm")
    generate.add_argument("--sampling-steps", type=int)
    generate.add_argument("--eta", type=float, default=0.0)
    generate.add_argument("--output", type=Path, help="Optional new local JSON vector file")
    benchmark = sub.add_parser("benchmark-fixture", help="Run matched invented-vector benchmark")
    benchmark.add_argument("--output-dir", type=Path, required=True, help="New local bundle directory")
    benchmark.add_argument("--seed", action="append", type=int, help="Repeat three to five times")
    audit = sub.add_parser("audit-json", help="Aggregate counts for explicitly authorized local JSON")
    audit.add_argument("path", type=Path)
    audit.add_argument("--sha256", required=True, help="Preverified file-byte SHA-256")
    audit.add_argument("--authorized", action="store_true", help="Confirm research-data access is approved")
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
    elif args.command == "audit-json":
        try:
            result = audit_json(args.path, expected_sha256=args.sha256, authorized=args.authorized)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
    elif args.command == "smoke":
        try:
            from .smoke import run_smoke
        except ModuleNotFoundError as exc:
            if exc.name == "torch":
                parser.error("PyTorch unavailable; follow the documented CPU install")
            raise
        result = run_smoke(args.seed, args.dimension, args.architecture)
    elif args.command == "benchmark-fixture":
        try:
            from .benchmark import compare_fixture, write_bundle
            receipt = compare_fixture(tuple(args.seed) if args.seed is not None else (42, 43, 44))
            manifest = write_bundle(args.output_dir, receipt)
            result = {"fixture_only": True, "seeds": receipt["seeds"], "runs": len(receipt["records"]),
                      "manifest": manifest}
        except ModuleNotFoundError as exc:
            if exc.name == "torch":
                parser.error("PyTorch unavailable; follow the documented CPU install")
            raise
        except (ValueError, OSError, RuntimeError) as exc:
            parser.error(str(exc))
    else:
        try:
            from .training import FixtureConfig, FixtureTrainer
            if args.command == "train-fixture":
                if bool(args.resume) != bool(args.resume_sha256):
                    raise ValueError("resume requires both checkpoint and payload SHA-256")
                if args.resume:
                    if any(x is not None for x in (args.seed, args.dimension, args.architecture)):
                        raise ValueError("resume uses the frozen checkpoint configuration")
                    trainer = FixtureTrainer.restore(args.resume, expected_sha256=args.resume_sha256)
                else:
                    trainer = FixtureTrainer(FixtureConfig(
                        args.dimension if args.dimension is not None else 64,
                        args.seed if args.seed is not None else 42,
                        args.architecture if args.architecture is not None else "mlp"))
                trainer.train_to(args.steps)
                digest = trainer.save(args.checkpoint)
                result = {"fixture_only": True, "checkpoint_payload_sha256": digest,
                          "completed_steps": len(trainer.losses), "losses": trainer.losses}
            else:
                trainer = FixtureTrainer.restore(args.checkpoint, expected_sha256=args.sha256)
                vectors = trainer.generate(args.count, seed=args.seed, method=args.method,
                                           sampling_steps=args.sampling_steps, eta=args.eta)
                # Synthetic vectors only; no real corpus or other checkpoint can reach here.
                raw = json.dumps({"schema": "speakerdiff.embeddings.v1",
                                  "vectors": vectors.tolist(), "speaker_ids": None},
                                 separators=(",", ":"), allow_nan=False).encode()
                if args.output is not None:
                    if args.output.suffix != ".json":
                        raise ValueError("output must end in .json")
                    with args.output.open("xb") as stream:
                        stream.write(raw)
                result = {"fixture_only": True, "shape": list(vectors.shape), "method": args.method,
                          "vectors_sha256": hashlib.sha256(raw).hexdigest(),
                          "output_written": args.output is not None}
        except ModuleNotFoundError as exc:
            if exc.name == "torch":
                parser.error("PyTorch unavailable; follow the documented CPU install")
            raise
        except (ValueError, OSError, RuntimeError) as exc:
            parser.error(str(exc))
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0
