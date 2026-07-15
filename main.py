from __future__ import annotations

import argparse
import logging
from pathlib import Path

from config import Settings, load_environment_file
from core.pipeline import Pipeline


PROJECT_ROOT = Path(__file__).resolve().parent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Galaxy heterogeneous GAT next-tool prediction")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "config.yaml"))
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="Override a YAML setting; may be supplied more than once")
    parser.add_argument("--device", help="Override device, for example cpu, cuda, or cuda:0")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("inspect", help="Inspect the configured Neo4j graph")
    prepare = subparsers.add_parser("prepare", help="Build and persist graph artifacts")
    _add_force_arguments(prepare)
    subparsers.add_parser("train", help="Train from prepared graph artifacts")
    evaluate = subparsers.add_parser("evaluate", help="Evaluate a saved checkpoint")
    evaluate.add_argument("--split", choices=["validation", "test"], default="test")
    evaluate.add_argument("--checkpoint")
    run = subparsers.add_parser("run", help="Prepare, train, and evaluate")
    _add_force_arguments(run)
    return parser


def _add_force_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--force-embeddings", action="store_true")
    parser.add_argument("--force-similarity", action="store_true")


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    load_environment_file(PROJECT_ROOT / ".env")
    args = build_parser().parse_args(argv)
    overrides = list(args.set)
    if args.device:
        overrides.append(f"device={args.device}")
    settings = Settings.from_yaml(args.config, overrides)
    pipeline = Pipeline(settings)
    if args.command == "inspect":
        pipeline.inspect()
    elif args.command == "prepare":
        pipeline.prepare(args.force_embeddings, args.force_similarity)
    elif args.command == "train":
        pipeline.train()
    elif args.command == "evaluate":
        pipeline.evaluate(args.split, args.checkpoint)
    elif args.command == "run":
        pipeline.run(args.force_embeddings, args.force_similarity)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
