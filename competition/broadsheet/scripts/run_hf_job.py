"""Run a Broadsheet training or generation phase from a checkout on Hugging Face Jobs."""

import argparse
import math
import sys
from importlib import import_module
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from competition.broadsheet.scripts.hf_artifacts import safe_name
from competition.broadsheet.scripts.hf_generation import evaluate, rollout
from competition.broadsheet.scripts.hf_training import SFT_ARMS, train


def _range(value):
    try:
        start, stop = map(int, value.split(":"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("range must be START:STOP") from exc
    if not 0 <= start < stop:
        raise argparse.ArgumentTypeError("range must satisfy 0 <= START < STOP")
    return start, stop


def _positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def _mounts(parser, *, defaults):
    for flag, path in (("sealed", "/sealed"), ("store", "/store"), ("work", "/tmp/inkling")):
        parser.add_argument(f"--{flag}-dir", type=Path, default=Path(path) if defaults else argparse.SUPPRESS)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    _mounts(parser, defaults=True)
    common = argparse.ArgumentParser(add_help=False)
    _mounts(common, defaults=False)
    common.add_argument("--run", required=True, type=safe_name)
    commands = parser.add_subparsers(dest="command", required=True)

    sft = commands.add_parser("sft", parents=[common], help="train a fresh adapter")
    sft.add_argument("--arm", required=True, choices=SFT_ARMS)
    sft.add_argument("--epochs", type=_positive, default=3)
    sft.add_argument("--max-steps", type=int, default=-1)
    sft.add_argument("--lr", type=float)
    sft.add_argument("--lr-scheduler")
    sft.add_argument("--warmup-ratio", type=float)
    sft.add_argument("--seed", type=int, default=42)
    sft.add_argument("--dry-run", action="store_true")

    evaluation = commands.add_parser("eval", parents=[common], help="evaluate arms over one resident base")
    evaluation.add_argument("--split", default="dev", help="dev, heldout, a JSONL path, or heldout,fresh")
    evaluation.add_argument("--fresh", type=Path, help="JSONL used for the fresh split")
    evaluation.add_argument("--arms", nargs="+", required=True, help="NAME=CHECKPOINT, base, or a saved arm name")
    evaluation.add_argument("--seeds", nargs="+", default=["17"])
    evaluation.add_argument("--temperature", type=float, default=0.0)
    evaluation.add_argument("--dev-batch-size", type=_positive, default=12)
    evaluation.add_argument("--ret-batch-size", type=_positive, default=25)
    evaluation.add_argument("--max-new-tokens-dev", type=_positive, default=3072)
    evaluation.add_argument("--max-new-tokens-ret", type=_positive, default=256)
    evaluation.add_argument("--with-retention", action=argparse.BooleanOptionalAction, default=True)
    evaluation.add_argument("--limit-dev", type=int)
    evaluation.add_argument("--limit-ret", type=int)

    roll = commands.add_parser("rollout", parents=[common], help="sample a shard from one frozen SFT policy")
    roll.add_argument("--arm", required=True, type=safe_name)
    roll.add_argument("--split", default="grpo")
    roll.add_argument("--range", required=True, type=_range)
    roll.add_argument("--samples", type=_positive, default=6)
    roll.add_argument("--temperature", type=float, default=0.7)
    roll.add_argument("--top-p", type=float, default=0.95)
    roll.add_argument("--seed", type=int, default=42)
    roll.add_argument("--batch-size", type=_positive, default=12)
    roll.add_argument("--max-new-tokens", type=_positive, default=3072)

    offline = commands.add_parser("offline", parents=[common], help="train from scored groups and an SFT parent")
    offline.add_argument("--arm", required=True, help="Saved SFT arm name, adapter directory, or checkpoint archive")
    offline.add_argument("--scored", type=Path, required=True)
    offline.add_argument("--candidate", type=safe_name, required=True)
    offline.add_argument("--config", type=Path)
    offline.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if any(args.work_dir.resolve().is_relative_to(mount.resolve()) for mount in (args.store_dir, args.sealed_dir)):
        parser.error("--work-dir must be on scratch outside --store-dir and --sealed-dir")
    if args.command == "sft":
        if args.max_steps != -1 and args.max_steps < 1:
            parser.error("--max-steps must be -1 or positive")
        if args.lr is not None and not (math.isfinite(args.lr) and args.lr > 0):
            parser.error("--lr must be finite and positive")
        if args.warmup_ratio is not None and not 0 <= args.warmup_ratio <= 1:
            parser.error("--warmup-ratio must be between 0 and 1")
    if args.command in {"eval", "rollout"} and not (math.isfinite(args.temperature) and args.temperature >= 0):
        parser.error("--temperature must be finite and nonnegative")
    if args.command == "rollout" and not 0 < args.top_p <= 1:
        parser.error("--top-p must satisfy 0 < p <= 1")
    if args.command == "eval":
        try:
            args.seeds = [int(seed) for arg in args.seeds for seed in arg.split(",")]
        except ValueError:
            parser.error("--seeds requires a list of integers")
        if len(set(args.seeds)) != len(args.seeds):
            parser.error("--seeds must be unique")
        if any(value is not None and value < 0 for value in (args.limit_dev, args.limit_ret)):
            parser.error("item limits must be nonnegative")
    return args


def main(argv=None):
    args = parse_args(argv)
    if not getattr(args, "dry_run", False):
        origin = Path(import_module("halo").__file__).resolve()
        if not origin.is_relative_to(Path.cwd()):
            raise RuntimeError(f"Halo imported from {origin}; start the worker in the extracted checkout")
    if args.command == "eval":
        evaluate(args)
    elif args.command == "rollout":
        rollout(args)
    else:
        train(args)


if __name__ == "__main__":
    main()
