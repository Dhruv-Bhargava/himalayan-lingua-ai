"""Audit and run existing checkpoints against a sealed evaluation release."""

import argparse
import json
import sqlite3
import sys
from pathlib import Path

from lingua_data.acquisition.transfer import AcquisitionError

from .contracts import DEFAULT_REGISTRY, LANGUAGES, ROOT, TARGETS, Registry
from .dataset import SPLITS, Benchmark, MissingBenchmark, pack_cloud
from .report import event, export, outcome
from .runner import execute, score_tts

DEFAULT_RELEASE = ROOT / "local_data" / "phase09-verified"


def seed_value(value):
    result = int(value)
    if not 0 <= result < 2**32:
        raise argparse.ArgumentTypeError("Use a seed from 0 through 4294967295")
    return result


def data_arguments(parser, cloud=True):
    origins = parser.add_mutually_exclusive_group()
    origins.add_argument("--release", type=Path, default=DEFAULT_RELEASE)
    parser.add_argument(
        "--community",
        type=Path,
        default=ROOT / "local_data" / "community" / "community.sqlite3",
    )
    parser.add_argument(
        "--denylist", type=Path, help="Current withdrawal ledger in JSONL"
    )
    if cloud:
        origins.add_argument(
            "--bundle", type=Path, help="Verified, extracted evaluation-only bundle"
        )
        parser.add_argument("--expected", help="Independent cloud bundle SHA-256")
        parser.add_argument("--provider", choices=("kaggle", "colab"))


def load_benchmark(args):
    if args.bundle:
        if not args.expected or not args.provider or not args.denylist:
            raise ValueError(
                "Cloud evaluation requires the bundle hash, provider and current withdrawal ledger"
            )
        return Benchmark.cloud(args.bundle, args.expected, args.provider, args.denylist)
    if args.expected or args.provider:
        raise ValueError("Cloud options require --bundle")
    if not args.release.exists():
        return MissingBenchmark()
    return Benchmark.local(args.release, args.community, args.denylist)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    audit = commands.add_parser(
        "audit", help="Report compatibility and availability without loading any model"
    )
    run = commands.add_parser("run", help="Run one pinned model, or report its blocker")
    for item in (audit, run):
        data_arguments(item)
        item.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
        item.add_argument("--split", choices=SPLITS, default="test")
        item.add_argument("--noncommercial", action="store_true")
        item.add_argument("--output", type=Path, required=True)
    run.add_argument("--model", required=True)
    run.add_argument("--language", required=True, choices=LANGUAGES)
    run.add_argument("--target", choices=TARGETS)
    run.add_argument("--weights", type=Path)
    run.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    run.add_argument("--seed", type=seed_value, default=0, metavar="UINT32")
    run.add_argument("--warmup", action="store_true")
    run.add_argument(
        "--execute",
        action="store_true",
        help="Explicitly enable inference after all gates pass",
    )
    run.add_argument("--terms", type=Path)
    run.add_argument("--terms-sha256")

    pack = commands.add_parser(
        "pack-cloud", help="Package only verified cloud-eligible evaluation files"
    )
    data_arguments(pack, cloud=False)
    pack.add_argument("--output", type=Path, required=True)
    pack.add_argument("--provider", choices=("colab", "kaggle"), required=True)
    pack.add_argument("--authorization-reference", required=True)
    pack.add_argument(
        "--max-mib", type=int, choices=range(1, 2049), default=256, metavar="1–2048"
    )

    score = commands.add_parser("score-tts", help="Complete a blinded listening study")
    data_arguments(score)
    score.add_argument("--run", type=Path, required=True)
    score.add_argument("--ratings", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main():
    args = arguments()
    try:
        return dispatch(args)
    except (AcquisitionError, ValueError, OSError, KeyError, sqlite3.Error) as error:
        print(f"Benchmark: {error}", file=sys.stderr)
        return 2


def dispatch(args):
    if args.command == "pack-cloud":
        receipt = pack_cloud(
            args.release,
            args.output,
            args.provider,
            args.authorization_reference,
            args.max_mib,
            args.community,
            args.denylist,
        )
        print(json.dumps(receipt, indent=2))
        return 0
    benchmark = load_benchmark(args)
    if args.command == "score-tts":
        result = score_tts(args.run, args.output, benchmark, args.ratings)
        print(result["status"])
        return 0 if result["status"] == "MEASURED" else 2

    registry = Registry.model_validate_json(args.registry.read_bytes())
    if args.command == "audit":
        records = [
            outcome(model, benchmark, language, args.split, target, args.noncommercial)
            for model in registry.models
            for language in LANGUAGES
            for target in (TARGETS if model.task == "mt" else (None,))
        ]
        args.output.mkdir(parents=True, exist_ok=False)
        export(args.output, records)
        event(args.output, "audit", configurations=len(records), **benchmark.identity)
        print(f"Audited {len(records)} configurations in {args.output}")
        return 0

    model = next((model for model in registry.models if model.id == args.model), None)
    if not model:
        raise ValueError("Unknown model ID")
    if (model.task == "mt") != bool(args.target):
        raise ValueError("Supply --target only and always for MT")
    if bool(args.terms) != bool(args.terms_sha256) or (
        args.terms and model.task != "mt"
    ):
        raise ValueError("MT terminology requires both --terms and --terms-sha256")
    planned = outcome(
        model, benchmark, args.language, args.split, args.target, args.noncommercial
    )
    if args.execute:
        result = execute(model, planned, benchmark, args)
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        export(args.output, [planned])
        event(args.output, "preview", status=planned["status"])
        result = planned
    print(f"{result['status']} · {result['reason']}")
    return (
        0 if result["status"] in {"READY_TO_RUN", "MEASURED", "AWAITING_HUMAN"} else 2
    )


if __name__ == "__main__":
    sys.exit(main())
