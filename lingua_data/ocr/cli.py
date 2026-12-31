"""Generate synthetic OCR pilots, audit BhartiOCR, and validate real annotations."""

import argparse
import json
import shutil
import sys
import tarfile
from collections import Counter
from pathlib import Path

from fontTools.ttLib import TTLibError
from freetype import FT_Exception
from pypdfium2 import PdfiumError

from lingua_data.acquisition.cli import DEFAULT_CATALOGUE, ROOT
from lingua_data.acquisition.policy import Catalogue
from lingua_data.acquisition.transfer import AcquisitionError
from lingua_data.discovery.cli import DEFAULT_REGISTRY, read_registry
from lingua_data.parallel.export import new_output
from lingua_data.parallel.inputs import verified_asset

from .audit import inspect_shard
from .generate import (
    SCRIPTS,
    VERSION,
    approved_variants,
    checksum_text,
    fixture_variants,
    fonts_for,
    generate,
)
from .real import prepare, validate
from .rendering import image_digest

FIXTURES = ROOT / "tests" / "fixtures" / "lingua_native.jsonl"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalogue", type=Path, default=DEFAULT_CATALOGUE)
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--datasets", type=Path, default=ROOT / "datasets")
    commands = parser.add_subparsers(dest="command", required=True)
    synthetic = commands.add_parser("generate")
    synthetic.add_argument("--mode", choices=("fixture", "approved"), default="fixture")
    synthetic.add_argument("--asset")
    synthetic.add_argument("--language", choices=tuple(SCRIPTS))
    synthetic.add_argument("--reviews", type=Path)
    synthetic.add_argument(
        "--qa-dir", type=Path, default=ROOT / "local_data" / "phase03"
    )
    synthetic.add_argument("--count", type=int, default=120)
    synthetic.add_argument("--variants", type=int, default=30)
    synthetic.add_argument("--seed", type=int, default=7187)
    synthetic.add_argument("--max-pixels", type=int, default=1_000_000)
    synthetic.add_argument("--max-mib", type=int, default=32)
    synthetic.add_argument("--pilot-report", type=Path)
    synthetic.add_argument("--visual-review-reference")
    for name in ("generate", "inspect-bharti", "prepare-real", "validate-real"):
        command = synthetic if name == "generate" else commands.add_parser(name)
        command.add_argument("--output", type=Path, required=True)
        if name == "prepare-real":
            command.add_argument("--asset", required=True)
            command.add_argument("--language", choices=("lep", "sip"), required=True)
            command.add_argument("--page", type=int, default=1)
            command.add_argument("--evaluation-rights-reference", required=True)
        elif name == "validate-real":
            command.add_argument("--project", type=Path, required=True)
            command.add_argument("--annotations", type=Path, required=True)
            command.add_argument("--review-reference")
    args = parser.parse_args(argv)
    try:
        result = run(args)
    except (
        OSError,
        ValueError,
        AcquisitionError,
        tarfile.TarError,
        TTLibError,
        FT_Exception,
        PdfiumError,
    ) as error:
        print(f"ocr: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=True, indent=2))
    return 0


def run(args):
    if args.command == "validate-real":
        return validate(
            args.project, args.annotations, args.output, args.review_reference
        )
    if args.command == "generate" and args.mode == "fixture":
        return generate_run(args)
    assets = {
        asset.id: asset
        for asset in Catalogue.model_validate_json(args.catalogue.read_bytes()).assets
    }
    registry = {source["id"]: source for source in read_registry(args.registry)}
    if args.command == "inspect-bharti":
        try:
            asset, meta, path = verified_asset(
                args.datasets,
                "bhartiocr-lep-pilot",
                assets,
                registry,
                ["lep"],
                training=False,
            )
        except AcquisitionError as error:
            result = {
                "status": "blocked",
                "asset": "bhartiocr-lep-pilot",
                "candidate_keys": 0,
                "paired_members": 0,
                "training_eligible": 0,
                "reason": str(error),
            }
            with new_output(args.output) as stage:
                (stage / "report.json").write_text(
                    json.dumps(result, indent=2) + "\n", encoding="utf-8"
                )
            return result
        if (
            asset.source_id != "bhartiocr-lep"
            or asset.revision != "d2d83c6657179b8a957c723d151c6c8dfbc0b642"
            or asset.hf_path != "data/lepcha/lep_train_00005.tar"
            or asset.expected_bytes != 40499200
        ):
            raise ValueError(
                "Inspection is restricted to the pinned Lepcha pilot shard"
            )
        return inspect_shard(path, meta, args.output)
    if args.command == "prepare-real":
        if not args.evaluation_rights_reference.strip():
            raise ValueError("An item-specific evaluation rights reference is required")
        asset, meta, path = verified_asset(
            args.datasets, args.asset, assets, registry, [args.language], training=False
        )
        if asset.origin != "authentic":
            raise ValueError("Real annotation requires an authentic source document")
        return prepare(
            path,
            asset.format,
            args.page,
            meta,
            args.language,
            args.evaluation_rights_reference,
            args.output,
        )
    if not args.asset or not args.language or args.reviews is None:
        raise ValueError(
            "Approved generation needs an asset, declared language and reviewed span inventory"
        )
    return generate_run(
        args,
        verified_asset(
            args.datasets, args.asset, assets, registry, [args.language], training=True
        ),
    )


def generate_run(args, resolved=None):
    if not (
        1 <= args.count <= 100_000
        and 1 <= args.variants <= 1000
        and 100_000 <= args.max_pixels <= 2_000_000
        and 1 <= args.max_mib <= 8192
    ):
        raise ValueError(
            "Unsupported sample count, variant count, pixel cap or storage budget"
        )
    fonts = fonts_for(
        args.qa_dir,
        json.loads((ROOT / "configs" / "lingua_qa_assets.json").read_bytes()),
    )
    errors = Counter()
    if resolved is None:
        if args.asset or args.language or args.reviews:
            raise ValueError(
                "Fixture mode only uses the checked-in engineering fixtures"
            )
        if args.count > 500:
            raise ValueError("Engineering fixtures are limited to pilot batches")
        source = image_digest(FIXTURES)

        def labels(db):
            return fixture_variants(args, FIXTURES)
    else:
        asset, path_meta, path = resolved
        source = [path_meta["input_sha256"], image_digest(args.reviews), args.language]

        def labels(db):
            return approved_variants(args, asset, path, path_meta, errors, db)

    payload = [
        VERSION,
        args.mode,
        source,
        args.max_pixels,
        args.seed,
        sorted(f["font_sha256"] for f in fonts.values()),
    ]
    fingerprint = checksum_text(json.dumps(payload, ensure_ascii=False))
    if args.count > 500:
        if not args.pilot_report or not (args.visual_review_reference or "").strip():
            raise ValueError(
                "Scale requires the matching pilot report and visual review reference"
            )
        report = json.loads(args.pilot_report.read_bytes())
        if (
            report.get("profile") != fingerprint
            or not 100 <= report.get("generated", 0) <= 500
        ):
            raise ValueError("Scale requires a matching 100–500 sample pilot")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(args.output.parent).free < (args.max_mib + 128) * 1024 * 1024:
        raise ValueError(
            "Insufficient disk for the configured budget and 128 MiB reserve"
        )
    return generate(args.output, args, fonts, labels, fingerprint, errors)
