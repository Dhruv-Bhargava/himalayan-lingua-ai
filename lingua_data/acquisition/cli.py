"""Preview, acquire and verify individually approved linguistic resources."""

import argparse
import json
import os
import sys
from pathlib import Path

import httpx
from pydantic import ValidationError

from lingua_data.discovery.cli import DEFAULT_REGISTRY, read_registry

from .archives import extract
from .policy import Catalogue, blockers
from .store import acquire, check
from .transfer import MIB, AcquisitionError, Limits, TransferClient

ROOT = DEFAULT_REGISTRY.parent.parent
DEFAULT_CATALOGUE = ROOT / "configs" / "acquisition.json"


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Use a positive integer")
    return number


def display(payload):
    print(json.dumps(payload, ensure_ascii=True, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--catalogue", type=Path, default=DEFAULT_CATALOGUE)
    parser.add_argument("--root", type=Path, default=ROOT / "datasets")
    parser.add_argument("--max-mib", type=positive, default=16)
    parser.add_argument("--reserve-mib", type=positive, default=512)
    parser.add_argument("--rate-kib", type=positive, default=2048)
    parser.add_argument("--retries", type=int, choices=range(6), default=3)
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser(
        "list", help="List registry sources and configured files"
    )
    listing.add_argument("--language")
    for name in ("preview", "download", "resume", "check", "extract"):
        command = commands.add_parser(name)
        command.add_argument("asset")
        if name == "extract":
            command.add_argument("--max-expanded-mib", type=positive, default=128)
    args = parser.parse_args(argv)

    try:
        return run(args)
    except ValidationError as error:
        # Avoid printing raw catalogue values, including a wrongly pasted credential.
        print(
            f"Acquisition: invalid catalogue ({error.error_count()} validation errors)",
            file=sys.stderr,
        )
    except httpx.HTTPError as error:
        print(
            f"Acquisition: HTTP client error ({type(error).__name__})", file=sys.stderr
        )
    except (AcquisitionError, ValueError, OSError) as error:
        print(f"Acquisition: {error}", file=sys.stderr)
    return 1


def run(args):
    sources = {source["id"]: source for source in read_registry(args.registry)}
    configuration = Catalogue.model_validate_json(args.catalogue.read_bytes())
    assets = {asset.id: asset for asset in configuration.assets}
    if any(asset.source_id not in sources for asset in assets.values()):
        raise AcquisitionError("Catalogue refers to an unknown discovery source")
    if args.command == "list":
        display(
            [
                {
                    "source": source["id"],
                    "access": source["access"],
                    "languages": source["languages"],
                    "assets": [
                        asset.id
                        for asset in assets.values()
                        if asset.source_id == source["id"]
                    ],
                }
                for source in sources.values()
                if not args.language or args.language in source["languages"]
            ]
        )
        return 0
    if args.asset not in assets:
        raise AcquisitionError("Unknown asset ID. Use list to find a catalogued asset.")

    asset = assets[args.asset]
    source = sources[asset.source_id]
    root = args.root.resolve()
    if args.command == "check":
        manifest, _ = check(root, asset)
        display(manifest)
        return 0

    token = (
        os.getenv("HF_TOKEN")
        if asset.hf_repo and source["access"] != "immediately downloadable"
        else None
    )
    limits = Limits(
        args.max_mib * MIB, args.reserve_mib * MIB, args.rate_kib * 1024, args.retries
    )
    issues = blockers(asset, source, token)
    if (
        args.command in {"preview", "download", "resume"}
        and asset.expected_bytes
        and asset.expected_bytes > limits.max_bytes
    ):
        issues.append("File exceeds the configured download size limit")
    if args.command == "preview":
        display(
            {
                "asset": asset.model_dump(),
                "download_url": asset.download_url,
                "source_access": source["access"],
                "max_download_bytes": limits.max_bytes,
                "reserve_bytes": limits.reserve,
                "bytes_per_second": limits.bytes_per_second,
                "blockers": issues,
            }
        )
        return 0
    if issues:
        raise AcquisitionError(". ".join(issues))
    if args.command == "extract":
        display(extract(root, asset, args.max_expanded_mib * MIB, limits.reserve))
        return 0
    with httpx.Client(
        timeout=30, headers={"User-Agent": "HimalayanLinguaAI/0.2 acquisition"}
    ) as client:
        display(
            acquire(
                root,
                asset,
                source,
                TransferClient(client, limits),
                token,
                resume=args.command == "resume",
            )
        )
    return 0
