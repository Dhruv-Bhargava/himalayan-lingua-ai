"""Construct local, audited monolingual corpus exports."""

import argparse
import csv
import json
import sys
from pathlib import Path

import pyarrow as pa
from pdfminer.pdfexceptions import PDFException

from lingua_data.acquisition.cli import DEFAULT_CATALOGUE, ROOT
from lingua_data.discovery.cli import DEFAULT_REGISTRY

from .pipeline import Plan, build


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plan", type=Path, default=ROOT / "configs" / "corpus_inputs.json"
    )
    parser.add_argument("--catalogue", type=Path, default=DEFAULT_CATALOGUE)
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--datasets", type=Path, default=ROOT / "datasets")
    parser.add_argument("--output", type=Path, default=ROOT / "local_data" / "phase04")
    parser.add_argument("--unit", choices=("paragraph", "sentence"), default="sentence")
    args = parser.parse_args(argv)
    try:
        plan = Plan.model_validate_json(args.plan.read_bytes())
        report = build(
            plan, args.catalogue, args.registry, args.datasets, args.output, args.unit
        )
    except (OSError, ValueError, csv.Error, PDFException, pa.ArrowException) as error:
        print(f"corpus: {error}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, ensure_ascii=True))
    return 0
