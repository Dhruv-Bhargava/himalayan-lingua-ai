"""Build, review, search and export the local translation memory."""

import argparse
import csv
import json
import sqlite3
import sys
from pathlib import Path

import pyarrow as pa
from pdfminer.pdfexceptions import PDFException

from lingua_data.acquisition.cli import DEFAULT_CATALOGUE, ROOT
from lingua_data.discovery.cli import DEFAULT_REGISTRY

from .align import canonical
from .export import new_output, snapshot
from .inputs import PAIRS, Plan, Review
from .memory import STATES, open_memory, review
from .pipeline import build_database


def emit(item):
    print(json.dumps(item, ensure_ascii=True))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser(
        "build", help="Build a new database and exports from approved sources"
    )
    build.add_argument(
        "--plan", type=Path, default=ROOT / "configs" / "parallel_inputs.json"
    )
    build.add_argument("--catalogue", type=Path, default=DEFAULT_CATALOGUE)
    build.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    build.add_argument("--datasets", type=Path, default=ROOT / "datasets")
    build.add_argument("--output", type=Path, default=ROOT / "local_data" / "phase05")
    for name in ("review", "queue", "lookup", "export"):
        command = commands.add_parser(name)
        command.add_argument("--database", type=Path, required=True)
        if name == "review":
            command.add_argument("kind", choices=("pair", "term"))
            command.add_argument("id")
            command.add_argument("--reviewer", required=True)
            command.add_argument("--evidence", required=True)
            command.add_argument("--decision", required=True, choices=STATES[1:])
        elif name == "queue":
            command.add_argument("--pair", choices=PAIRS, required=True)
            command.add_argument("--state", choices=STATES, default="machine_aligned")
        elif name == "lookup":
            command.add_argument("--pair", choices=PAIRS, required=True)
            command.add_argument("--text", required=True)
        else:
            command.add_argument("--output", type=Path, required=True)
    try:
        run(parser.parse_args(argv))
    except (
        OSError,
        ValueError,
        csv.Error,
        sqlite3.Error,
        PDFException,
        pa.ArrowException,
    ) as error:
        print(f"parallel: {error}", file=sys.stderr)
        return 1
    return 0


def run(args):
    if args.command == "build":
        plan = Plan.model_validate_json(args.plan.read_bytes())
        with new_output(args.output) as directory:
            database = directory / "translation_memory.sqlite"
            build_database(database, plan, args.catalogue, args.registry, args.datasets)
            with open_memory(database) as db:
                summary = snapshot(db, directory)
        emit(summary)
        return

    with open_memory(args.database) as db:
        if args.command == "review":
            review(
                db,
                args.kind,
                args.id,
                Review(
                    reviewer=args.reviewer,
                    evidence=args.evidence,
                    decision=args.decision,
                ),
            )
            emit({"id": args.id, "review_status": args.decision})
        elif args.command == "export":
            db.execute("BEGIN")
            with new_output(args.output) as directory:
                summary = snapshot(db, directory)
            emit(summary)
        else:
            if args.command == "queue":
                rows = db.execute(
                    "SELECT pair_id, state, payload FROM pairs WHERE language_pair=? AND state=? ORDER BY pair_id",
                    (args.pair, args.state),
                )
            else:
                rows = db.execute(
                    "SELECT pair_id, state, payload FROM pairs WHERE language_pair=? AND source_key=? "
                    "AND state IN ('human_reviewed','expert_validated') ORDER BY state, pair_id",
                    (args.pair, canonical(args.text)),
                )
            for row in rows:
                emit(
                    {
                        "pair_id": row["pair_id"],
                        "review_status": row["state"],
                        **json.loads(row["payload"]),
                    }
                )
