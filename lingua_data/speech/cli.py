"""Process authorized speech and record local human transcript decisions."""

import argparse
import json
import os
import secrets
import sys
from datetime import UTC, datetime
from pathlib import Path

from lingua_data.acquisition.cli import DEFAULT_CATALOGUE, ROOT
from lingua_data.acquisition.store import exclusive
from lingua_data.acquisition.transfer import AcquisitionError
from lingua_data.corpus.extract import bounded_lines
from lingua_data.discovery.cli import DEFAULT_REGISTRY

from .pipeline import build, transcript_ok
from .policy import Plan, Review

DEFAULT_LOCAL = ROOT / "local_data" / "speech"


def key_for(path, needed):
    if not needed:
        return b""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        try:
            with os.fdopen(
                os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb"
            ) as file:
                file.write(secrets.token_bytes(32))
        except FileExistsError:
            pass
    with path.open("rb") as file:
        key = file.read(33)
    if len(key) != 32:
        raise ValueError(
            "Keep the original 32-byte local speaker key or supply a valid key file"
        )
    return key


def add_review(args):
    decision = Review(
        segment_id=args.segment_id,
        reviewer=args.reviewer,
        evidence=args.evidence,
        decision=args.decision,
        text=args.text,
        reviewed_at=datetime.now(UTC).isoformat(),
    )
    candidate = None
    with args.queue.open("rb") as stream:
        for line in bounded_lines(stream):
            row = json.loads(line)
            if row.get("segment_id") == decision.segment_id and row.get("reason") in {
                "transcript_review_pending",
                "transcript_requires_correction",
            }:
                candidate = row
                break
    if candidate is None:
        raise ValueError("No pending transcript review in the specified queue")
    if decision.decision == "approved" and not transcript_ok(
        decision.text or candidate.get("original_transcript"), candidate["language"]
    ):
        raise ValueError("Approval requires text with valid target-script content")
    args.ledger.parent.mkdir(parents=True, exist_ok=True)
    with (
        exclusive(args.ledger.parent / (args.ledger.name + ".lock")),
        args.ledger.open("a", encoding="utf-8") as output,
    ):
        output.write(decision.model_dump_json() + "\n")
    return {"segment_id": decision.segment_id, "decision": decision.decision}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("build")
    run.add_argument(
        "--plan", type=Path, default=ROOT / "configs" / "speech_inputs.json"
    )
    run.add_argument("--catalogue", type=Path, default=DEFAULT_CATALOGUE)
    run.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    run.add_argument("--datasets", type=Path, default=ROOT / "datasets")
    run.add_argument("--output", type=Path, default=ROOT / "local_data" / "phase06")
    run.add_argument("--speaker-key", type=Path, default=DEFAULT_LOCAL / "speaker.key")
    review = commands.add_parser("review")
    review.add_argument("--queue", type=Path, required=True)
    review.add_argument("--segment-id", required=True)
    review.add_argument("--reviewer", required=True)
    review.add_argument("--evidence", required=True)
    review.add_argument("--text")
    review.add_argument("--decision", choices=["approved", "rejected"], required=True)
    for command in (run, review):
        command.add_argument(
            "--ledger", type=Path, default=DEFAULT_LOCAL / "reviews.jsonl"
        )

    args = parser.parse_args(argv)
    try:
        if args.command == "review":
            result = add_review(args)
        else:
            plan = Plan.model_validate_json(args.plan.read_bytes())
            result = build(
                plan,
                args.catalogue,
                args.registry,
                args.datasets,
                args.output,
                args.ledger,
                key_for(args.speaker_key, bool(plan.recordings)),
            )
    except (OSError, ValueError, AcquisitionError) as error:
        print(f"speech: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=True, indent=2))
    return 0
