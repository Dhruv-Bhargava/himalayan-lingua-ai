"""Snapshot review tiers and training candidates with measured dataset cards."""

import json
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from .inputs import PAIRS
from .memory import STATES

VERSION = "phase05-v1"


@contextmanager
def new_output(output):
    if output.exists():
        raise ValueError("Output already exists; select a new run directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".parallel-") as scratch:
        stage = Path(scratch) / "published"
        stage.mkdir()
        yield stage
        stage.rename(output)


def write_line(handle, row):
    handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_metadata(db, audits, inputs):
    db.executemany(
        "INSERT INTO metadata(name, payload) VALUES (?, ?)",
        (
            ("excluded_assets", json.dumps(audits)),
            ("configured_inputs", json.dumps(inputs)),
        ),
    )


def dataset_card(pair, counts):
    return (
        f"# {pair} translation candidates\n\n"
        f"Processing version {VERSION}.\n\n"
        f"- Machine-aligned or publisher-paired, awaiting review: {counts['machine_aligned']}\n"
        f"- Human-reviewed, pending expert validation: {counts['human_reviewed']}\n"
        f"- Expert-validated: {counts['expert_validated']}\n"
        f"- Rejected: {counts['rejected']}\n"
        f"- Training candidates: {counts['training_candidates']}\n\n"
        "Training candidates contain human-reviewed and expert-validated pairs. "
        "They retain original and NFC text, per-side provenance and rights, review state, "
        "and mechanical alignment and consistency signals. Heuristic scores are uncalibrated. "
        "Publisher-paired rows have a null score. No split, model training, or machine "
        "translation was performed. Group source documents and shared prompts before splitting. "
        "Check per-side redistribution terms before sharing any records.\n"
    )


def snapshot(db, directory):
    metadata = {
        row["name"]: json.loads(row["payload"])
        for row in db.execute("SELECT * FROM metadata")
    }
    summary = {
        "schema_version": 1,
        "version": VERSION,
        **metadata,
        "pairs": {},
        "glossary": dict.fromkeys(STATES, 0),
        "issue_counts": {},
    }
    for pair in PAIRS:
        group = directory / pair
        group.mkdir()
        counts = dict.fromkeys((*STATES, "training_candidates"), 0)
        with ExitStack() as stack:
            files = {
                state: stack.enter_context(
                    (group / f"{state}.jsonl").open("w", encoding="utf-8")
                )
                for state in (*STATES, "training_candidates")
            }
            for row in db.execute(
                "SELECT pair_id, state, payload FROM pairs WHERE language_pair=? ORDER BY state, pair_id",
                (pair,),
            ):
                state = row["state"]
                record = {
                    "pair_id": row["pair_id"],
                    "review_status": state,
                    **json.loads(row["payload"]),
                }
                write_line(files[state], record)
                counts[state] += 1
                if state in {"human_reviewed", "expert_validated"}:
                    write_line(files["training_candidates"], record)
                    counts["training_candidates"] += 1
        (group / "DATASET_CARD.md").write_text(
            dataset_card(pair, counts), encoding="utf-8"
        )
        summary["pairs"][pair] = counts

    with (directory / "glossary.jsonl").open("w", encoding="utf-8") as glossary:
        for row in db.execute(
            "SELECT term_id, kind, state, payload FROM glossary ORDER BY term_id"
        ):
            write_line(
                glossary,
                {
                    "term_id": row["term_id"],
                    "kind": row["kind"],
                    "review_status": row["state"],
                    **json.loads(row["payload"]),
                },
            )
            summary["glossary"][row["state"]] += 1

    with (directory / "review-history.jsonl").open("w", encoding="utf-8") as history:
        for row in db.execute("SELECT * FROM reviews ORDER BY sequence"):
            write_line(history, dict(row))
    with (directory / "review-issues.jsonl").open("w", encoding="utf-8") as issues:
        for row in db.execute("SELECT payload FROM issues ORDER BY sequence"):
            item = json.loads(row["payload"])
            write_line(issues, item)
            reason = item["reason"]
            summary["issue_counts"][reason] = summary["issue_counts"].get(reason, 0) + 1

    (directory / "report.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary
