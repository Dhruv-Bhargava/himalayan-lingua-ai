"""Private artifact receipts and human-readable reporting."""

import csv
from pathlib import Path

from training.cloud.data import SHASUM, dump, file_hash, metadata, relative_file
from training.cloud.engine import write_json


def checked_file(root, proof):
    path = relative_file(root, proof["path"])
    if path.stat().st_size != proof["bytes"] or file_hash(path) != proof["sha256"]:
        raise ValueError("OCR artifact failed its recorded hash or byte count")
    return path


def receipt(path):
    return {"path": path.name, "bytes": path.stat().st_size, "sha256": file_hash(path)}


def approved_snapshot(root, approval, expected, purpose):
    if (
        not root
        or not approval
        or not expected
        or not SHASUM.fullmatch(expected)
        or file_hash(approval) != expected
    ):
        raise ValueError(
            f"{purpose} requires a local snapshot and independently pinned approval receipt"
        )
    record = metadata(approval)
    needed = ("model", "revision", "licence", "rights_reference", "files")
    if record.get("purpose") != purpose or any(not record.get(key) for key in needed):
        raise ValueError(
            "Snapshot approval must identify the model, revision, licence and permitted purpose"
        )
    if not isinstance(record["files"], list) or any(
        not isinstance(item, dict) for item in record["files"]
    ):
        raise ValueError("Snapshot approval needs a list of file receipts")
    entries = record["files"]
    if len(entries) > 256 or any(path.is_symlink() for path in root.rglob("*")):
        raise ValueError("Snapshot exceeds the file limit or contains symbolic links")
    actual = {
        file.relative_to(root).as_posix() for file in root.rglob("*") if file.is_file()
    }
    if actual != {item["path"] for item in entries} or len(actual) != len(entries):
        raise ValueError("Snapshot contains unapproved or duplicate files")
    for proof in entries:
        checked_file(root, proof)
    return record


def bundle_model(root, expected):
    path = Path(root) / "model.json"
    if not expected or file_hash(path) != expected:
        raise ValueError("Model metadata requires an independently recorded SHA-256")
    info = metadata(path)
    if info.get("schema_version") != 1 or info.get("status") != "TRAINING_COMPLETED":
        raise ValueError("Only completed OCR training bundles can be used")
    return info, checked_file(path.parent, info["weights"])


def report(output, entries):
    write_json(output / "benchmark.json", {"schema_version": 1, "results": entries})
    fields = [
        "language",
        "partition",
        "status",
        "examples",
        "document_groups",
        "cer",
        "grapheme_error_rate",
        "p95_ms",
        "examples_per_second",
        "rss_peak_bytes",
        "peak_cuda_bytes",
        "reason",
    ]
    with (output / "benchmark.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(entries)
    lines = [
        "# OCR benchmark",
        "",
        "| Language | Partition | Status | Examples | Groups | CER | Grapheme error rate |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for item in entries:
        lines.append(
            "| "
            + " | ".join(
                str(item.get(key, ""))
                for key in (
                    "language",
                    "partition",
                    "status",
                    "examples",
                    "document_groups",
                    "cer",
                    "grapheme_error_rate",
                )
            )
            + " |"
        )
    lines.extend(["", "## Run details", "", "```json", dump(entries), "```", ""])
    (output / "benchmark.md").write_text("\n".join(lines), encoding="utf-8")
