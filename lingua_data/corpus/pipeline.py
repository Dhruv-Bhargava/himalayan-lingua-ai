"""Build separate local monolingual exports from checksum-verified acquisitions."""

import hashlib
import json
import sqlite3
import tempfile
from collections import Counter
from contextlib import ExitStack, closing
from pathlib import Path
from typing import Literal

import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict, Field, model_validator

from lingua_data.acquisition.policy import Catalogue
from lingua_data.acquisition.store import check
from lingua_data.acquisition.transfer import AcquisitionError
from lingua_data.discovery.cli import read_registry

from .dedup import Dedup
from .extract import extract
from .quality import (
    MAX_SEGMENT_BYTES,
    TARGET_SCRIPTS,
    assess,
    encoding_flags,
    letters_by_script,
    native_tokens,
    sentence_spans,
)

SCHEMA_VERSION = 1
PROCESSING_VERSION = "phase04-v1"
SUPPORTED = {"txt", "pdf", "html", "htm", "csv", "tsv", "json", "jsonl", "parquet"}
CORPUS_SCHEMA = pa.schema(
    [
        (name, pa.string())
        for name in (
            "record_id",
            "original_text",
            "normalized_text",
            "language",
            "source",
            "source_url",
            "download_url",
            "revision",
            "input_sha256",
            "retrieved_at",
            "asset_id",
            "locator",
            "licence",
            "rights_evidence",
            "training_permission",
            "redistribution_permission",
            "origin",
            "review_status",
            "tier",
            "language_evidence",
            "language_label",
            "script",
            "unit",
            "processing_version",
        )
    ]
    + [("page", pa.int32()), ("segment", pa.int32())]
)


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid")
    asset_id: str
    mode: Literal["corpus", "reference", "diagnostic"]
    language: Literal["lep", "sip"] | None = None
    language_evidence: str | None = None
    text_field: str = Field(default="text", min_length=1)
    language_field: str | None = Field(default=None, min_length=1)


class Plan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: Literal[1]
    inputs: list[Input]

    @model_validator(mode="after")
    def unique_inputs(self):
        if len({item.asset_id for item in self.inputs}) != len(self.inputs):
            raise ValueError("Duplicate plan asset ID")
        return self


def write_line(handle, row):
    handle.write(json.dumps(row, ensure_ascii=False) + "\n")


class CorpusWriter:
    def __init__(self, stack, directory, language):
        self.json = stack.enter_context(
            (directory / f"{language}.jsonl").open("w", encoding="utf-8")
        )
        self.parquet = stack.enter_context(
            pq.ParquetWriter(directory / f"{language}.parquet", CORPUS_SCHEMA)
        )
        self.rows = []
        self.bytes = 0

    def append(self, row):
        write_line(self.json, row)
        self.rows.append(row)
        self.bytes += len(row["original_text"].encode("utf-8")) + len(
            row["normalized_text"].encode("utf-8")
        )
        if len(self.rows) >= 128 or self.bytes >= 2 * 1024 * 1024:
            self.flush()

    def flush(self):
        if self.rows:
            self.parquet.write_table(
                pa.Table.from_pylist(self.rows, schema=CORPUS_SCHEMA)
            )
            self.rows.clear()
            self.bytes = 0


def provenance(receipt):
    identity = receipt["identity"]
    return {
        "asset_id": receipt["asset_id"],
        "source": identity["source_id"],
        "source_url": receipt["source_url"],
        "download_url": identity["url"],
        "revision": identity["revision"],
        "input_sha256": receipt["sha256"],
        "retrieved_at": receipt["downloaded_at"],
        "licence": receipt["licence"],
        "rights_evidence": receipt["rights_evidence"],
        "origin": identity["origin"],
        "training_permission": receipt["training"],
        "redistribution_permission": receipt["redistribution"],
    }


def queue_entry(queue, report, metadata, reasons, **details):
    report["review_items"] += 1
    report["reasons"].update(reasons)
    write_line(
        queue, {**metadata, **details, "reasons": reasons, "review_status": "pending"}
    )


def source_counter(item):
    return {
        "asset_id": item.asset_id,
        "language": item.language,
        "mode": item.mode,
        "pieces": 0,
        "accepted": 0,
        "review_items": 0,
        "reasons": Counter(),
        "letters_by_script": Counter(),
        "ocr_pages": [],
        "possible_ocr_layer_pages": [],
        "missing_pages": [],
    }


def record_id(meta, locator, segment, unit):
    identity = [
        PROCESSING_VERSION,
        meta["asset_id"],
        meta["input_sha256"],
        locator,
        segment,
        unit,
    ]
    return hashlib.sha256(
        json.dumps(identity, separators=(",", ":")).encode()
    ).hexdigest()


def audit_reference(pieces, item, meta, queue, report):
    defects = 0
    extraction_flags = set()
    for piece in pieces:
        observe_piece(report, piece)
        extraction_flags.update(piece.flags)
        defects += bool(encoding_flags(piece.text))
    reasons = (
        ["lexicon_or_reference_excluded"]
        if item.mode == "reference"
        else ["diagnostic_only"]
    )
    if item.mode == "diagnostic":
        if meta["training_permission"] != "allowed":
            reasons.append("training_permission_unresolved")
        if meta["origin"] == "machine-derived":
            reasons.append("machine_derived_needs_review")
    reasons.extend(sorted(extraction_flags))
    target = TARGET_SCRIPTS.get(item.language)
    if target and not report["letters_by_script"][target]:
        reasons.append("no_native_script_letters")
        if item.mode == "diagnostic":
            reasons.append("needs_native_ocr_or_human_transcription_from_source_images")
    if defects:
        reasons.append("possible_legacy_or_broken_font")
    queue_entry(
        queue,
        report,
        meta,
        reasons,
        page=None,
        locator="source",
        flagged_pieces=defects,
    )


def observe_piece(report, piece):
    report["pieces"] += 1
    report["letters_by_script"].update(letters_by_script(piece.text))
    for flag, field in (
        ("likely_scan_needs_ocr", "ocr_pages"),
        ("possible_ocr_layer", "possible_ocr_layer_pages"),
        ("no_extractable_text", "missing_pages"),
    ):
        pages = report[field]
        if (
            piece.page is not None
            and flag in piece.flags
            and (not pages or pages[-1] != piece.page)
        ):
            pages.append(piece.page)


def corpus_pieces(
    pieces, item, meta, report, writer, queue, dedup, db, language_stats, unit
):
    language = item.language
    for piece in pieces:
        observe_piece(report, piece)
        location = {
            "page": piece.page,
            "locator": piece.locator,
            "language_label": piece.language_label,
        }
        if len(piece.text.encode("utf-8")) > MAX_SEGMENT_BYTES:
            queue_entry(queue, report, meta, ["segment_exceeds_byte_limit"], **location)
            continue
        spans = (
            sentence_spans(piece.text)
            if unit == "sentence" and piece.text
            else (piece.text,)
        )
        for index, original in enumerate(spans, 1):
            nfc, _, flags = assess(
                original,
                language,
                piece.language_label,
                item.language_evidence,
                piece.flags,
            )
            if piece.page is not None and "no_native_script_letters" in flags:
                flags.append("possible_legacy_font_or_wrong_document_language")
            context = {
                **location,
                "segment": index,
                "original_text": original,
                "normalized_text": nfc,
            }
            if flags:
                queue_entry(queue, report, meta, flags, **context)
                continue
            row_id = record_id(meta, piece.locator, index, unit)
            duplicate = dedup.find_or_add(language, row_id, nfc)
            if duplicate:
                reason, related = duplicate
                queue_entry(
                    queue, report, meta, [reason], related_record_id=related, **context
                )
                continue
            row = {
                **meta,
                **context,
                "record_id": row_id,
                "review_status": "unreviewed",
                "tier": "bronze",
                "unit": unit,
                "processing_version": PROCESSING_VERSION,
                "script": TARGET_SCRIPTS[language],
                "language_evidence": item.language_evidence,
            }
            writer.append({key: row[key] for key in CORPUS_SCHEMA.names})
            queue_entry(
                queue,
                report,
                meta,
                ["pending_expert_review"],
                record_id=row_id,
                **location,
            )
            report["accepted"] += 1
            stats = language_stats[language]
            counts, total = native_tokens(nfc, TARGET_SCRIPTS[language])
            stats.update(
                {
                    "records": 1,
                    "native_graphemes": sum(counts.values()),
                    "nonspace_graphemes": total,
                }
            )
            db.executemany(
                "INSERT INTO vocab VALUES (?, ?, ?) ON CONFLICT(language, grapheme) "
                "DO UPDATE SET frequency=frequency + excluded.frequency",
                ((language, token, count) for token, count in counts.items()),
            )


def process(item, asset, registry, root, report, resources):
    writers, queue, dedup, db, stats, unit = resources
    source = registry.get(asset.source_id) if asset else None
    if (
        asset is None
        or not asset.approved
        or source is None
        or source["access"] in {"unavailable", "unverified"}
    ):
        queue_entry(
            queue,
            report,
            {"asset_id": item.asset_id, "language": item.language},
            ["unapproved_or_unknown_source"],
        )
        return
    try:
        receipt, path = check(root, asset)
    except AcquisitionError:
        queue_entry(
            queue,
            report,
            {"asset_id": item.asset_id, "language": item.language},
            ["missing_or_invalid_acquisition_receipt"],
        )
        return
    meta = {
        **provenance(receipt),
        "language": item.language,
        "language_evidence": item.language_evidence,
    }
    report.update(
        {
            "input_sha256": meta["input_sha256"],
            "source_url": meta["source_url"],
            "bytes": receipt["bytes"],
        }
    )
    if (
        receipt["licence"] != asset.licence
        or receipt["rights_evidence"] != asset.rights_evidence
        or (
            source["access"] != "immediately downloadable"
            and not receipt.get("access_evidence")
        )
    ):
        queue_entry(queue, report, meta, ["rights_or_access_evidence_changed"])
        return
    if item.language and (
        item.language not in asset.languages or item.language not in source["languages"]
    ):
        queue_entry(queue, report, meta, ["language_conflicts_with_acquisition"])
        return
    if asset.format not in SUPPORTED:
        queue_entry(queue, report, meta, ["unsupported_document_format"])
        return
    pieces = extract(
        path,
        asset.format,
        item.text_field,
        item.language_field,
        audit=item.mode != "corpus",
    )
    if item.mode != "corpus":
        audit_reference(pieces, item, meta, queue, report)
        return
    if (
        receipt["training"] != "allowed"
        or asset.training != "allowed"
        or receipt["identity"]["origin"] != "authentic"
        or not item.language
        or not (item.language_evidence or "").strip()
    ):
        queue_entry(
            queue, report, meta, ["corpus_rights_origin_or_language_unverified"]
        )
        return
    corpus_pieces(
        pieces,
        item,
        meta,
        report,
        writers[item.language],
        queue,
        dedup,
        db,
        stats,
        unit,
    )


def build(plan, catalogue, registry_path, root, output, unit):
    assets = {
        asset.id: asset
        for asset in Catalogue.model_validate_json(catalogue.read_bytes()).assets
    }
    registry = {row["id"]: row for row in read_registry(registry_path)}
    if output.exists():
        raise ValueError("Output already exists; choose a new corpus run directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    corpus_stats = {
        lang: Counter(records=0, native_graphemes=0, nonspace_graphemes=0)
        for lang in TARGET_SCRIPTS
    }
    sources = []
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".corpus-") as scratch:
        directory = Path(scratch) / "published"
        directory.mkdir()
        with (
            closing(sqlite3.connect(Path(scratch) / "processing.sqlite")) as db,
            ExitStack() as stack,
        ):
            db.execute("PRAGMA cache_size=-8192")
            db.execute("PRAGMA temp_store=FILE")
            db.execute(
                "CREATE TABLE vocab (language TEXT, grapheme TEXT, frequency INTEGER, PRIMARY KEY(language, grapheme))"
            )
            dedup = Dedup(db)
            writers = {
                lang: CorpusWriter(stack, directory, lang) for lang in TARGET_SCRIPTS
            }
            queue = stack.enter_context(
                (directory / "review.jsonl").open("w", encoding="utf-8")
            )
            for item in plan.inputs:
                report = source_counter(item)
                process(
                    item,
                    assets.get(item.asset_id),
                    registry,
                    root,
                    report,
                    (writers, queue, dedup, db, corpus_stats, unit),
                )
                db.commit()
                letters = sum(report["letters_by_script"].values())
                script = TARGET_SCRIPTS.get(item.language)
                native_letters = report["letters_by_script"].get(script, 0)
                report["native_letters"] = native_letters
                report["native_letter_share"] = (
                    native_letters / letters if script and letters else None
                )
                sources.append(report)
            for lang, writer in writers.items():
                writer.flush()
                with (directory / f"{lang}.vocab.jsonl").open(
                    "w", encoding="utf-8"
                ) as handle:
                    types = 0
                    for token, count in db.execute(
                        "SELECT grapheme, frequency FROM vocab WHERE language=? ORDER BY frequency DESC, grapheme",
                        (lang,),
                    ):
                        types += 1
                        write_line(handle, {"grapheme": token, "count": count})
                corpus_stats[lang]["native_grapheme_types"] = types
        totals = {}
        for lang, stats in corpus_stats.items():
            totals[lang] = {
                **stats,
                "native_grapheme_coverage": (
                    stats["native_graphemes"] / stats["nonspace_graphemes"]
                    if stats["nonspace_graphemes"]
                    else None
                ),
            }
        summary = {
            "schema_version": SCHEMA_VERSION,
            "processing_version": PROCESSING_VERSION,
            "unit": unit,
            "corpora": totals,
            "sources": sources,
        }
        (directory / "report.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        directory.rename(output)
    return summary
