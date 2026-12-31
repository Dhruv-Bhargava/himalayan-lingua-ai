"""Stream existing phase manifests and current rights evidence."""

import hashlib
import itertools
import json
import sqlite3
from collections import Counter
from contextlib import closing
from functools import partial
from pathlib import Path

import pyarrow.parquet as pq

from lingua_data.acquisition.policy import Catalogue
from lingua_data.acquisition.transfer import AcquisitionError
from lingua_data.corpus.extract import bounded_lines
from lingua_data.corpus.quality import normalize
from lingua_data.discovery.cli import read_registry
from lingua_data.parallel.inputs import verified_asset

from .model import digest, file_hash

MAX_ROW = 1024 * 1024


def json_file(path):
    with path.open("rb") as stream:
        payload = stream.read(8 * MAX_ROW + 1)
    if len(payload) > 8 * MAX_ROW:
        raise ValueError("Metadata file exceeds 8 MiB")
    return json.loads(payload)


def lines(path):
    with path.open("rb") as stream:
        for row in bounded_lines(stream, MAX_ROW):
            if row.strip():
                yield json.loads(row)


def read_rows(path, *, issues=None):
    # A malformed line must not hide later valid rows.
    with path.open("rb") as stream:
        row_number = 0
        while row := stream.readline(MAX_ROW + 1):
            row_number += 1
            if len(row) > MAX_ROW:
                while row and not row.endswith(b"\n"):
                    row = stream.readline(MAX_ROW + 1)
                if issues is not None:
                    issues["row_size_limit"] += 1
                continue
            if not row.strip():
                continue
            try:
                payload = json.loads(row)
                if not isinstance(payload, dict):
                    raise TypeError("Expected an object")
            except (ValueError, TypeError, UnicodeError):
                if issues is not None:
                    issues["invalid_json_row"] += 1
                continue
            yield row_number, payload


def inventory(datasets, catalogue, registry_path):
    assets = {
        item.id: item
        for item in Catalogue.model_validate_json(catalogue.read_bytes()).assets
    }
    registry = {item["id"]: item for item in read_registry(registry_path)}
    verified, raw, extracts = {}, [], []
    root = datasets / "manifests" / "acquisition"
    accounted = set()
    for path in sorted(root.glob("*.json")):
        asset = assets.get(path.stem)
        row = {"asset_id": path.stem, "status": "invalid"}
        try:
            if asset is None:
                raise ValueError("Receipt is absent from the effective catalogue")
            _, meta, media = verified_asset(
                datasets, asset.id, assets, registry, asset.languages, training=False
            )
            if not media.resolve().is_relative_to(datasets.resolve()):
                raise ValueError("Raw object escapes the dataset root")
            accounted.add(media.resolve())
            receipt = json_file(path)
            expected_url = str(asset.download_url)
            if meta["download_url"] != expected_url:
                raise ValueError("Receipt URL differs from the catalogue")
            meta.update(
                {
                    "languages": list(asset.languages),
                    "bytes": media.stat().st_size,
                    "format": asset.format,
                    "recording_consent": bool(
                        receipt.get("recording_consent_evidence")
                    ),
                    "training_permission": restrictive(
                        meta["training_permission"], asset.training
                    ),
                    "redistribution_permission": restrictive(
                        meta["redistribution_permission"], asset.redistribution
                    ),
                }
            )
            verified[asset.id] = meta
            row = {**meta, "status": "verified"}
        except (OSError, ValueError, KeyError, TypeError, AcquisitionError) as error:
            row["reason"] = str(error)
        raw.append(row)
    untracked = sum(
        path.name != ".gitkeep" and path.resolve() not in accounted
        for path in (datasets / "raw").rglob("*")
        if path.is_file()
    )
    for asset_dir in sorted((datasets / "processed" / "acquisition").glob("*")):
        if not asset_dir.is_dir():
            continue
        for version in sorted(asset_dir.iterdir()):
            if not version.is_dir():
                continue
            counts = Counter()
            tree = hashlib.sha256()
            for member in sorted(version.rglob("*")):
                if member.is_symlink():
                    counts["unsafe_members"] += 1
                    continue
                if member.is_file() and member.resolve().is_relative_to(
                    version.resolve()
                ):
                    counts["files"] += 1
                    counts["bytes"] += member.stat().st_size
                    tree.update(
                        digest(
                            [member.relative_to(version).as_posix(), file_hash(member)]
                        ).encode()
                    )
            parent = verified.get(asset_dir.name, {})
            extracts.append(
                {
                    "asset_id": asset_dir.name,
                    "parent_sha256": version.name,
                    "tree_sha256": tree.hexdigest(),
                    **counts,
                    "status": "inventory_only"
                    if version.name == parent.get("input_sha256")
                    and not counts["unsafe_members"]
                    else "source_or_member_invalid",
                }
            )
    return verified, {
        "receipts": raw,
        "unreceipted_raw_files": untracked,
        "extractions": extracts,
    }


def restrictive(a, b):
    choice = {"prohibited": 0, "review-required": 1, "allowed": 2}
    if a not in choice or b not in choice:
        raise ValueError("Unknown licence permission")
    return min((a, b), key=choice.__getitem__)


def source(raw, language, locator=None):
    return {
        "asset_id": raw["asset_id"],
        "sha256": raw["input_sha256"],
        "locator": str(
            locator
            or raw.get("locator")
            or raw.get("row")
            or raw.get("page")
            or "asset"
        ),
        "language": language,
    }


def vote(reviewer, role, evidence, record, decision="approve", signature=None):
    return {
        "reviewer": reviewer,
        "role": role,
        "reference": evidence,
        "decision": decision,
        "annotation_sha256": signature
        or digest(
            [
                normalize(record.get("text", "")),
                normalize(record.get("translation", "")),
            ]
        ),
    }


def base(id_, language, script, modality, origin, original="", text=None, **kwargs):
    return {
        "id": id_,
        "language": language,
        "script": script,
        "modality": modality,
        "origin": origin,
        "text": original if text is None else text,
        "original_text": original,
        **kwargs,
    }


def corpus(raw):
    return base(
        raw["record_id"],
        raw["language"],
        raw["script"],
        "monolingual",
        raw["origin"],
        raw["original_text"],
        raw["normalized_text"],
        sources=[source(raw, raw["language"])],
        language_evidence=raw["language_evidence"],
        state=raw["review_status"],
        unit=raw["unit"],
    )


def parallel(raw, histories, glossary=False):
    left = raw["source_language"]
    right = raw["target_language"]
    prov = raw["provenance"]
    id_ = raw["term_id" if glossary else "pair_id"]
    # Terminology rows are audited separately and never counted as sentence pairs or pronunciation.
    record = base(
        id_,
        left,
        "Lepc" if left == "lep" else "Tibt",
        "parallel",
        "authentic",
        raw["source_term" if glossary else "source_text"],
        raw["source_nfc"],
        translation=raw["target_nfc"],
        original_translation=raw["target_term" if glossary else "target_text"],
        target_language=right,
        state=raw["review_status"],
        unit="glossary" if glossary else "sentence",
        sources=[source(prov["source"], left), source(prov["target"], right)],
        language_evidence=raw["language_evidence"],
    )
    if not prov.get("attestation") and not prov.get("document_match"):
        record["issues"] = ["translation_attestation_missing"]
    if not glossary:
        checks = raw.get("checks", {})
        flags = []
        if checks.get("number_status") == "mismatch":
            flags.append("translation_number_mismatch")
        if checks.get("length_outlier"):
            flags.append("translation_length_outlier")
        if raw.get("alignment", {}).get("ambiguous") is True:
            flags.append("translation_alignment_ambiguous")
        if flags:
            record.setdefault("issues", []).extend(flags)
    record["votes"] = [
        vote(
            item["reviewer"],
            "expert" if item["to_state"] == "expert_validated" else "reviewer",
            item["evidence"],
            record,
            "reject" if item["to_state"] == "rejected" else "approve",
        )
        for item in histories
    ]
    return record


def speech(raw, purpose):
    language = raw["language"]
    issues = []
    quality = raw["quality"]
    if (
        quality["clipped_sample_fraction"] > 0.001
        or quality["silence_fraction"] > 0.65
        or quality["vad_voiced_fraction"] < 0.25
        or raw["kind"] == "song"
    ):
        issues.append("source_audio_quality_or_genre")
    if raw["end_ms"] - raw["start_ms"] != raw["duration_ms"]:
        issues.append("invalid_audio_interval")
    record = base(
        raw["segment_id"],
        language,
        "Lepc" if language == "lep" else "Tibt",
        purpose,
        "authentic",
        raw.get("transcript_original", ""),
        raw.get("transcript_nfc", ""),
        media=raw["audio"],
        duration_ms=raw["duration_ms"],
        pcm_sha256=quality["pcm_sha256"],
        groups={"speaker": [raw["speaker_id"]], "session": [raw["session_id"]]},
        sources=[source(raw, language, raw.get("recording_id"))],
        consent_reference=raw.get("consent_reference"),
        synthesis_reference=raw.get("synthesis_evidence"),
        language_evidence=raw["language_evidence"],
        state=raw["transcript_state"],
        issues=issues,
        unit=raw["kind"],
    )
    if raw["transcript_state"] == "reviewed":
        record["votes"] = [
            vote(
                raw["transcript_reviewer"],
                "reviewer",
                raw["transcript_review_evidence"],
                record,
            )
        ]
    return record


def synthetic(raw, font_pins):
    fixture = raw.get("role") == "engineering_fixture"
    font = raw["font"]
    return base(
        digest([raw["input_sha256"], raw["locator"], raw["seed"], raw["image_sha256"]]),
        raw["language"],
        raw["script"],
        "ocr_synthetic",
        "engineering_fixture" if fixture else "synthetic",
        raw["original_text"],
        raw["label"],
        media=raw["image"],
        media_sha256=raw["image_sha256"],
        sources=[source(raw, raw["language"])] if not fixture else [],
        font_licence=font["font_licence"],
        font_sha256=font["font_sha256"],
        font_licence_url=font["font_licence_url"],
        unit=raw["kind"],
        language_evidence=raw.get("review_reference"),
        state=raw["render_review"],
        issues=[]
        if (font["font_sha256"], font["font_licence_url"]) in font_pins
        and font["font_licence"] == "OFL-1.1"
        else ["font_pin_or_licence_unverified"],
    )


def real(raw):
    language = raw["language"]
    return base(
        digest([raw["image_sha256"], raw["region"], raw["bbox"]]),
        language,
        raw["script"],
        "ocr_real",
        "authentic",
        raw["original_text"],
        raw["label"],
        media=raw["image"],
        media_sha256=raw["image_sha256"],
        sources=[source(raw["provenance"], language, f"page:{raw['page']}")],
        state=raw["review_status"],
        page=raw["page"],
        region=raw["bbox"],
        language_evidence=raw.get("review_reference"),
        unit=raw["kind"],
    )


def parquet_check(jsonl, parquet):
    if not parquet.is_file():
        return "missing_parquet"
    table = pq.ParquetFile(parquet)
    if any(
        table.metadata.row_group(i).total_byte_size > 64 * MAX_ROW
        for i in range(table.num_row_groups)
    ):
        return "parquet_row_group_exceeds_limit"
    other = (
        row for batch in table.iter_batches(batch_size=128) for row in batch.to_pylist()
    )
    return (
        "matched"
        if all(a == b for a, b in itertools.zip_longest(lines(jsonl), other))
        else "parquet_jsonl_mismatch"
    )


PHASE05_STATES = ("machine_aligned", "human_reviewed", "expert_validated", "rejected")


def phase_inputs(roots, font_manifest):
    pin_data = json_file(font_manifest)
    pins = {
        (v["sha256"], pin_data[str(Path(k).with_name("OFL.txt").as_posix())]["url"])
        for k, v in pin_data.items()
        if k.endswith(".ttf")
    }
    directories = {root.resolve() for root in roots}
    for root in roots:
        directories.update(
            path.parent.resolve()
            for name in (
                "report.json",
                "manifest.jsonl",
                "glossary.jsonl",
                "asr.jsonl",
                "lep.jsonl",
            )
            for path in root.rglob(name)
            if path.parent.resolve().is_relative_to(root.resolve())
        )
    for directory in sorted(directories):
        if (directory / "lep.jsonl").is_file() and (directory / "sip.jsonl").is_file():
            for lang in ("lep", "sip"):
                yield directory / f"{lang}.jsonl", corpus, "monolingual"
        if (directory / "glossary.jsonl").is_file():
            for pair in sorted(directory.glob("???-*")):
                for state in PHASE05_STATES:
                    if (pair / f"{state}.jsonl").is_file():
                        yield pair / f"{state}.jsonl", parallel, "parallel"
            yield directory / "glossary.jsonl", parallel, "glossary"
        if (directory / "asr.jsonl").is_file():
            for name in ("asr", "tts", "unlabelled"):
                if (directory / f"{name}.jsonl").is_file():
                    yield directory / f"{name}.jsonl", speech, name
        manifest = directory / "manifest.jsonl"
        if manifest.is_file() and (
            (directory / "report.json").is_file() or (directory / "page.png").is_file()
        ):
            yield (
                manifest,
                (
                    partial(synthetic, font_pins=pins)
                    if (directory / "report.json").is_file()
                    else real
                ),
                "ocr",
            )


def community_rows(path):
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    with closing(db):
        db.execute("BEGIN")
        query = """SELECT c.*,s.id AS consent_id,s.training,s.policy,s.accepted FROM contributions c
                   LEFT JOIN consents s ON c.id=s.contribution AND c.version=s.version ORDER BY c.id"""
        for row in db.execute(query):
            if row["status"] == "withdrawn":
                yield row, None
                continue
            content = json.loads(row["content"])
            annotation = json.loads(row["final"] or "null") or {}
            media = json.loads(row["media"] or "null") or {}
            modality = {
                "audio": "asr" if annotation.get("text") else "unlabelled",
                "document": "ocr_real",
                "pronunciation": "pronunciation",
                "text": "monolingual",
                "translation": "parallel",
            }[row["kind"]]
            options = {
                "groups": {"family": [f"community-account:{row['owner']}"]},
                "media": f"media/{media['file']}" if media else None,
                "media_sha256": media.get("sha256"),
                "duration_ms": round(media.get("seconds", 0) * 1000),
                "consent_reference": row["consent_id"],
                "language_evidence": f"community:{row['id']}:{row['version']}",
                "community_id": row["id"],
                "community_revision": row["version"],
                "state": row["status"],
                "target_language": content.get("target_language"),
                "translation": annotation.get("translation") or content["translation"],
                "original_translation": content["translation"],
                "unit": "contributed_block"
                if modality == "monolingual"
                else row["kind"],
            }
            pages = annotation.get("pages", [])
            reviews = db.execute(
                """SELECT v.*,a.role FROM votes v JOIN accounts a ON a.id=v.reviewer
                   WHERE v.contribution=? AND v.version=? ORDER BY v.recorded""",
                (row["id"], row["version"]),
            ).fetchall()
            for page, text in (
                enumerate(pages, 1)
                if pages
                else [(None, annotation.get("text", content["text"]))]
            ):
                element = dict(options)
                if page:
                    element.update(
                        page=page,
                        unit="page",
                        groups={
                            **options["groups"],
                            "document": [f"community-document:{row['id']}"],
                        },
                    )
                candidate = base(
                    f"{row['id']}:page:{page}" if page else row["id"],
                    row["language"],
                    "Lepc" if row["language"] == "lep" else "Tibt",
                    modality,
                    "authentic",
                    content["text"],
                    text,
                    **element,
                )
                for review in reviews:
                    item = json.loads(review["annotation"])
                    values = item.get("pages", [])
                    reviewed_text = (
                        values[page - 1]
                        if page and page <= len(values)
                        else item.get("text", "")
                    )
                    candidate.setdefault("votes", []).append(
                        vote(
                            review["reviewer"],
                            review["role"],
                            f"community-vote:{review['recorded']}",
                            candidate,
                            review["decision"],
                            digest(
                                [
                                    normalize(reviewed_text),
                                    normalize(item.get("translation", "")),
                                ]
                            ),
                        )
                    )
                yield row, candidate
