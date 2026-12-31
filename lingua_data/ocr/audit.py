"""Inspect WebDataset image-label pairs without extracting the archive."""

import io
import json
import sqlite3
import tarfile
from collections import Counter
from contextlib import closing
from pathlib import PurePosixPath

from PIL import Image

from lingua_data.acquisition.archives import BoundedTarInfo, allowed_path
from lingua_data.parallel.export import new_output, write_line

from .generate import checksum_text, label_text
from .rendering import ContactSheet

MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_LABEL_BYTES = 256 * 1024
MAX_IMAGE_PIXELS = 4_000_000


def webp(payload):
    with Image.open(io.BytesIO(payload)) as image:
        if (
            image.format != "WEBP"
            or image.width * image.height > MAX_IMAGE_PIXELS
            or image.n_frames != 1
        ):
            raise ValueError("Expected a bounded still WebP image")
        return image.convert("L")


def bounds_valid(data, dimensions):
    width, height = dimensions
    if (
        not isinstance(data, list)
        or len(data) != 4
        or not all(type(value) in {int, float} for value in data)
    ):
        return False
    x0, y0, x1, y1 = data
    return 0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height


TIERS = {"Tier_1_FullPage", "Tier_2_Paragraph", "Tier_3_Line", "Tier_4_Word"}


def metadata_flags(data, dimensions, key):
    if not isinstance(data, dict):
        return ["invalid_metadata_object"]
    flags = []
    tier = data.get("tier")
    if not isinstance(tier, str) or tier not in TIERS:
        flags.append("unknown_publisher_tier")
    if data.get("sample_key") != PurePosixPath(key).name:
        flags.append("publisher_key_conflict")
    if not isinstance(data.get("font_name"), str) or not data["font_name"].strip():
        flags.append("missing_publisher_font")
    language = next(
        (
            data[k]
            for k in ("lang", "language_code", "language", "iso_639_3")
            if k in data
        ),
        None,
    )
    if not isinstance(language, str) or language.casefold() not in {"lep", "lepcha"}:
        flags.append("missing_or_conflicting_publisher_language")
    text = next(
        (data[k] for k in ("text", "transcription", "label") if k in data), None
    )
    try:
        if not isinstance(text, str) or len(text) > 32_768:
            raise ValueError("missing label")
        if tier in ("Tier_1_FullPage", "Tier_2_Paragraph"):
            lines = [line for line in text.splitlines() if line.strip()]
            if not lines:
                raise ValueError("missing label")
            for line in lines:
                label_text(line, "Lepc", "line")
        else:
            label_text(text, "Lepc", "word" if tier == "Tier_4_Word" else "line")
    except ValueError:
        flags.append("label_missing_or_needs_review")
    canvas = data.get("canvas_size")
    if canvas != dimensions:
        flags.append("canvas_dimensions_conflict")
    tokens = data.get("tokens")
    if not isinstance(tokens, list) or not tokens:
        flags.append("missing_logical_bounding_boxes")
    elif any(
        not isinstance(item, dict) or not bounds_valid(item.get("bbox"), dimensions)
        for item in tokens
    ):
        flags.append("invalid_logical_bounding_box")
    return flags


def scan(path, db, contact):
    seen = {}
    issues = Counter()
    for member in path:
        if member.isdir():
            allowed_path(member.name, True, seen)
            continue
        if not member.isfile():
            raise ValueError("Unexpected nonregular WebDataset member")
        relative = allowed_path(member.name, False, seen).as_posix()
        suffix = PurePosixPath(relative).suffix.lower()
        if suffix not in {".webp", ".json"}:
            issues["unexpected_file_type"] += 1
            continue
        max_bytes = MAX_IMAGE_BYTES if suffix == ".webp" else MAX_LABEL_BYTES
        if not 0 < member.size <= max_bytes:
            issues["oversized_or_empty_member"] += 1
            continue
        with path.extractfile(member) as stream:
            payload = stream.read(max_bytes + 1)
        if suffix == ".webp":
            try:
                still = webp(payload)
                lo, hi = still.getextrema()
                value = {"dimensions": list(still.size), "low_contrast": hi - lo < 35}
                contact.add(still, PurePosixPath(relative).stem)
            except (OSError, ValueError, Image.DecompressionBombError):
                value = {"image_decoding_failed": True}
        else:
            try:
                value = {"metadata": json.loads(payload)}
            except (ValueError, UnicodeError):
                value = {"metadata_decoding_failed": True}
        cursor = db.execute(
            "INSERT OR IGNORE INTO members VALUES (?, ?, ?)",
            (relative[: -len(suffix)], suffix, json.dumps(value)),
        )
        if not cursor.rowcount:
            issues["duplicate_member"] += 1
    return issues


def inspect_shard(path, meta, output):
    contact = ContactSheet()
    total = checks_passed = pairs = 0
    with new_output(output) as stage:
        with closing(sqlite3.connect(stage.parent / "audit.sqlite")) as db:
            db.execute(
                "CREATE TABLE members (sample TEXT, type TEXT, value TEXT, PRIMARY KEY(sample,type))"
            )
            with tarfile.open(path, "r|", tarinfo=BoundedTarInfo) as archive:
                issues = scan(archive, db, contact)
            rows = db.execute("""
                SELECT sample, max(CASE WHEN type='.webp' THEN value END),
                       max(CASE WHEN type='.json' THEN value END) FROM members GROUP BY sample ORDER BY sample
            """)
            with (stage / "samples.jsonl").open("w", encoding="utf-8") as stream:
                for key, image, label in rows:
                    total += 1
                    flags = []
                    details = {}
                    if image is None or label is None:
                        flags.append("incomplete_webdataset_pair")
                    else:
                        pairs += 1
                        image, label = json.loads(image), json.loads(label)
                        if "dimensions" not in image:
                            flags.append("image_decoding_failed")
                        else:
                            if image["low_contrast"]:
                                flags.append("low_image_contrast")
                            data = label.get("metadata")
                            flags.extend(metadata_flags(data, image["dimensions"], key))
                            details["dimensions"] = image["dimensions"]
                            if isinstance(data, dict):
                                for field in ("tier", "lang", "font_name"):
                                    if isinstance(data.get(field), str):
                                        details[field] = data[field][:128]
                                if isinstance(data.get("text"), str):
                                    try:
                                        details["label_sha256"] = checksum_text(
                                            data["text"]
                                        )
                                    except UnicodeEncodeError:
                                        flags.append("malformed_unicode_label")
                    issues.update(flags)
                    checks_passed += not flags
                    write_line(
                        stream,
                        {
                            "sample": key,
                            **details,
                            "flags": flags,
                            "review_status": "pending",
                            "training_eligible": False,
                        },
                    )
        contact.save(stage / "contact.png")
        report = {
            "source": meta,
            "candidate_keys": total,
            "paired_members": pairs,
            "basic_checks_passed": checks_passed,
            "issue_counts": dict(issues),
            "training_eligible": 0,
            "publisher_training_permission": meta["training_permission"],
            "note": "Native mark correctness, actual glyphs and item rights require manual review.",
        }
        (stage / "report.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
    return report
