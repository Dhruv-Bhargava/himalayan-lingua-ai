"""Generate local synthetic OCR candidates from reviewed source spans or QA fixtures."""

import hashlib
import itertools
import json
import sqlite3
from contextlib import closing

from lingua_core import graphemes, script_counts
from pydantic import BaseModel, ConfigDict, Field, model_validator

from lingua_data.corpus.extract import bounded_lines, extract
from lingua_data.corpus.pipeline import SUPPORTED
from lingua_data.corpus.quality import encoding_flags, letters_by_script, normalize
from lingua_data.parallel.export import new_output, write_line

from .rendering import ContactSheet, encode, image_digest, make_image, sample_seed

VERSION = "phase07-v1"
SCRIPTS = {"lep": "Lepc", "sip": "Tibt", "bod": "Tibt", "dzo": "Tibt"}
FONT_NAMES = {
    "Lepc": "fonts/lepcha/NotoSansLepcha-Regular.ttf",
    "Tibt": "fonts/tibetan/NotoSerifTibetan.ttf",
}


class LabelReview(BaseModel):
    model_config = ConfigDict(extra="forbid")
    locator: str = Field(min_length=1, max_length=240)
    kind: str = Field(pattern=r"^(word|line)$")
    original_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    review_reference: str = Field(min_length=1, max_length=512, pattern=r"\S")
    start: int | None = Field(default=None, ge=0)
    end: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def range_is_complete(self):
        if (self.start is None) != (self.end is None) or (
            self.start is not None and self.start >= self.end
        ):
            raise ValueError(
                "Provide either an ordered start/end span or the complete piece"
            )
        return self


def checksum_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def fonts_for(qa, pins):
    fonts = {}
    for script, relative in FONT_NAMES.items():
        path = qa / relative
        notice = path.with_name("OFL.txt")
        for actual, key in (
            (path, relative),
            (notice, str(notice.relative_to(qa).as_posix())),
        ):
            evidence = pins[key]
            if (
                actual.stat().st_size != evidence["bytes"]
                or image_digest(actual) != evidence["sha256"]
            ):
                raise ValueError(
                    f"Font or its licence differs from the pinned asset: {key}"
                )
        fonts[script] = {
            "path": path,
            "script": script,
            "font_sha256": pins[relative]["sha256"],
            "font_url": pins[relative]["url"],
            "font_licence": "OFL-1.1",
            "font_licence_url": pins[notice.relative_to(qa).as_posix()]["url"],
        }
    return fonts


def label_text(text, script, kind):
    normalized = normalize(text.strip())
    if (
        not normalized
        or len(normalized) > 256
        or any(char in normalized for char in "\r\n\t")
        or encoding_flags(normalized)
        or set(letters_by_script(normalized)) != {script}
        or script_counts(normalized).keys() - {"Zinh", "Zyyy", script}
        or (kind == "word" and any(ch.isspace() for ch in normalized))
    ):
        raise ValueError("Label is not a bounded single-script word-sized span or line")
    return normalized


def fixture_labels(fixtures):
    with fixtures.open("rb") as stream:
        for line in bounded_lines(stream):
            record = json.loads(line)
            script_set = set(letters_by_script(record["text"]))
            if record.get("language") is not None or len(script_set) != 1:
                continue
            script = next(iter(script_set))
            for kind, text in (
                ("word", next(graphemes(record["text"]))),
                ("line", record["text"]),
            ):
                yield {
                    "original_text": text,
                    "kind": kind,
                    "script": script,
                    "language": None,
                    "role": "engineering_fixture",
                    "locator": record["source_id"],
                    "input_sha256": image_digest(fixtures),
                    "label_review": "fixture_only",
                }


def approved_labels(asset, path, meta, reviews_path, language, db, errors):
    if asset.format not in SUPPORTED:
        raise ValueError("Approved OCR text requires an extractable text asset")
    db.execute(
        "CREATE TABLE selections (locator TEXT, payload TEXT, UNIQUE(locator,payload))"
    )
    with reviews_path.open("rb") as stream:
        for line in bounded_lines(stream):
            if line.strip():
                row = LabelReview.model_validate_json(line)
                db.execute(
                    "INSERT OR IGNORE INTO selections VALUES (?, ?)",
                    (row.locator, row.model_dump_json()),
                )
    for piece in extract(path, asset.format):
        selected = db.execute(
            "SELECT payload FROM selections WHERE locator=? ORDER BY payload",
            (piece.locator,),
        )
        for (payload,) in selected:
            row = LabelReview.model_validate_json(payload)
            if piece.flags or (
                piece.language_label
                and piece.language_label.lower().replace("_", "-").split("-")[0]
                != language
            ):
                errors["source_flags_or_language_conflict"] += 1
                continue
            if row.start is not None:
                boundaries = {0}
                offset = 0
                for cluster in graphemes(piece.text):
                    offset += len(cluster)
                    boundaries.add(offset)
                if row.start not in boundaries or row.end not in boundaries:
                    errors["invalid_grapheme_span"] += 1
                    continue
            original = piece.text[row.start : row.end]
            if checksum_text(original) != row.original_sha256:
                errors["reviewed_text_hash_differs"] += 1
                continue
            yield {
                **meta,
                "original_text": original,
                "kind": row.kind,
                "script": SCRIPTS[language],
                "language": language,
                "role": "script_transfer"
                if language in {"bod", "dzo"}
                else "native_candidate",
                "locator": piece.locator,
                "page": piece.page,
                "span": [row.start, row.end],
                "label_review": "human_confirmed_source_span",
                "review_reference": row.review_reference,
            }


def generate(output, options, fonts, labels_for, fingerprint, errors):
    contact = ContactSheet()
    used = count = 0
    by_kind = {}
    by_script = {}
    with new_output(output) as directory:
        (directory / "images").mkdir()
        with (
            closing(sqlite3.connect(directory.parent / "labels.sqlite")) as db,
            (directory / "manifest.jsonl").open("w", encoding="utf-8") as manifest,
        ):
            for label, variation in labels_for(db):
                if count >= options.count:
                    break
                key = checksum_text(
                    json.dumps(
                        [
                            label["input_sha256"],
                            label["locator"],
                            label["kind"],
                            label["original_text"],
                            label.get("span"),
                        ],
                        ensure_ascii=False,
                    )
                )
                seed = sample_seed(options.seed, key, variation)
                font = fonts[label["script"]]
                try:
                    normalized = label_text(
                        label["original_text"], label["script"], label["kind"]
                    )
                    image, metrics, effects, suffix = make_image(
                        normalized, font, seed, variation == 0, options.max_pixels
                    )
                except ValueError:
                    errors["label_or_render_failed"] += 1
                    continue
                content = encode(image, suffix, effects)
                if used + len(content) > options.max_mib * 1024 * 1024:
                    errors["image_storage_budget_reached"] += 1
                    break
                filename = f"images/{count + 1:06d}.{suffix}"
                (directory / filename).write_bytes(content)
                used += len(content)
                count += 1
                by_kind[label["kind"]] = by_kind.get(label["kind"], 0) + 1
                by_script[label["script"]] = by_script.get(label["script"], 0) + 1
                write_line(
                    manifest,
                    {
                        **label,
                        "image": filename,
                        "image_sha256": hashlib.sha256(content).hexdigest(),
                        "label": normalized,
                        "seed": seed,
                        "variant": variation,
                        "augmentation": effects,
                        "dimensions": list(image.size),
                        "font_metrics": metrics,
                        "font": {
                            name: value
                            for name, value in font.items()
                            if name != "path"
                        },
                        "origin": "synthetic",
                        "split": "synthetic_pilot"
                        if options.count <= 500
                        else "synthetic_review",
                        "render_review": "pending",
                        "training_eligible": False,
                    },
                )
                contact.add(
                    image,
                    f"{count:04d} {label['script']} {label['kind']} {effects['preset']}",
                )
        contact.save(directory / "contact.png")
        report = {
            "schema_version": 1,
            "processing_version": VERSION,
            "mode": options.mode,
            "profile": fingerprint,
            "requested": options.count,
            "generated": count,
            "image_bytes": used,
            "output_storage_limit_bytes": options.max_mib * 1024 * 1024,
            "by_script": by_script,
            "by_kind": by_kind,
            "issues": dict(errors),
            "training_eligible": 0,
        }
        if options.count > 500:
            report["visual_review_reference"] = options.visual_review_reference
            report["pilot_report_sha256"] = image_digest(options.pilot_report)
        (directory / "report.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        if (
            sum(file.stat().st_size for file in directory.rglob("*") if file.is_file())
            > options.max_mib * 1024 * 1024
        ):
            raise ValueError(
                "Complete image, manifest and QA output exceeds the configured storage cap"
            )
    return report


def fixture_variants(options, fixtures):
    return (
        (label, variation)
        for variation in range(options.variants)
        for label in fixture_labels(fixtures)
    )


def approved_variants(options, asset, path, meta, errors, db):
    for label in approved_labels(
        asset, path, meta, options.reviews, options.language, db, errors
    ):
        yield from zip(
            itertools.repeat(label, options.variants),
            range(options.variants),
            strict=True,
        )
