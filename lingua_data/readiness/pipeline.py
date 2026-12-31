"""Audit available datasets, resolve editions, and build a local release."""

import json
import shutil
import sqlite3
from collections import Counter
from contextlib import closing

from pydantic import ValidationError

from lingua_data.corpus.extract import bounded_lines
from lingua_data.corpus.quality import letters_by_script
from lingua_data.parallel.export import new_output

from . import grouping
from .checks import AUDIO, assess
from .intake import (
    community_rows,
    inventory,
    json_file,
    lines,
    parquet_check,
    phase_inputs,
    read_rows,
)
from .model import SPLITS, Attestation, Candidate, canonical, digest, file_hash
from .release import publish, verify

SCHEMA = """
CREATE TABLE candidates (
 seq INTEGER PRIMARY KEY, binding TEXT UNIQUE NOT NULL, ident TEXT, language TEXT, modality TEXT,
 state TEXT, payload TEXT, base TEXT, evaluation TEXT, component INTEGER,
 exact TEXT, train_ok INTEGER, eval_ok INTEGER, duplicate INTEGER DEFAULT 0,
 tier TEXT, agreement TEXT, licence INTEGER, measure TEXT, duration INTEGER, speaker TEXT,
 text_present INTEGER, unit TEXT, origin TEXT, media_valid INTEGER
);
CREATE INDEX candidate_id ON candidates(language, modality, ident);
CREATE INDEX candidate_exact ON candidates(exact);
CREATE TABLE history(run TEXT, id TEXT, payload TEXT);
CREATE INDEX history_item ON history(run,id);
CREATE TABLE attestations(binding TEXT PRIMARY KEY, payload TEXT NOT NULL, used INTEGER DEFAULT 0);
"""


def write_jsonl(stream, value):
    stream.write(canonical(value) + "\n")


def load_attestations(db, path):
    if path:
        with path.open("rb") as stream:
            for line in bounded_lines(stream, 1024 * 1024):
                if line.strip():
                    item = Attestation.model_validate_json(line)
                    db.execute(
                        "INSERT INTO attestations(binding,payload) VALUES(?,?)",
                        (item.binding, item.model_dump_json()),
                    )


def media_verified(record, flags, features):
    return bool(
        record.media
        and features.get("media_sha256")
        and not any(
            issue.startswith(
                (
                    "media_",
                    "audio_",
                    "image_",
                    "decoded_pcm",
                    "invalid_ocr_region",
                    "low_image_",
                )
            )
            for issue in flags
        )
    )


def stage(db, record, parent, verified, observations, community=None):
    prior = db.execute(
        "SELECT seq,state,tier,train_ok,eval_ok,media_valid FROM candidates WHERE binding=?",
        (record.binding,),
    ).fetchone()
    # Always honor an explicit rejection from a review snapshot.
    if prior and prior["state"] in {"rejected", "withdrawn"}:
        return "repeated_snapshot_row"
    ledger = db.execute(
        "SELECT payload FROM attestations WHERE binding=?", (record.binding,)
    ).fetchone()
    attestation = Attestation.model_validate_json(ledger[0]) if ledger else None
    if attestation:
        db.execute("UPDATE attestations SET used=1 WHERE binding=?", (record.binding,))
    result = assess(record, parent, verified, attestation, community)
    flags = result["flags"]
    features = result["features"]
    original_flags = set(flags)
    if record.origin in {"synthetic", "machine-derived"}:
        original_flags.add("authentic_evaluation_required")
    eval_ok = (
        result["tier"] == "Gold"
        and result["evaluation_reference"]
        and result["authority"]
        and not (original_flags - {"licence_training_permission_missing"})
    )
    train_ok = not flags and result["licence_eligible"]
    if (
        record.modality == "ocr_real"
        and record.region is None
        and record.unit != "page"
    ):
        flags.append("ocr_page_or_region_required")
        train_ok = eval_ok = False
    flags[:] = sorted(set(flags))
    good_media = media_verified(record, flags, features)
    if record.media:
        observations[
            "media_checks_passed" if good_media else "media_checks_failed"
        ] += 1
    if prior and record.state not in {"rejected", "withdrawn"}:
        rank = {"Bronze": 0, "Silver": 1, "Gold": 2}
        current_score = (
            bool(eval_ok),
            bool(train_ok),
            good_media,
            rank[result["tier"]],
        )
        prior_score = (
            prior["eval_ok"],
            prior["train_ok"],
            prior["media_valid"],
            rank[prior["tier"]],
        )
        if current_score <= prior_score:
            return "repeated_snapshot_row"
    # A rejected stable record is subsequently excluded across alternate content bindings.
    if prior:
        db.execute("DELETE FROM candidates WHERE seq=?", (prior["seq"],))
    measure = (
        (record.pcm_sha256 or features.get("audio_pcm"))
        if record.modality in AUDIO
        else None
    )
    if measure is None:
        measure = features.get("media_sha256") or result["record_key"]
    result["groups"] = {k: sorted(v) for k, v in result["groups"].items()}
    db.execute(
        """INSERT INTO candidates(binding,ident,language,modality,state,payload,base,evaluation,exact,train_ok,eval_ok,
                                   tier,agreement,licence,measure,duration,speaker,text_present,unit,origin,media_valid)
           VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            record.binding,
            record.id,
            record.language,
            record.modality,
            record.state,
            record.model_dump_json(),
            str(parent),
            canonical(result),
            result["record_key"],
            bool(train_ok),
            bool(eval_ok),
            result["tier"],
            result["agreement"],
            result["licence_eligible"],
            measure,
            features.get("duration_ms", 0) if good_media else 0,
            min(result["groups"].get("speaker", []), default=None),
            bool(record.text.strip()),
            record.unit,
            record.origin,
            good_media,
        ),
    )
    return "candidate"


def capture_history(db, directory):
    run = str(directory)
    path = directory / "review-history.jsonl"
    if path.is_file():
        db.executemany(
            "INSERT INTO history VALUES(?,?,?)",
            ((run, raw["object_id"], canonical(raw)) for raw in lines(path)),
        )


def ingest_phases(db, settings, verified, issues):
    outputs = []
    history = set()
    for path, adapter, kind in phase_inputs(settings.inputs, settings.font_manifest):
        findings = Counter()
        quality = None
        if kind == "monolingual":
            try:
                quality = parquet_check(path, path.with_suffix(".parquet"))
            except (OSError, ValueError):
                quality = "parquet_check_failed"
        run = path.parent if kind == "glossary" else path.parent.parent
        if kind in {"parallel", "glossary"} and run not in history:
            capture_history(db, run)
            history.add(run)
        for _, row in read_rows(path, issues=findings):
            findings["rows"] += 1
            try:
                if kind in {"parallel", "glossary"}:
                    id_ = row.get("term_id" if kind == "glossary" else "pair_id")
                    votes = [
                        json.loads(found[0])
                        for found in db.execute(
                            "SELECT payload FROM history WHERE run=? AND id=? LIMIT 16",
                            (str(run), id_),
                        )
                    ]
                    payload = adapter(row, votes, kind == "glossary")
                else:
                    payload = (
                        adapter(row)
                        if kind in {"monolingual", "ocr"}
                        else adapter(row, kind)
                    )
                if quality not in {None, "matched"}:
                    payload.setdefault("issues", []).append(quality)
                record = Candidate.model_validate(payload)
                findings[stage(db, record, path.parent, verified, findings)] += 1
            except (ValidationError, KeyError, TypeError, ValueError):
                findings["schema_invalid"] += 1
        issues.update(
            {
                key: value
                for key, value in findings.items()
                if key
                in {
                    "schema_invalid",
                    "invalid_json_row",
                    "row_size_limit",
                }
            }
        )
        outputs.append(
            {
                "file": label(settings.workspace, path),
                "kind": kind,
                "sha256": file_hash(path),
                "consistency": quality,
                **findings,
            }
        )
    for path in settings.records:
        findings = Counter()
        for _, payload in read_rows(path, issues=findings):
            findings["rows"] += 1
            try:
                record = Candidate.model_validate(payload)
                findings[stage(db, record, path.parent, verified, findings)] += 1
            except (ValidationError, KeyError, TypeError, ValueError):
                findings["schema_invalid"] += 1
        outputs.append(
            {
                "file": label(settings.workspace, path),
                "kind": "canonical",
                "sha256": file_hash(path),
                **findings,
            }
        )
        issues.update(
            {
                key: value
                for key, value in findings.items()
                if key
                in {
                    "schema_invalid",
                    "invalid_json_row",
                    "row_size_limit",
                }
            }
        )
    return outputs


def label(workspace, path):
    path = path.resolve()
    return (
        path.relative_to(workspace).as_posix()
        if path.is_relative_to(workspace)
        else path.name
    )


def ingest_community(db, settings, verified, issues):
    if not settings.community.is_file():
        return {"status": "no_production_database", "records": 0}
    findings = Counter()
    last_id = None
    for row, payload in community_rows(settings.community):
        if row["id"] != last_id:
            findings["records"] += 1
            findings[row["status"]] += 1
            last_id = row["id"]
        if payload:
            try:
                stage(
                    db,
                    Candidate.model_validate(payload),
                    settings.community.parent,
                    verified,
                    findings,
                    row,
                )
            except (ValidationError, KeyError, TypeError, ValueError):
                issues["community_schema_invalid"] += 1
        else:
            db.execute(
                """UPDATE candidates SET state='withdrawn',train_ok=0,eval_ok=0
                   WHERE json_extract(payload,'$.community_id')=?""",
                (row["id"],),
            )
    return {"status": "audited_live_database", **findings}


def diagnostics(settings, inventory_report):
    results, auxiliary, reports = [], [], []
    for rec in inventory_report["receipts"]:
        if rec["status"] == "verified" and rec["format"] == "txt":
            matches = list(
                (
                    settings.datasets / "raw" / rec["asset_id"] / rec["input_sha256"]
                ).iterdir()
            )
            path = next(
                (
                    p
                    for p in matches
                    if p.is_file() and file_hash(p) == rec["input_sha256"]
                ),
                None,
            )
            if path is None:
                continue
            scripts, count = Counter(), 0
            try:
                with path.open("rb") as stream:
                    for line in bounded_lines(stream):
                        count += 1
                        scripts.update(letters_by_script(line.decode("utf-8")))
                results.append(
                    {
                        "asset_id": rec["asset_id"],
                        "lines": count,
                        "letters_by_script": dict(scripts),
                    }
                )
            except (UnicodeError, ValueError):
                results.append(
                    {"asset_id": rec["asset_id"], "status": "text_diagnostic_failed"}
                )
    for root in settings.inputs:
        for path in sorted(root.rglob("report.json")):
            if not path.parent.resolve().is_relative_to(root.resolve()):
                continue
            try:
                data = json_file(path)
                if (
                    data.get("processing_version") == "phase07-v1"
                    or data.get("asset") == "bhartiocr-lep-pilot"
                    or "paired_members" in data
                ):
                    fields = (
                        "mode",
                        "status",
                        "candidate_keys",
                        "paired_members",
                        "generated",
                        "training_eligible",
                        "reason",
                    )
                    reports.append(
                        {
                            "file": label(settings.workspace, path),
                            **{k: data[k] for k in fields if k in data},
                        }
                    )
            except (OSError, ValueError, AttributeError):
                reports.append(
                    {
                        "file": label(settings.workspace, path),
                        "status": "invalid_report",
                    }
                )
        for path in sorted(root.rglob("*.jsonl")):
            if not path.parent.resolve().is_relative_to(root.resolve()):
                continue
            if (
                path.name
                in {
                    "review.jsonl",
                    "review-history.jsonl",
                    "review-issues.jsonl",
                    "training_candidates.jsonl",
                    "samples.jsonl",
                    "assets.jsonl",
                }
                or path.name.endswith(".vocab.jsonl")
                or path.name.startswith("community-")
            ):
                findings = Counter()
                count = sum(1 for _ in read_rows(path, issues=findings))
                auxiliary.append(
                    {
                        "file": label(settings.workspace, path),
                        "rows": count,
                        "sha256": file_hash(path),
                        "status": "auxiliary_not_reingested",
                        **findings,
                    }
                )
    return {
        "raw_text_checks": results,
        "auxiliary_manifests": auxiliary,
        "ocr_producer_reports": reports,
    }


def finalize(db, settings):
    # A rejection or withdrawal wins even when another snapshot carried different labels.
    db.execute(
        """UPDATE candidates AS c SET train_ok=0,eval_ok=0, state='blocked_by_review'
           WHERE c.state NOT IN ('rejected','withdrawn') AND EXISTS
           (SELECT 1 FROM candidates bad WHERE c.language IS bad.language AND c.modality=bad.modality
            AND c.ident=bad.ident AND bad.state IN ('rejected','withdrawn'))"""
    )
    db.execute(
        """WITH conflicts AS (
             SELECT language,modality,ident FROM candidates WHERE train_ok OR eval_ok
             GROUP BY language,modality,ident HAVING count(DISTINCT exact)>1
           )
           UPDATE candidates AS c SET train_ok=0,eval_ok=0,state='source_annotation_conflict'
           WHERE EXISTS (SELECT 1 FROM conflicts x
             WHERE x.language IS c.language AND x.modality=c.modality AND x.ident=c.ident)"""
    )
    counts = Counter()
    for row in db.execute(
        "SELECT seq,payload,evaluation FROM candidates WHERE origin!='engineering_fixture' ORDER BY binding"
    ):
        grouping.add(
            db,
            row["seq"],
            Candidate.model_validate_json(row["payload"]),
            json.loads(row["evaluation"]),
            counts,
        )
    if settings.previous:
        verify(settings.previous)
        older = settings.previous / "data" / "local"
        for item in lines(older / "assignments.jsonl"):
            db.execute("INSERT INTO previous VALUES(?,?)", (item["key"], item["split"]))
        for node, item in enumerate(lines(older / "near-fingerprints.jsonl"), 1):
            if item["split"] not in SPLITS:
                raise ValueError("Previous release contains an invalid split")
            attestation = db.execute(
                "SELECT payload FROM attestations WHERE binding=?", (item["binding"],)
            ).fetchone()
            if attestation and json.loads(attestation[0])["withdrawn"]:
                continue
            db.execute("INSERT INTO nodes VALUES(?,?,1)", (-node, -node))
            db.execute("INSERT INTO anchors VALUES(?,?)", (-node, item["split"]))
            db.execute(
                "INSERT INTO previous_features VALUES(?,?)",
                (digest(item), canonical(item)),
            )
            grouping.connect_feature(db, -node, item["kind"], item["value"], counts)
    grouping.assign(db)
    return dict(counts), grouping.assign_splits(db, settings.seed)


def build(settings):
    settings.output.parent.mkdir(parents=True, exist_ok=True)
    if (
        shutil.disk_usage(settings.output.parent).free
        < (settings.max_mib + settings.index_mib + 128) * 1024 * 1024
    ):
        raise ValueError(
            "Insufficient free space for the release, SQLite index and reserve"
        )
    verified, report = inventory(
        settings.datasets, settings.catalogue, settings.registry
    )
    with (
        new_output(settings.output) as stage_dir,
        closing(sqlite3.connect(stage_dir.parent / "readiness.sqlite3")) as db,
    ):
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA cache_size=-8192")
        db.execute("PRAGMA temp_store=FILE")
        page_size = db.execute("PRAGMA page_size").fetchone()[0]
        db.execute(
            f"PRAGMA max_page_count={settings.index_mib * 1024 * 1024 // page_size}"
        )
        db.executescript(SCHEMA)
        grouping.init(db)
        load_attestations(db, settings.reviews)
        issues = Counter()
        report["primary_manifests"] = ingest_phases(db, settings, verified, issues)
        report["community"] = ingest_community(db, settings, verified, issues)
        report.update(diagnostics(settings, report))
        report["schema_issues"] = dict(issues)
        report["unmatched_attestations"] = db.execute(
            "SELECT count(*) FROM attestations WHERE NOT used"
        ).fetchone()[0]
        report["near_duplicate_joins"], report["group_components"] = finalize(
            db, settings
        )
        return publish(db, stage_dir, settings, report)
