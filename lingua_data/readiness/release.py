"""Publish portable local/cloud manifests, cards, and immutable evaluation seals."""

import json
import shutil
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

from lingua_data.corpus.quality import normalize

from .grouping import fingerprints
from .model import (
    LANGUAGES,
    MODALITIES,
    SPLITS,
    VERSION,
    Candidate,
    canonical,
    contained,
    digest,
    file_hash,
)

AUDIO_MODALITIES = ("asr", "tts", "unlabelled", "pronunciation")
# Provisional planning gates. Counts are surviving training rows after validation and deduplication.
# Durations are milliseconds; OCR needs a separately held out real-document benchmark.
GATES = {
    "monolingual": (
        (100, 0, 0),
        (10_000, 0, 0),
        "Train a small character n-gram baseline.",
    ),
    "parallel": (
        (50, 0, 0),
        (5_000, 0, 0),
        "Measure translation-memory retrieval on held-out pairs before adapting ByT5-small.",
    ),
    "asr": (
        (20, 300_000, 2),
        (500, 36_000_000, 10),
        "Run a frozen-encoder CTC smoke test on the smallest stratified subset.",
    ),
    "unlabelled": (
        (20, 600_000, 2),
        (500, 36_000_000, 10),
        "Compare a small domain adaptation subset on a separately reviewed ASR benchmark.",
    ),
    "tts": (
        (30, 600_000, 1),
        (500, 18_000_000, 1),
        "Check a small consented single-voice baseline before any broader synthesis experiment.",
    ),
    "ocr_synthetic": (
        (100, 0, 0),
        (10_000, 0, 0),
        "Compare a CPU OCR recognizer with and without a small synthetic training subset on real pages.",
    ),
    "ocr_real": (
        (20, 0, 0),
        (500, 0, 0),
        "Measure a lightweight OCR baseline on independently held-out real document groups.",
    ),
    "pronunciation": (
        (20, 0, 2),
        (500, 0, 5),
        "Run a held-out pronunciation lookup and recording-coverage baseline.",
    ),
}


def write_json(path, obj):
    path.write_text(canonical(obj) + "\n", encoding="utf-8", newline="\n")


def json_line(stream, row):
    stream.write(canonical(row) + "\n")


def seal(directory, paths):
    return {
        p.relative_to(directory).as_posix(): {
            "sha256": file_hash(p),
            "bytes": p.stat().st_size,
        }
        for p in sorted(paths)
    }


def verify(root):
    root = root.resolve()
    manifest = root / "release.lock.json"
    if not manifest.is_file():
        raise ValueError("Missing release.lock.json")
    lock = json.loads(manifest.read_bytes())
    if lock.get("version") != VERSION or lock.get("content_sha256") != digest(
        lock.get("files")
    ):
        raise ValueError("Unsupported or inconsistent release lock")
    if (root / "data").is_symlink():
        raise ValueError("Release data cannot be a symbolic link")
    data = list((root / "data").rglob("*"))
    if any(path.is_symlink() for path in data):
        raise ValueError("Release contains an unexpected symbolic link")
    actual = seal(root, (path for path in data if path.is_file()))
    if actual != lock["files"]:
        raise ValueError("Release integrity mismatch")
    for scope in ("local", "cloud"):
        folder = root / "data" / scope
        evaluation = json.loads((folder / "evaluation.lock.json").read_bytes())
        expected = seal(
            folder,
            (
                manifest
                for manifest in folder.glob("*/*/*.jsonl")
                if manifest.stem in SPLITS[1:]
            ),
        )
        if evaluation.get("files") != expected or evaluation.get(
            "evaluation_sha256"
        ) != digest(expected):
            raise ValueError("Frozen evaluation integrity mismatch")
    return lock


def choose_duplicates(db):
    # Conflicting transcriptions of the same source clip may share a split but cannot
    # enter a training release until there is a single adjudicated annotation.
    conflicts = db.execute(
        """SELECT DISTINCT c.language,c.modality,c.measure FROM candidates c
           WHERE c.duration>0 AND (c.train_ok OR c.eval_ok)
           GROUP BY c.language,c.modality,c.measure HAVING count(DISTINCT c.exact)>1"""
    )
    count = 0
    for lang, modality, measure in conflicts:
        count += db.execute(
            """UPDATE candidates SET train_ok=0,eval_ok=0,state='conflicting_audio_labels'
               WHERE language=? AND modality=? AND measure=?""",
            (lang, modality, measure),
        ).rowcount
    db.execute("""
        WITH ranked AS (
          SELECT c.seq,row_number() OVER(
            PARTITION BY c.exact ORDER BY
                (coalesce(g.split,'')='train' AND c.train_ok OR g.split IN ('test','validation') AND c.eval_ok) DESC,
                c.licence DESC,(c.tier='Gold') DESC,(c.tier='Silver') DESC,c.binding
            ) AS preference
          FROM candidates c LEFT JOIN components g USING(component)
        )
        UPDATE candidates SET duplicate=1 WHERE seq IN (SELECT seq FROM ranked WHERE preference>1)
    """)
    return {
        "exact_duplicate_records": db.execute(
            "SELECT count(*) FROM candidates WHERE duplicate"
        ).fetchone()[0],
        "conflicting_audio_records": count,
    }


def observed(db):
    result = {}
    for lang in LANGUAGES:
        audio = db.execute(
            """SELECT coalesce(sum(duration),0),coalesce(sum(labelled * duration),0)
               FROM (SELECT max(duration) AS duration,
                     max(text_present AND tier!='Bronze') AS labelled FROM candidates
                     WHERE language=? AND modality IN ('asr','unlabelled','tts','pronunciation')
                     AND media_valid AND state!='withdrawn' GROUP BY measure)""",
            (lang,),
        ).fetchone()
        speakers = db.execute(
            """SELECT count(DISTINCT speaker) FROM candidates WHERE language=? AND duration>0
               AND state!='withdrawn'""",
            (lang,),
        ).fetchone()[0]
        unknown = db.execute(
            """SELECT count(DISTINCT measure) FROM candidates WHERE language=? AND duration>0
               AND speaker IS NULL AND state!='withdrawn'""",
            (lang,),
        ).fetchone()[0]
        result[lang] = {
            "audio_hours": round(audio[0] / 3_600_000, 6),
            "reviewed_transcribed_hours": round(audio[1] / 3_600_000, 6),
            "unique_identified_speakers": speakers,
            "clips_without_speaker_evidence": unknown,
            "modality": {},
        }
        for modality in MODALITIES:
            condition = {
                "monolingual": "AND unit='sentence'",
                "parallel": "AND unit IS NOT 'glossary'",
                "ocr_synthetic": "AND media_valid",
                "ocr_real": "AND text_present",
                "pronunciation": "AND text_present AND media_valid",
            }.get(modality, "")
            subset = f"""FROM candidates WHERE language=? AND modality=? AND NOT duplicate
                        AND state!='withdrawn' {condition}"""
            summary = db.execute(
                f"SELECT count(*),coalesce(sum(licence),0),coalesce(sum(train_ok),0) {subset}",
                (lang, modality),
            ).fetchone()
            tiers = dict(
                db.execute(
                    f"SELECT tier,count(*) {subset} GROUP BY tier", (lang, modality)
                )
            )
            agreements = dict(
                db.execute(
                    f"SELECT agreement,count(*) {subset} GROUP BY agreement",
                    (lang, modality),
                )
            )
            agreed, compared = db.execute(
                f"""SELECT coalesce(sum(json_extract(evaluation,'$.independent_agreement')),0),
                    count(json_extract(evaluation,'$.independent_agreement')) {subset}""",
                (lang, modality),
            ).fetchone()
            result[lang]["modality"][modality] = {
                "observed": summary[0],
                "licence_eligible": summary[1],
                "validated_training_candidates": summary[2],
                "tiers": {
                    name: tiers.get(name, 0) for name in ("Gold", "Silver", "Bronze")
                },
                "annotation_agreement": agreements,
                "agreement_records": compared,
                "matched_independent_records": agreed,
                "raw_agreement_rate": round(agreed / compared, 6) if compared else None,
            }
    return result


def directory_card(report, path, scope):
    body = [
        f"# Himalayan Lingua AI · {scope} dataset release",
        "",
        (
            f"Schema and processing version `{VERSION}`. The release contains private datasets. "
            "Use source-level licence terms and consent scopes. Consult the withdrawal ledger before use."
        ),
        "",
        "| Language | Modality | Readiness | Train | Validation | Test |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    for lang, summary in report.items():
        for modality, info in summary.items():
            counts = info["records"]
            body.append(
                f"| {lang} | {modality} | {info['readiness']} | {counts['train']} | "
                f"{counts['validation']} | {counts['test']} |"
            )
    body.extend(
        [
            "",
            (
                "Synthetic data is training-only. Evaluation uses authentic expert-validated records with "
                "explicit evaluation permission. Exact and near-duplicate families are grouped across tasks."
            ),
            "",
        ]
    )
    (path / "DATASET_CARD.md").write_text(
        "\n".join(body), encoding="utf-8", newline="\n"
    )


def manifest_record(row, record, result, asset):
    return {
        "schema_version": 1,
        "id": record.id,
        "binding": record.binding,
        "language": record.language,
        "script": record.script,
        "modality": record.modality,
        "origin": record.origin,
        "unit": record.unit,
        "split": row["split"],
        "group_id": row["group_id"],
        "group_keys": {
            kind: [digest([kind, value]) for value in keys]
            for kind, keys in result["groups"].items()
        },
        "speaker_id": digest(["speaker", row["speaker"]]) if row["speaker"] else None,
        "tier": row["tier"],
        "annotation_agreement": row["agreement"],
        "reviews": [vote.model_dump() for vote in record.votes]
        + result["operator_reviews"],
        "original_text": record.original_text,
        "text": normalize(record.text),
        "original_translation": record.original_translation,
        "translation": normalize(record.translation),
        "target_language": record.target_language,
        "provenance": [source.model_dump() for source in record.sources],
        "source_rights": result["authority"],
        "language_evidence": record.language_evidence,
        "consent_reference": record.consent_reference,
        "synthesis_reference": record.synthesis_reference,
        "evaluation_reference": result["evaluation_reference"],
        "cloud_reference": result["cloud_reference"],
        "community_id": record.community_id,
        "community_revision": record.community_revision,
        "media": asset,
        "duration_ms": row["duration"],
        "page": record.page,
        "region": record.region,
        "font_licence": record.font_licence,
        "font_sha256": record.font_sha256,
        "font_licence_url": record.font_licence_url,
    }


def store_media(scope, row, record, info, budget):
    if not record.media:
        return None
    checksum = info["media_sha256"]
    safe_suffix = info.get("suffix", "")
    if safe_suffix not in {
        ".wav",
        ".mp3",
        ".ogg",
        ".m4a",
        ".webm",
        ".flac",
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".tiff",
        ".tif",
        ".pdf",
    }:
        raise ValueError("Eligible media has an unsupported release format")
    relative = f"media/{checksum}{safe_suffix}"
    target = scope / relative
    if not target.exists():
        original = contained(Path(row["base"]), record.media)
        size = original.stat().st_size
        budget[0] -= size
        if budget[0] < 0:
            raise ValueError("Copied media exceeds release storage cap")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, target)
        if file_hash(target) != checksum:
            raise ValueError("Media was modified after validation")
    return {"path": relative, "sha256": checksum, "bytes": target.stat().st_size}


def readiness(db):
    profiles = {}
    for scope in ("local", "cloud"):
        result = {}
        for lang in LANGUAGES:
            result[lang] = {}
            for modality in MODALITIES:
                rows = db.execute(
                    """SELECT split,count(*),count(DISTINCT group_id),coalesce(sum(duration),0),count(DISTINCT speaker)
                       FROM emitted WHERE scope=? AND language=? AND modality=? GROUP BY split""",
                    (scope, lang, modality),
                ).fetchall()
                by_split = {row[0]: tuple(row[1:]) for row in rows}
                counts = {
                    split: by_split.get(split, (0, 0, 0, 0))[0] for split in SPLITS
                }
                train = by_split.get("train", (0, 0, 0, 0))
                reference_modality = (
                    "ocr_real"
                    if modality == "ocr_synthetic"
                    else "asr"
                    if modality == "unlabelled"
                    else modality
                )
                evaluated = db.execute(
                    """SELECT count(DISTINCT split),count(*) FROM emitted WHERE scope=? AND language=?
                       AND modality=? AND split IN ('test','validation')""",
                    (scope, lang, reference_modality),
                ).fetchone()
                small, full, experiment = GATES[modality]
                measures = (train[0], train[2], train[3])
                status = "NOT_READY"
                if (
                    evaluated[0] == 2
                    and train[1]
                    and all(value >= limit for value, limit in zip(measures, small))
                ):
                    status = "PILOT_READY"
                    if (
                        evaluated[1] >= 50
                        and train[1] >= 3
                        and all(value >= limit for value, limit in zip(measures, full))
                    ):
                        status = "TRAINING_READY"
                result[lang][modality] = {
                    "readiness": status,
                    "records": counts,
                    "groups": {
                        split: by_split.get(split, (0, 0, 0, 0))[1] for split in SPLITS
                    },
                    "training_hours": round(train[2] / 3_600_000, 6)
                    if modality in AUDIO_MODALITIES
                    else None,
                    "training_speakers": train[3]
                    if modality in AUDIO_MODALITIES
                    else None,
                    "smallest_experiment": experiment
                    if status != "NOT_READY"
                    else None,
                    "evaluation_modality": reference_modality,
                    "gates": {
                        "pilot": small,
                        "training": full,
                        "genuine_eval_splits": evaluated[0],
                    },
                }
        profiles[scope] = result
    return profiles


def publish(db, stage, settings, report):
    report["duplicates"] = choose_duplicates(db)
    report["observed"] = observed(db)
    report["engineering_ocr"] = {
        script: count
        for script, count in db.execute(
            """SELECT json_extract(payload,'$.script'),count(*) FROM candidates
               WHERE origin='engineering_fixture' AND media_valid AND NOT duplicate GROUP BY 1"""
        )
    }
    report["tiers"] = dict(
        db.execute(
            "SELECT tier,count(*) FROM candidates WHERE NOT duplicate GROUP BY tier"
        )
    )
    report["unique_candidates"] = db.execute(
        "SELECT count(*) FROM candidates WHERE NOT duplicate"
    ).fetchone()[0]
    db.executescript("""
        CREATE TABLE emitted(scope TEXT,language TEXT,modality TEXT,split TEXT,group_id TEXT,
                             duration INTEGER,speaker TEXT,component INTEGER);
        CREATE INDEX released_queries ON emitted(scope,language,modality,split);
    """)
    budget = [settings.max_mib * 1024 * 1024]
    roots = {scope: stage / "data" / scope for scope in ("local", "cloud")}
    findings = Counter()
    with ExitStack() as stack:
        streams = {}
        for scope, root in roots.items():
            for lang in LANGUAGES:
                for modality in MODALITIES:
                    directory = root / lang / modality
                    directory.mkdir(parents=True)
                    for split in SPLITS:
                        streams[scope, lang, modality, split] = stack.enter_context(
                            (directory / f"{split}.jsonl").open(
                                "w", encoding="utf-8", newline="\n"
                            )
                        )
        audit = stack.enter_context(
            (stage / "candidate_audit.jsonl").open("w", encoding="utf-8", newline="\n")
        )
        for row in db.execute("""
            SELECT c.*,g.group_id,g.split FROM candidates c LEFT JOIN components g USING(component)
            ORDER BY c.language,c.modality,c.binding
        """):
            record = Candidate.model_validate_json(row["payload"])
            result = json.loads(row["evaluation"])
            reason = (
                "state_" + row["state"]
                if row["state"]
                in {
                    "conflicting_audio_labels",
                    "blocked_by_review",
                    "source_annotation_conflict",
                }
                else None
            )
            reasons = sorted(
                set(
                    result["flags"]
                    + ([reason] if reason else [])
                    + (["duplicate_exact"] if row["duplicate"] else [])
                    + (
                        ["previous_split_conflict"]
                        if row["split"] == "quarantine"
                        else []
                    )
                )
            )
            findings.update(reasons)
            json_line(
                audit,
                {
                    "id": record.id,
                    "binding": record.binding,
                    "language": record.language,
                    "script": record.script,
                    "modality": record.modality,
                    "tier": row["tier"],
                    "agreement": row["agreement"],
                    "annotation_sha256": record.annotation_sha256,
                    "state": row["state"],
                    "exclusions": reasons,
                    "licence_eligible": bool(row["licence"]),
                    "duplicate": bool(row["duplicate"]),
                },
            )
            split = row["split"]
            allowed = (
                row["train_ok"]
                if split == "train"
                else row["eval_ok"]
                if split in SPLITS
                else False
            )
            if row["duplicate"] or not allowed or record.language not in LANGUAGES:
                continue
            for scope, folder in roots.items():
                if scope == "cloud" and not result["cloud_reference"]:
                    continue
                asset = store_media(folder, row, record, result["features"], budget)
                json_line(
                    streams[scope, record.language, record.modality, split],
                    manifest_record(row, record, result, asset),
                )
                db.execute(
                    "INSERT INTO emitted VALUES(?,?,?,?,?,?,?,?)",
                    (
                        scope,
                        record.language,
                        record.modality,
                        split,
                        row["group_id"],
                        row["duration"],
                        row["speaker"],
                        row["component"],
                    ),
                )
                if scope == "local":
                    for kind, feature in fingerprints(record, result):
                        item = {
                            "binding": record.binding,
                            "kind": kind,
                            "value": feature,
                            "split": split,
                        }
                        db.execute(
                            "INSERT OR IGNORE INTO previous_features VALUES(?,?)",
                            (digest(item), canonical(item)),
                        )
    report["exclusions"] = dict(findings)
    report["readiness"] = readiness(db)
    report["schema_version"] = 1
    report["processing_version"] = VERSION
    report["seed"] = settings.seed
    if settings.previous:
        report["prior_release"] = verify(settings.previous)["content_sha256"]
    with (roots["local"] / "assignments.jsonl").open(
        "w", encoding="utf-8", newline="\n"
    ) as stream:
        for key, split in db.execute("""
            SELECT m.key,g.split FROM membership m JOIN candidates c ON m.node=c.seq
            JOIN components g USING(component) WHERE EXISTS
              (SELECT 1 FROM emitted e WHERE e.scope='local' AND e.component=c.component)
            UNION SELECT key,split FROM previous ORDER BY 1
        """):
            json_line(stream, {"key": key, "split": split})
    with (roots["local"] / "near-fingerprints.jsonl").open(
        "w", encoding="utf-8", newline="\n"
    ) as stream:
        for (payload,) in db.execute(
            "SELECT payload FROM previous_features ORDER BY id"
        ):
            stream.write(payload + "\n")
    frozen = {}
    for scope, root in roots.items():
        directory_card(report["readiness"][scope], root, scope)
        files = seal(
            root,
            (
                manifest
                for manifest in root.glob("*/*/*.jsonl")
                if manifest.stem in SPLITS[1:]
            ),
        )
        frozen[scope] = digest(files)
        write_json(
            root / "evaluation.lock.json",
            {"schema_version": 1, "files": files, "evaluation_sha256": frozen[scope]},
        )
    files = seal(stage, (p for p in (stage / "data").rglob("*") if p.is_file()))
    lock = {"version": VERSION, "files": files, "content_sha256": digest(files)}
    write_json(stage / "release.lock.json", lock)
    report["release_sha256"] = lock["content_sha256"]
    report["evaluation_sha256"] = frozen
    write_json(stage / "report.json", report)
    if (
        sum(path.stat().st_size for path in stage.rglob("*") if path.is_file())
        > settings.max_mib * 1024 * 1024
    ):
        raise ValueError("Release exceeds output storage cap")
    verify(stage)
    return report
