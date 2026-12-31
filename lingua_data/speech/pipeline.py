"""Build local consent-scoped speech manifests and preserve original acquisitions."""

import hashlib
import hmac
import json
import sqlite3
import tempfile
import wave
from contextlib import ExitStack, closing
from dataclasses import asdict
from pathlib import Path

from lingua_data.acquisition.policy import Catalogue
from lingua_data.acquisition.transfer import MIB, AcquisitionError, require_space
from lingua_data.corpus.extract import bounded_lines
from lingua_data.corpus.quality import (
    TARGET_SCRIPTS,
    encoding_flags,
    letters_by_script,
    normalize,
)
from lingua_data.discovery.cli import read_registry
from lingua_data.parallel.export import new_output, write_line

from .audio import (
    ASR_RATE,
    MAX_CLIP_MS,
    MAX_RECORDING_MS,
    AudioError,
    asr_audio,
    measure_clip,
    original_peak,
    probe,
    spans,
    speech_frames,
    tts_audio,
)
from .policy import Review, Transcript
from .sources import acquisition, audio_input

PURPOSES = ("asr", "unlabelled", "tts")
VERSION = "phase06-v1"
KINDS = ("isolated_word", "read_speech", "spontaneous_speech", "song")


def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def pseudonym(key, namespace, *values):
    return hmac.new(
        key, json.dumps([namespace, *values]).encode(), hashlib.sha256
    ).hexdigest()[:32]


def transcript_ok(text, language):
    if not text or not text.strip() or any(0xD800 <= ord(c) <= 0xDFFF for c in text):
        return False
    nfc = normalize(text)
    return bool(
        letters_by_script(nfc)[TARGET_SCRIPTS[language]]
    ) and not encoding_flags(nfc)


def subtract(left, right, intervals):
    for interval in intervals:
        if interval.end_ms <= left:
            continue
        if interval.start_ms >= right:
            break
        if interval.start_ms - left >= 200:
            yield left, interval.start_ms
        left = max(left, interval.end_ms)
    if right - left >= 200:
        yield left, right


def clips(duration, flags, intervals):
    for interval in intervals:
        yield interval.start_ms, interval.end_ms, interval
    reservable = [
        interval
        for interval in intervals
        if 200 <= interval.end_ms - interval.start_ms <= MAX_CLIP_MS
    ]
    for start, end in spans(duration, flags):
        for left, right in subtract(start, end, reservable):
            yield left, right, None


def initialize(db, ledger):
    db.executescript("""
        CREATE TABLE pcm(hash TEXT PRIMARY KEY, segment_id TEXT NOT NULL);
        CREATE TABLE ledger(segment_id TEXT PRIMARY KEY, payload TEXT NOT NULL);
        CREATE TABLE usage(purpose TEXT, language TEXT, kind TEXT, speaker TEXT,
                           ms INTEGER, reviewed INTEGER, segment_id TEXT);
        CREATE TABLE transcripts(language TEXT, state TEXT, ms INTEGER);
    """)
    if ledger and ledger.exists():
        with ledger.open("rb") as stream:
            for line in bounded_lines(stream):
                if line.strip():
                    review = Review.model_validate_json(line)
                    db.execute(
                        "INSERT OR REPLACE INTO ledger VALUES (?, ?)",
                        (review.segment_id, review.model_dump_json()),
                    )
    db.commit()


def local_review(db, segment_id):
    row = db.execute(
        "SELECT payload FROM ledger WHERE segment_id=?", (segment_id,)
    ).fetchone()
    return Review.model_validate_json(row[0]) if row else None


def record_context(record, asset, receipt, key, row_sha, metadata):
    source = receipt["identity"]["source_id"]
    rights_order = {"prohibited": 0, "review-required": 1, "allowed": 2}
    return {
        "recording_id": record.id,
        "language": record.language,
        "kind": record.kind,
        "language_evidence": record.language_evidence,
        "speaker_id": pseudonym(key, "speaker", source, record.speaker_key),
        "session_id": pseudonym(
            key, "session", source, record.speaker_key, record.session_key
        ),
        "conditions": record.conditions.model_dump(),
        "recording_metadata": asdict(metadata),
        "consent_reference": record.consent.reference,
        "acquisition_consent_reference": receipt["recording_consent_evidence"],
        "deployment_status": "research_only"
        if record.consent.research_only
        else "not_cleared",
        "source": source,
        "source_url": receipt["source_url"],
        "asset_id": record.asset_id,
        "revision": receipt["identity"]["revision"],
        "input_sha256": receipt["sha256"],
        "embedded_row": record.parquet_row,
        "embedded_audio_sha256": row_sha,
        "licence": receipt["licence"],
        "rights_evidence": receipt["rights_evidence"],
        "training_permission": min(
            receipt["training"], asset.training, key=rights_order.__getitem__
        ),
        "redistribution_permission": min(
            receipt["redistribution"],
            asset.redistribution,
            key=rights_order.__getitem__,
        ),
        "processing_version": VERSION,
    }


def write_issue(outputs, issues, record, reason, **context):
    issues[reason] = issues.get(reason, 0) + 1
    write_line(
        outputs["review"],
        {
            "recording_id": record.id,
            "language": record.language,
            "kind": record.kind,
            "reason": reason,
            **context,
        },
    )


def tts_ok(record, metadata, train, approved):
    conditions = record.conditions
    return (
        train
        and approved
        and record.consent.tts_training
        and record.consent.synthesis_evidence
        and record.kind == "read_speech"
        and conditions.setting in {"studio", "quiet_room"}
        and conditions.noise == "low"
        and conditions.single_speaker
        and conditions.quality_review_reference
        and metadata.channels == 1
        and metadata.sample_rate >= 22050
        and (metadata.bit_depth or 0) >= 16
        and (metadata.codec == "flac" or metadata.codec.startswith("pcm_"))
    )


def emit(outputs, db, purpose, row, reviewed):
    write_line(outputs[purpose], row)
    db.execute(
        "INSERT INTO usage VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            purpose,
            row["language"],
            row["kind"],
            row["speaker_id"],
            row["duration_ms"],
            int(reviewed),
            row["segment_id"],
        ),
    )


def process_clips(
    db,
    record,
    receipt,
    asset,
    media,
    scratch,
    directory,
    outputs,
    issues,
    context,
    metadata,
    duration,
    flags,
    intervals,
):
    train = receipt["training"] == asset.training == "allowed"
    normalized = scratch / "normalized.wav"
    for start, end, transcript in clips(duration, flags, intervals):
        segment = digest(
            [
                VERSION,
                record.id,
                record.asset_id,
                record.language,
                receipt["sha256"],
                record.parquet_row,
                start,
                end,
                digest([transcript.reference, transcript.text]) if transcript else None,
            ]
        )
        row = {
            **context,
            "segment_id": segment,
            "start_ms": start,
            "end_ms": end,
            "duration_ms": end - start,
        }
        if start >= end or end > duration or not 200 <= end - start <= MAX_CLIP_MS:
            write_issue(outputs, issues, record, "invalid_segment_duration", **row)
            continue
        temp = scratch / "clip.wav"
        quality = measure_clip(normalized, start, end, flags, temp)
        row["quality"] = quality
        if (
            quality["clipped_sample_fraction"] > 0.001
            or quality["silence_fraction"] > 0.65
            or quality["vad_voiced_fraction"] < 0.25
        ):
            write_issue(outputs, issues, record, "clip_failed_quality", **row)
            temp.unlink()
            continue

        approved = False
        if transcript:
            reviewed = local_review(db, segment)
            original = transcript.text
            text = reviewed.text if reviewed and reviewed.text else original
            valid = transcript_ok(text, record.language)
            approved = bool(reviewed and reviewed.decision == "approved" and valid)
            row["transcript_state"] = (
                "reviewed"
                if approved
                else "rejected"
                if reviewed and reviewed.decision == "rejected"
                else "pending"
            )
            db.execute(
                "INSERT INTO transcripts VALUES (?, ?, ?)",
                (record.language, row["transcript_state"], end - start),
            )
            if not approved and row["transcript_state"] != "rejected":
                # This private review row retains the source transcript and exact interval for listening.
                write_issue(
                    outputs,
                    issues,
                    record,
                    "transcript_review_pending"
                    if valid
                    else "transcript_requires_correction",
                    **row,
                    original_transcript=original,
                    transcript_reference=transcript.reference,
                )
            if approved:
                row.update(
                    {
                        "transcript_original": original,
                        "transcript": text,
                        "transcript_nfc": normalize(text),
                        "transcript_reference": transcript.reference,
                        "transcript_reviewer": reviewed.reviewer,
                        "transcript_review_evidence": reviewed.evidence,
                    }
                )
        else:
            row["transcript_state"] = "absent"

        purpose = (
            "asr"
            if train and approved and record.consent.asr_training
            else "unlabelled"
            if record.consent.unlabelled_processing
            else None
        )
        synthesis = tts_ok(record, metadata, train, approved)
        if not purpose and not synthesis:
            write_issue(outputs, issues, record, "no_eligible_manifest_purpose", **row)
            temp.unlink()
            continue
        existing = db.execute(
            "SELECT segment_id FROM pcm WHERE hash=?", (quality["pcm_sha256"],)
        ).fetchone()
        if existing:
            write_issue(
                outputs,
                issues,
                record,
                "duplicate_pcm",
                duplicate_of=existing[0],
                **row,
            )
            temp.unlink()
            continue
        emitted = False
        if purpose:
            path = directory / "audio" / "asr" / f"{segment}.wav"
            path.parent.mkdir(parents=True, exist_ok=True)
            temp.replace(path)
            if purpose == "unlabelled":
                payload = {
                    name: value
                    for name, value in row.items()
                    if not name.startswith("transcript") or name == "transcript_state"
                }
            else:
                payload = row
            emit(
                outputs,
                db,
                purpose,
                {
                    **payload,
                    "audio": path.relative_to(directory).as_posix(),
                    "sample_rate": ASR_RATE,
                    "bit_depth": 16,
                },
                approved and purpose == "asr",
            )
            emitted = True
        if synthesis:
            path = directory / "audio" / "tts" / f"{segment}.wav"
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                tts_audio(media, path, metadata, start, end)
            except AudioError:
                path.unlink(missing_ok=True)
                write_issue(outputs, issues, record, "tts_render_failed", **row)
            else:
                emit(
                    outputs,
                    db,
                    "tts",
                    {
                        **row,
                        "audio": path.relative_to(directory).as_posix(),
                        "sample_rate": metadata.sample_rate,
                        "bit_depth": 24,
                        "synthesis_evidence": record.consent.synthesis_evidence,
                    },
                    True,
                )
                emitted = True
        if emitted:
            db.execute(
                "INSERT INTO pcm VALUES (?, ?)", (quality["pcm_sha256"], segment)
            )
        temp.unlink(missing_ok=True)


def process(db, record, assets, registry, root, directory, outputs, issues, key):
    try:
        asset, receipt, path = acquisition(root, record, assets, registry)
        if record.kind == "song":
            write_issue(outputs, issues, record, "song_excluded_from_speech")
            return False
        with tempfile.TemporaryDirectory(
            dir=directory.parent, prefix=".audio-"
        ) as work:
            scratch = Path(work)
            media, row_sha, source_text = audio_input(asset, path, record, scratch)
            metadata = probe(media)
            # Covers the source-rate WAV, working ASR PCM and possible simultaneous manifests.
            budget = (
                max(metadata.duration_ms, MAX_RECORDING_MS)
                * (metadata.sample_rate * 3 + ASR_RATE * 4)
                // 1000
            )
            require_space(directory, budget, 512 * MIB)
            peak = original_peak(media)
            normalized = scratch / "normalized.wav"
            asr_audio(media, normalized)
            duration, flags = speech_frames(normalized)
            context = record_context(record, asset, receipt, key, row_sha, metadata)
            context["original_peak_dbfs"] = peak
            if not 200 <= duration <= MAX_RECORDING_MS or abs(
                duration - metadata.duration_ms
            ) > max(150, metadata.duration_ms // 100):
                write_issue(
                    outputs, issues, record, "decoded_duration_mismatch", **context
                )
                return False
            if peak is not None and peak >= -0.001:
                write_issue(
                    outputs, issues, record, "potential_original_clipping", **context
                )
                return False
            if not any(flags):
                write_issue(outputs, issues, record, "no_vad_activity", **context)
                return False
            intervals = record.transcripts
            if source_text and source_text.strip():
                intervals = (
                    Transcript(
                        start_ms=0,
                        end_ms=duration,
                        text=source_text,
                        reference="publisher paired row",
                    ),
                )
            if any(interval.end_ms > duration for interval in intervals):
                write_issue(
                    outputs,
                    issues,
                    record,
                    "transcript_bounds_exceed_recording",
                    **context,
                )
                return False
            process_clips(
                db,
                record,
                receipt,
                asset,
                media,
                scratch,
                directory,
                outputs,
                issues,
                context,
                metadata,
                duration,
                flags,
                intervals,
            )
            return True
    except (AcquisitionError, AudioError, wave.Error, ValueError) as error:
        write_issue(outputs, issues, record, "recording_blocked", detail=str(error))
        return False


def report_stats(db):
    stats = {}
    for lang in ("lep", "sip"):
        stats[lang] = {}
        for purpose in PURPOSES:
            clips, millis, speakers, reviewed = db.execute(
                "SELECT count(*), coalesce(sum(ms),0), count(DISTINCT speaker), coalesce(sum(reviewed),0) "
                "FROM usage WHERE purpose=? AND language=?",
                (purpose, lang),
            ).fetchone()
            by_kind = dict.fromkeys(KINDS, 0)
            by_kind.update(
                dict(
                    db.execute(
                        "SELECT kind, count(*) FROM usage WHERE purpose=? AND language=? GROUP BY kind",
                        (purpose, lang),
                    )
                )
            )
            stats[lang][purpose] = {
                "clips": clips,
                "total_ms": millis,
                "hours": round(millis / 3_600_000, 8),
                "speakers": speakers,
                "reviewed_transcripts": reviewed,
                "clips_by_kind": by_kind,
            }
        stats[lang]["transcription_availability"] = {
            state: {"clips": count, "total_ms": millis}
            for state, count, millis in db.execute(
                "SELECT state, count(*), sum(ms) FROM transcripts WHERE language=? GROUP BY state",
                (lang,),
            )
        }
        clips, millis, speakers = db.execute(
            """
            SELECT count(*), coalesce(sum(ms),0), count(DISTINCT speaker)
            FROM (SELECT segment_id, max(ms) AS ms, speaker FROM usage
                  WHERE language=? GROUP BY segment_id, speaker)
        """,
            (lang,),
        ).fetchone()
        stats[lang]["unique_manifest_audio"] = {
            "clips": clips,
            "total_ms": millis,
            "hours": round(millis / 3_600_000, 8),
            "speakers": speakers,
        }
    return stats


def build(plan, catalogue, registry_path, root, output, ledger, key):
    registry = {source["id"]: source for source in read_registry(registry_path)}
    assets = {
        asset.id: asset
        for asset in Catalogue.model_validate_json(catalogue.read_bytes()).assets
    }
    issues = {}
    with new_output(output) as directory:
        with (
            closing(sqlite3.connect(directory.parent / "speech.sqlite")) as db,
            ExitStack() as stack,
        ):
            initialize(db, ledger)
            outputs = {
                name: stack.enter_context(
                    (directory / f"{name}.jsonl").open("w", encoding="utf-8")
                )
                for name in (*PURPOSES, "review")
            }
            inspected = sum(
                process(
                    db, record, assets, registry, root, directory, outputs, issues, key
                )
                for record in plan.recordings
            )
            summary = {
                "schema_version": 1,
                "processing_version": VERSION,
                "planned_recordings": len(plan.recordings),
                "recordings_reached_segmentation": inspected,
                "manifest_statistics": report_stats(db),
                "issues": issues,
                "source_leads": [
                    {
                        **lead.model_dump(),
                        "registry_access": registry.get(lead.source, {}).get("access"),
                        "registry_url": registry.get(lead.source, {}).get("url"),
                        "local_receipt_count": sum(
                            (
                                root / "manifests" / "acquisition" / f"{asset.id}.json"
                            ).is_file()
                            for asset in assets.values()
                            if asset.source_id == lead.source
                        ),
                    }
                    for lead in plan.leads
                ],
            }
        (directory / "report.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
    return summary
