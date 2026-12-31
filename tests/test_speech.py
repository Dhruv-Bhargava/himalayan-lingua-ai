import array
import hashlib
import json
import math
import shutil
import wave

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from lingua_data.acquisition.policy import Asset
from lingua_data.acquisition.store import identity
from lingua_data.acquisition.transfer import AcquisitionError
from lingua_data.discovery.cli import DEFAULT_REGISTRY, read_registry
from lingua_data.speech import audio
from lingua_data.speech.cli import main
from lingua_data.speech.policy import Recording
from lingua_data.speech.sources import audio_input

TOOLS = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


def write_wave(path, rate=24000, silence=False):
    data = array.array(
        "h",
        (
            0 if silence else round(12000 * math.sin(2 * math.pi * 175 * i / rate))
            for i in range(rate * 2)
        ),
    )
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        stream.writeframes(data.tobytes())


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def recording():
    return {
        "id": "read-case",
        "asset_id": "engineering-audio",
        "language": "lep",
        "language_evidence": "isolated fixture",
        "speaker_key": "private-fixture-speaker",
        "session_key": "private-fixture-session",
        "kind": "read_speech",
        "conditions": {
            "setting": "studio",
            "device": "studio_microphone",
            "noise": "low",
            "single_speaker": True,
            "quality_review_reference": "fixture-quality",
        },
        "consent": {
            "reference": "fixture-consent",
            "local_processing": True,
            "asr_training": True,
            "unlabelled_processing": True,
            "tts_training": True,
            "synthesis_evidence": "fixture-voice",
        },
        "transcripts": [
            {"start_ms": 0, "end_ms": 2000, "text": "ᰀᰦ᰻", "reference": "fixture-text"}
        ],
    }


@pytest.mark.skipif(not TOOLS, reason="FFmpeg and FFprobe required")
def test_ffmpeg_metadata_and_real_webrtc_silence(tmp_path):
    original, derivative = tmp_path / "original.wav", tmp_path / "asr.wav"
    write_wave(original, silence=True)
    meta = audio.probe(original)
    assert (meta.duration_ms, meta.channels, meta.sample_rate) == (2000, 1, 24000)
    audio.asr_audio(original, derivative)
    assert audio.original_peak(original) is None
    duration, flags = audio.speech_frames(derivative)
    assert duration == 2000 and not any(flags)
    assert list(audio.spans(duration, flags)) == []
    clip = tmp_path / "clip.wav"
    stats = audio.measure_clip(derivative, 0, 500, flags, clip)
    assert stats["frames"] == 8000 and stats["silence_fraction"] == 1.0
    assert stats["clipped_sample_fraction"] == 0.0


def test_spans_are_bounded_and_merge_short_gaps():
    flags = bytearray([0] * 3 + [1] * 15 + [0] * 5 + [1] * 600)
    ranges = list(audio.spans(30 * len(flags), flags))
    assert len(ranges) == 2
    assert ranges[0][0] == 0 and ranges[0][1] == ranges[1][0]
    assert all(200 <= end - start <= audio.MAX_CLIP_MS for start, end in ranges)


@pytest.mark.skipif(not TOOLS, reason="FFmpeg and FFprobe required")
def test_full_scale_pcm_is_flaggable(tmp_path):
    original = tmp_path / "full-scale.wav"
    with wave.open(str(original), "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        stream.writeframes(b"\xff\x7f" * 8000)
    assert audio.original_peak(original) >= -0.001
    clip = audio.measure_clip(
        original, 0, 500, bytearray([1] * 17), tmp_path / "clip.wav"
    )
    assert clip["clipped_sample_fraction"] == 1


def test_parquet_extracts_only_embedded_bytes_from_matching_rows(tmp_path):
    original = tmp_path / "input.wav"
    write_wave(original)
    payload = original.read_bytes()
    path = tmp_path / "input.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "audio": {
                        "bytes": payload,
                        "path": "https://example.com/audio.wav",
                    },
                    "iso": "lep",
                    "text": "ᰀᰦ᰻",
                },
                {
                    "audio": {"bytes": payload, "path": "/irrelevant"},
                    "iso": "bod",
                    "text": "ཀ།",
                },
            ]
        ),
        path,
        row_group_size=1,
    )
    model = RecordAsset("parquet")
    spec = {
        **recording(),
        "transcripts": [],
        "parquet_row": 0,
        "language_column": "iso",
        "transcript_column": "text",
    }
    piece, sha, text = audio_input(
        model, path, Recording.model_validate(spec), tmp_path
    )
    assert piece.read_bytes() == payload and sha == hashlib.sha256(payload).hexdigest()
    assert text == "ᰀᰦ᰻"
    with pytest.raises(AcquisitionError, match="language"):
        audio_input(
            model, path, Recording.model_validate({**spec, "parquet_row": 1}), tmp_path
        )


class RecordAsset:
    def __init__(self, format):
        self.format = format


@pytest.fixture
def workspace(tmp_path):
    original = tmp_path / "fixture.wav"
    write_wave(original)
    checksum = hashlib.sha256(original.read_bytes()).hexdigest()
    root = tmp_path / "datasets"
    name = "engineering-audio"
    path = root / "raw" / name / checksum / original.name
    path.parent.mkdir(parents=True)
    shutil.copyfile(original, path)
    asset = Asset(
        id=name,
        source_id=name,
        filename=original.name,
        format="wav",
        revision="test-fixture",
        languages=("lep",),
        origin="authentic",
        url="https://example.org/fixture.wav",
        approved=True,
        licence="fixture",
        rights_evidence="fixture only",
        recording_consent_evidence="fixture",
        training="allowed",
        redistribution="prohibited",
    )
    receipts = root / "manifests" / "acquisition"
    receipts.mkdir(parents=True)
    (receipts / f"{name}.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "asset_id": name,
                "identity": identity(asset),
                "sha256": checksum,
                "bytes": path.stat().st_size,
                "source_url": asset.url,
                "licence": asset.licence,
                "rights_evidence": asset.rights_evidence,
                "recording_consent_evidence": asset.recording_consent_evidence,
                "training": "allowed",
                "redistribution": "prohibited",
            }
        ),
        encoding="utf-8",
    )
    catalogue = tmp_path / "catalogue.json"
    catalogue.write_text(
        json.dumps({"schema_version": 1, "assets": [asset.model_dump()]}),
        encoding="utf-8",
    )
    registry = tmp_path / "registry.json"
    source = {
        **read_registry(DEFAULT_REGISTRY)[0],
        "id": name,
        "languages": ["lep"],
        "url": asset.url,
        "access": "immediately downloadable",
    }
    registry.write_text(
        json.dumps({"schema_version": 1, "sources": [source]}), encoding="utf-8"
    )
    plan = tmp_path / "plan.json"
    rec = recording()
    plan.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "recordings": [
                    rec,
                    {**rec, "id": "duplicate", "transcripts": []},
                    {**rec, "id": "song", "kind": "song"},
                    {
                        **rec,
                        "id": "withdrawn",
                        "consent": {**rec["consent"], "withdrawn": True},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    return (
        path,
        checksum,
        [
            "build",
            "--plan",
            str(plan),
            "--catalogue",
            str(catalogue),
            "--registry",
            str(registry),
            "--datasets",
            str(root),
            "--speaker-key",
            str(tmp_path / "key"),
        ],
    )


@pytest.mark.skipif(not TOOLS, reason="FFmpeg and FFprobe required")
def test_reviewed_transcript_gates_asr_and_explicit_synthesis(
    workspace, tmp_path, monkeypatch
):
    path, original_sha, inputs = workspace

    # A deterministic voiced mask lets the engineering tone exercise the export gates.
    # Real WebRTC VAD has its own silence test and no fixture counts are added to production.
    monkeypatch.setattr(
        "lingua_data.speech.pipeline.speech_frames",
        lambda path: (2000, bytearray([1] * 67)),
    )
    ledger = tmp_path / "ledger.jsonl"
    first, second = tmp_path / "first", tmp_path / "second"
    assert main([*inputs, "--ledger", str(ledger), "--output", str(first)]) == 0
    report = json.loads((first / "report.json").read_text())
    assert report["issues"]["duplicate_pcm"] == 1
    assert report["issues"]["song_excluded_from_speech"] == 1
    assert report["issues"]["recording_blocked"] == 1
    assert read_jsonl(first / "asr.jsonl") == []
    assert read_jsonl(first / "tts.jsonl") == []
    unlabelled = read_jsonl(first / "unlabelled.jsonl")
    assert len(unlabelled) == 1 and "transcript" not in unlabelled[0]
    assert "private-fixture-speaker" not in (first / "unlabelled.jsonl").read_text()
    candidate = next(
        row
        for row in read_jsonl(first / "review.jsonl")
        if row["reason"] == "transcript_review_pending"
    )
    assert (
        main(
            [
                "review",
                "--queue",
                str(first / "review.jsonl"),
                "--ledger",
                str(ledger),
                "--segment-id",
                candidate["segment_id"],
                "--reviewer",
                "fixture-reviewer",
                "--evidence",
                "fixture judgment",
                "--decision",
                "approved",
            ]
        )
        == 0
    )
    assert main([*inputs, "--ledger", str(ledger), "--output", str(second)]) == 0
    asr, tts = read_jsonl(second / "asr.jsonl"), read_jsonl(second / "tts.jsonl")
    assert len(asr) == len(tts) == 1
    assert asr[0]["speaker_id"] == unlabelled[0]["speaker_id"]
    assert asr[0]["deployment_status"] == tts[0]["deployment_status"] == "research_only"
    assert (
        audio.probe(second / asr[0]["audio"]).sample_rate,
        audio.probe(second / tts[0]["audio"]).bit_depth,
    ) == (16000, 24)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == original_sha
    final_stats = json.loads((second / "report.json").read_text())[
        "manifest_statistics"
    ]["lep"]
    assert final_stats["unique_manifest_audio"]["total_ms"] == 2000
    from lingua_data.speech.pipeline import tts_ok

    rec = recording()
    no_permission = Recording.model_validate(
        {**rec, "consent": {**rec["consent"], "synthesis_evidence": None}}
    )
    assert not tts_ok(no_permission, audio.probe(path), True, True)
