import csv
import json
import shutil
from argparse import Namespace

import pytest

from evaluation.baselines.__main__ import dispatch
from evaluation.baselines.adapters import GeneratedAudio, audio16
from evaluation.baselines.contracts import DEFAULT_REGISTRY, Rating, Registry, Term
from evaluation.baselines.dataset import Benchmark, pack_cloud
from evaluation.baselines.metrics import Recognition, Translation, listening
from evaluation.baselines.report import outcome
from evaluation.baselines.runner import execute, score_tts
from lingua_data.readiness.model import VERSION
from lingua_data.readiness.release import seal
from training.cloud.data import dump, file_hash, hash_value, mount

BINDING = "b" * 64


def write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dump(payload) + "\n", encoding="utf-8")


def fixture_release(root, task="asr", empty=False, source="engineering-fixture"):
    modality = {"asr": "asr", "tts": "tts"}[task]
    for scope in ("cloud", "local"):
        data = root / "data" / scope
        path = data / "sip" / modality / "test.jsonl"
        path.parent.mkdir(parents=True)
        if empty:
            path.touch()
        else:
            media = data / "media" / "fixture.wav"
            media.parent.mkdir()
            GeneratedAudio(b"\x00\x00" * 16000, 16000).save(media)
            write(
                path,
                {
                    "schema_version": 1,
                    "language": "sip",
                    "script": "Tibt",
                    "split": "test",
                    "modality": modality,
                    "origin": "authentic",
                    "tier": "Gold",
                    "group_id": "fixture",
                    "binding": BINDING,
                    "evaluation_reference": "test fixture only",
                    "cloud_reference": "test fixture only",
                    "source_rights": [{"asset_id": source}],
                    "consent_reference": "fixture",
                    "synthesis_reference": "fixture",
                    "text": "test fixture",
                    "media": {"path": "media/fixture.wav"},
                    "duration_ms": 1000,
                },
            )
        files = seal(data, [path])
        write(
            data / "evaluation.lock.json",
            {"files": files, "evaluation_sha256": hash_value(files)},
        )
    files = seal(root, [path for path in (root / "data").rglob("*") if path.is_file()])
    write(
        root / "release.lock.json",
        {"version": VERSION, "files": files, "content_sha256": hash_value(files)},
    )
    return root


def registry():
    return {
        model.id: model
        for model in Registry.model_validate_json(DEFAULT_REGISTRY.read_bytes()).models
    }


def settings(out, weights):
    return Namespace(
        output=out,
        device="cpu",
        seed=0,
        warmup=True,
        terms_sha256=None,
        weights=weights,
        split="test",
        target=None,
        language="sip",
    )


def pinned_fixture(model, path, task=None):
    weight = path / "checked-file"
    path.mkdir()
    weight.write_bytes(b"engineering fixture")
    update = {
        "placement": "either",
        "weights": {
            weight.name: {
                "bytes": weight.stat().st_size,
                "sha256": file_hash(weight),
            }
        },
    }
    if task:
        update["task"] = task
    return type(model).model_validate({**model.model_dump(), **update})


def test_recognition_keeps_marks_and_punctuation():
    result = Recognition()
    result.add("\u0f40\u0f74\u0f0d", "\u0f40\u0f0d")
    result.add("  cafe\u0301  ", "café")
    scores = result.result()
    assert scores["edit_counts"] == {"cer": 1, "wer": 1, "grapheme_error_rate": 1}
    assert scores["cer"] == pytest.approx(1 / 7)
    assert scores["wer"] == 0.5
    assert scores["grapheme_error_rate"] == pytest.approx(1 / 6)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg is unavailable")
def test_audio_decoder_resamples_and_rejects_overlong_or_invalid_input(tmp_path):
    wav = tmp_path / "fixture.wav"
    GeneratedAudio(b"\x00\x00" * 8000, 8000).save(wav)
    assert len(audio16(wav, 1)) == 32000
    with pytest.raises(ValueError, match="exceeds model context"):
        audio16(wav, 0.5)
    wav.write_bytes(b"not a recording")
    with pytest.raises(ValueError, match="decoding failed"):
        audio16(wav, 1)


def test_mt_scores_and_reviewed_term_boundaries():
    scores = Translation("eng")
    exact = "A short English scoring fixture."
    term = Term(
        binding=BINDING,
        source="fixture",
        accepted_targets=["scoring"],
        review_reference="test",
    )
    scores.add(exact, exact, "test fixture", [term])
    result = scores.result()
    assert result["bleu"] == pytest.approx(100)
    assert result["chrf_plus_plus"] == pytest.approx(100)
    assert result["terminology_accuracy"] == 1
    assert "nw:2" in result["chrf_signature"]
    data = Translation("hin")
    data.add(exact, exact, "test fixture", [])
    assert data.result()["terminology_accuracy"] is None
    with pytest.raises(ValueError, match="does not occur"):
        data.add(exact, exact, "fixtures", [term])


def test_missing_empty_unsupported_and_overlap_are_distinct(tmp_path):
    results = tmp_path / "missing"
    assert (
        dispatch(
            Namespace(
                command="audit",
                bundle=None,
                expected=None,
                provider=None,
                release=tmp_path / "absent",
                registry=DEFAULT_REGISTRY,
                split="test",
                noncommercial=False,
                output=results,
            )
        )
        == 0
    )
    entries = json.loads((results / "benchmark.json").read_bytes())["results"]
    assert len(entries) == 22
    assert {item["data_status"] for item in entries} == {"blocked_missing"}
    assert {
        "BLOCKED_DATA",
        "UNSUPPORTED",
        "NOT_TASK_TRAINED",
        "UNVERIFIED_SUPPORT",
    } == {item["status"] for item in entries}
    empty = fixture_release(tmp_path / "empty", empty=True)
    benchmark = Benchmark.local(empty, None, None)
    model = registry()["omnilingual-llm-7b"]
    planned = outcome(model, benchmark, "sip", "test")
    assert planned["data_status"] == "blocked_empty"
    result = execute(
        model,
        planned,
        benchmark,
        settings(tmp_path / "blocked", None),
        adapter_factory=lambda *args: pytest.fail("Cannot infer on unavailable data"),
    )
    assert result["status"] == "BLOCKED_DATA" and result["metrics"] is None
    with pytest.raises(ValueError, match="No eligible"):
        pack_cloud(empty, tmp_path / "empty.zip", "kaggle", "test", 4, None, None)
    release = fixture_release(tmp_path / "overlap", source="meta-sikkimese")
    assert (
        outcome(model, Benchmark.local(release, None, None), "sip", "test")["status"]
        == "BLOCKED_CONTAMINATION"
    )


def test_cloud_bundle_and_withdrawal(tmp_path):
    release = fixture_release(tmp_path / "release")
    archive = tmp_path / "holdout.zip"
    receipt = pack_cloud(release, archive, "colab", "fixture use only", 4, None, None)
    unpacked = tmp_path / "unpacked"
    mount(
        archive,
        unpacked,
        receipt["bundle_sha256"],
        "colab",
        receipt["archive_sha256"],
        4,
    )
    benchmark = Benchmark.cloud(unpacked, receipt["bundle_sha256"], "colab", None)
    assert benchmark.capture("asr", "sip", "test")[:2] == (1, 1000)
    ledger = tmp_path / "withdrawals.jsonl"
    write(ledger, {"binding": BINDING, "withdrawn": True})
    with pytest.raises(ValueError, match="withdrawn"):
        Benchmark.cloud(unpacked, receipt["bundle_sha256"], "colab", ledger)
    path = unpacked / "sip" / "asr" / "test.jsonl"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="Integrity"):
        Benchmark.cloud(unpacked, receipt["bundle_sha256"], "colab", None)


class FixtureAdapter:
    def __init__(self, model, *args):
        self.task = model.task
        self.hardware = {"device": "cpu", "backend": "engineering fixture"}

    def infer(self, row, root):
        if self.task == "tts":
            return GeneratedAudio(b"\x00\x00" * 8000, 8000)
        return "test"

    def sync(self):
        pass

    def gpu_memory(self):
        return None


def test_local_inference_and_reports(tmp_path):
    weights = tmp_path / "weights"
    model = pinned_fixture(registry()["omnilingual-llm-7b"], weights)
    benchmark = Benchmark.local(fixture_release(tmp_path / "release"), None, None)
    planned = outcome(model, benchmark, "sip", "test")
    output = tmp_path / "run"
    result = execute(
        model, planned, benchmark, settings(output, weights), FixtureAdapter
    )
    assert result["status"] == "MEASURED"
    assert result["metrics"]["wer"] == 0.5
    assert result["performance"]["examples_per_second"] > 0
    assert result["performance"]["rss_peak_bytes"] > 0
    with (output / "benchmark.csv").open(newline="", encoding="utf-8") as stream:
        assert next(csv.DictReader(stream))["wer"] == "0.5"
    assert "MEASURED" in (output / "benchmark.md").read_text(encoding="utf-8")
    assert len((output / "events.jsonl").read_bytes().splitlines()) == 3


def test_blinded_tts_queue_and_scoring(tmp_path):
    weights = tmp_path / "weights"
    model = pinned_fixture(registry()["omnilingual-llm-7b"], weights, "tts")
    benchmark = Benchmark.local(
        fixture_release(tmp_path / "release", "tts"), None, None
    )
    run = tmp_path / "run"
    result = execute(
        model,
        outcome(model, benchmark, "sip", "test"),
        benchmark,
        settings(run, weights),
        FixtureAdapter,
    )
    assert result["status"] == "AWAITING_HUMAN"
    assert result["evaluated_examples"] == 0 and result["generated_examples"] == 1
    sample = json.loads((run / "listening" / "queue.jsonl").read_bytes())
    assert set(sample) == {"clip_id", "file", "audio_sha256"}
    rating = {key: sample[key] for key in ("clip_id", "audio_sha256")}
    rating.update(
        reviewer="listener-a", mos=4, transcription="test fixture", blinded=True
    )
    ratings = tmp_path / "ratings.jsonl"
    write(ratings, rating)
    partial = score_tts(run, tmp_path / "partial", benchmark, ratings)
    assert partial["status"] == "AWAITING_HUMAN" and partial["metrics"] is None
    with ratings.open("a", encoding="utf-8") as stream:
        stream.write(
            dump(
                {**rating, "reviewer": "listener-b", "mos": 2, "transcription": "test"}
            )
            + "\n"
        )
    completed = score_tts(run, tmp_path / "scored", benchmark, ratings)
    assert completed["status"] == "MEASURED" and completed["evaluated_examples"] == 1
    assert completed["metrics"]["mos"] == 3
    assert completed["metrics"]["intelligibility"]["wer"] == 0.25
    clip = sample["clip_id"]
    repeat = [
        Rating.model_validate(rating),
        Rating.model_validate({**rating, "reviewer": "Listener-A"}),
    ]
    with pytest.raises(ValueError, match="Duplicate listener"):
        listening({clip: "fixture"}, repeat, {clip: sample["audio_sha256"]})
    wav = run / "listening" / sample["file"]
    wav.write_bytes(b"modified")
    with pytest.raises(ValueError, match="clip has changed"):
        score_tts(run, tmp_path / "tampered", benchmark, ratings)
