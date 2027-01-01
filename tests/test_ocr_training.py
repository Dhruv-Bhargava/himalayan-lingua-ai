from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image, ImageDraw

from training.cloud.data import dump, file_hash
from training.ocr.artifacts import approved_snapshot, receipt
from training.ocr.config import Config
from training.ocr.data import Corpus
from training.ocr.decoding import Lexicon, ctc_decode
from training.ocr.fit import avoid_overlap, lineage, vocabulary
from training.ocr.images import crop_quad, ctc_pixels, deskew, ordered, quads


def fixture(root, *, revoked=False, conflict=False):
    image = root / "media" / "fixture.png"
    image.parent.mkdir()
    raster = Image.new("L", (64, 40), 255)
    ImageDraw.Draw(raster).rectangle((13, 4, 40, 30), fill=0)
    raster.save(image)
    media = {
        "path": "media/fixture.png",
        "bytes": image.stat().st_size,
        "sha256": file_hash(image),
    }
    records = [
        {
            "schema_version": 1,
            "language": "lep",
            "script": "Lepc",
            "modality": "ocr_synthetic",
            "split": "train",
            "origin": "synthetic",
            "unit": "line",
            "binding": f"fixture-{n}",
            "group_id": f"group-{n}",
            "group_keys": {"document": ["shared" if conflict else f"document-{n}"]},
            "cloud_reference": "engineering fixture only",
            "source_rights": [{"training_permission": "allowed"}],
            "language_evidence": "engineering fixture only",
            "tier": "Silver",
            "font_licence": "OFL-1.1",
            "text": str(n),
            "media": media,
        }
        for n in range(5)
    ]
    name = "lep/ocr_synthetic/train.jsonl"
    target = root / name
    target.parent.mkdir(parents=True)
    target.write_text("".join(dump(row) + "\n" for row in records), encoding="utf-8")
    lock = {
        "files": {
            name: {"bytes": target.stat().st_size, "sha256": file_hash(target)},
            media["path"]: {key: media[key] for key in ("bytes", "sha256")},
        }
    }
    ledger = None
    if revoked:
        ledger = root / "denylist.jsonl"
        ledger.write_text(
            dump({"binding": "fixture-0", "withdrawn": True}), encoding="utf-8"
        )
    return Corpus(root, lock, "lep", ledger)


def test_grouped_diagnostic_partitions_and_blocked_finetune(tmp_path):
    corpus = fixture(tmp_path)
    assert corpus.counts == {
        "synthetic_train": 3,
        "synthetic_validation": 1,
        "synthetic_test": 1,
        "real_train": 0,
        "real_validation": 0,
        "real_test": 0,
    }
    assert corpus.status("synthetic")[0] == "READY_TO_RUN"
    assert corpus.status("real")[0] == "BLOCKED_DATA"
    sets = [
        {row["group_id"] for row in corpus.select(f"synthetic_{split}")}
        for split in ("train", "validation", "test")
    ]
    assert len(set().union(*sets)) == sum(map(len, sets))
    assert set(vocabulary(corpus, "synthetic_train")[2:]) == {
        row["text"] for row in corpus.select("synthetic_train")
    }
    with pytest.raises(ValueError, match="overlaps"):
        avoid_overlap(corpus, lineage(corpus.select("synthetic_test")))


@pytest.mark.parametrize(
    ("options", "message"),
    [({"revoked": True}, "withdrawn"), ({"conflict": True}, "crosses")],
)
def test_invalid_provenance_fails_closed(tmp_path, options, message):
    with pytest.raises(ValueError, match=message):
        fixture(tmp_path, **options)


def test_page_deskew_reading_order_and_line_crop():
    image = Image.new("L", (210, 140), 255)
    pen = ImageDraw.Draw(image)
    for y in (35, 70, 105):
        pen.rectangle((15, y, 190, y + 3), fill=0)
    rotated = image.rotate(4, fillcolor=255)
    corrected, angle = deskew(rotated)
    assert corrected.size == image.size and -5 <= angle <= -3
    payload = {
        "res": {
            "dt_polys": [
                [[110, 50], [193, 50], [192, 68], [109, 68]],
                [[18, 60], [94, 60], [94, 76], [18, 76]],
                [[13, 39], [88, 37], [90, 54], [14, 56]],
            ],
            "dt_scores": [0.9, 0.8, 0.7],
        }
    }
    regions = list(ordered(quads(payload, corrected.size), columns=(100,)))
    assert [score for _, score in regions] == [0.7, 0.8, 0.9]
    cropped = crop_quad(corrected, regions[0][0])
    assert ctc_pixels(cropped, 768).shape[1] == 40
    with pytest.raises(ValueError, match="outside"):
        list(quads(payload, (30, 30)))


def test_confidence_and_conservative_lexicon(tmp_path):
    text, score = ctc_decode(
        ["<blank>", "<unknown>", "A", "B"], [2, 2, 0, 2, 3], [0.9, 0.8, 1.0, 0.9, 0.9]
    )
    assert text == "AAB" and score == pytest.approx(0.9)
    path = tmp_path / "reviewed.jsonl"
    # Codepoint sequences exercise the suggestion contract only.
    token = "\u1c00\u1c01\u1c02\u1c03"
    path.write_text(
        dump(
            {
                "term": token,
                "language": "lep",
                "status": "expert_validated",
                "review_reference": "isolated test only",
                "licence_reference": "isolated test only",
            }
        ),
        encoding="utf-8",
    )
    lexicon = Lexicon(path, file_hash(path), "lep")
    raw = token[:-1] + "\u1c05"
    assert lexicon.suggest(raw + "!", 0.1) == token + "!"
    assert lexicon.suggest(raw, 0.99) == raw


def test_approval_also_verifies_checkpoint_bytes(tmp_path):
    model = tmp_path / "snapshot"
    model.mkdir()
    data = model / "fixture.safetensors"
    data.write_bytes(b"test-only")
    approval = tmp_path / "approval.json"
    approval.write_text(
        dump(
            {
                "purpose": "trocr-adaptation",
                "model": "fixture",
                "revision": "test",
                "licence": "fixture",
                "rights_reference": "fixture",
                "files": [receipt(data)],
            }
        ),
        encoding="utf-8",
    )
    assert (
        approved_snapshot(model, approval, file_hash(approval), "trocr-adaptation")[
            "model"
        ]
        == "fixture"
    )
    data.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="failed"):
        approved_snapshot(model, approval, file_hash(approval), "trocr-adaptation")


def test_actual_ctc_overfit():
    torch = pytest.importorskip("torch")
    from training.ocr.fit import overfit
    from training.ocr.runtime import CTC

    torch.manual_seed(1019)
    torch.set_num_threads(1)
    raster = Image.new("L", (20, 40), 255)
    ImageDraw.Draw(raster).rectangle((5, 2, 14, 37), fill=0)
    model = CTC(Config(language="lep"), "cpu", ["<blank>", "<unknown>", "1"])
    result = overfit(model, [raster], ["1"])
    assert (
        result["status"] == "PASSED" and result["final_loss"] < result["initial_loss"]
    )


def test_actual_checkpoint_recovery_and_reports(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from training.ocr.artifacts import bundle_model
    from training.ocr.fit import fit
    from training.ocr.inference import predict
    from training.ocr.runtime import CTC

    torch.manual_seed(1019)
    torch.set_num_threads(1)
    root = tmp_path / "input"
    root.mkdir()
    corpus = fixture(root)
    config = Config(language="lep", epochs=2, patience=1, batch=1, checkpoint_every=1)
    # A shared fixture raster tests I/O and recovery only. Project training's
    # lineage gate rejects related real or synthetic data across partitions.
    adapter = CTC(config, "cpu", vocabulary(corpus, "synthetic_train"))
    identity = {
        "precision": "fp32",
        "evaluation_sha256": "test",
        "split_sha256": corpus.split_sha256,
        "provider": "test",
        "hardware": {"device": "cpu"},
        "test_only": True,
    }
    out = tmp_path / "run"
    original = adapter.loss
    iterations = 0

    def interrupted(*args):
        nonlocal iterations
        iterations += 1
        if iterations == 2:
            raise RuntimeError("planned fixture interruption")
        return original(*args)

    adapter.loss = interrupted
    with pytest.raises(RuntimeError, match="planned"):
        fit(adapter, corpus, config, out, identity, set())
    adapter.loss = original
    proof = fit(adapter, corpus, config, out, identity, set(), resume=True)
    info, weights = bundle_model(out, proof["sha256"])
    assert weights.is_file() and info["updates"] == 6
    assert '"event":"resumed"' in (out / "events.jsonl").read_text(encoding="utf-8")
    benchmark = (out / "benchmark.csv").read_text(encoding="utf-8")
    assert (
        "real_test,BLOCKED_DATA" in benchmark and "synthetic_test,MEASURED" in benchmark
    )
    assert len(list(Path(out).glob("checkpoint-*.pt"))) == 1
    result = predict(
        SimpleNamespace(
            model_dir=out,
            model_sha256=proof["sha256"],
            image=root / "media/fixture.png",
            page=False,
            page_number=None,
            device="cpu",
            lexicon=None,
        )
    )
    assert result["result"]["suggested_text"] == result["result"]["raw_text"]
    assert result["result"]["confidence_type"] == "uncalibrated_geometric_mean"
