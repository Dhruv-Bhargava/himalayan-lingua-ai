import io
import json
import sqlite3
import tarfile
from collections import Counter
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image, ImageDraw

from lingua_data.ocr.audit import inspect_shard
from lingua_data.ocr.cli import FIXTURES, ROOT, generate_run, main
from lingua_data.ocr.generate import approved_labels, checksum_text, fixture_labels
from lingua_data.ocr.real import prepare, validate
from lingua_data.ocr.rendering import image_digest


def records(path):
    return [json.loads(row) for row in path.read_text(encoding="utf-8").splitlines()]


def fixture_lines():
    return {
        row["script"]: row["original_text"]
        for row in fixture_labels(FIXTURES)
        if row["kind"] == "line"
    }


def test_fixture_generation_is_reproducible_and_never_eligible(tmp_path):
    fonts = ROOT / "local_data" / "phase03"
    if not (fonts / "fonts" / "lepcha" / "NotoSansLepcha-Regular.ttf").is_file():
        pytest.skip("Run scripts/fetch_lingua_qa.py to install the pinned QA fonts")
    outputs = [tmp_path / "first", tmp_path / "second"]
    for output in outputs:
        assert (
            main(
                [
                    "generate",
                    "--qa-dir",
                    str(fonts),
                    "--count",
                    "8",
                    "--variants",
                    "2",
                    "--output",
                    str(output),
                ]
            )
            == 0
        )
    a, b = [records(path / "manifest.jsonl") for path in outputs]
    assert len(a) == 8
    assert a == b
    assert {row["font"]["font_licence"] for row in a} == {"OFL-1.1"}
    assert {row["augmentation"]["preset"] for row in a} == {"clean", "mixed"}
    assert {row["script"] for row in a} == {"Lepc", "Tibt"}
    for output in outputs:
        for row in a:
            assert row["language"] is None and not row["training_eligible"]
            assert image_digest(output / row["image"]) == row["image_sha256"]


def test_approved_selection_checks_original_hash_and_preserves_transfer_identity(
    tmp_path,
):
    text = fixture_lines()["Tibt"]
    source = tmp_path / "source.jsonl"
    source.write_text(
        json.dumps({"text": text, "language": "bod"}) + "\n", encoding="utf-8"
    )
    review = tmp_path / "review.jsonl"
    selection = {
        "locator": "row:1",
        "kind": "line",
        "review_reference": "engineering-test",
    }
    rows = [
        {**selection, "original_sha256": checksum_text(text)},
        {**selection, "original_sha256": "0" * 64},
        {**selection, "original_sha256": checksum_text(text), "start": 1, "end": 2},
    ]
    review.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    issues = Counter()
    with closing(sqlite3.connect(":memory:")) as db:
        result = list(
            approved_labels(
                SimpleNamespace(format="jsonl"),
                source,
                {"input_sha256": image_digest(source)},
                review,
                "bod",
                db,
                issues,
            )
        )
    assert [(row["language"], row["role"], row["original_text"]) for row in result] == [
        ("bod", "script_transfer", text)
    ]
    assert issues == {"invalid_grapheme_span": 1, "reviewed_text_hash_differs": 1}


def test_approved_pilot_requires_its_render_profile_to_scale(tmp_path):
    fonts = ROOT / "local_data" / "phase03"
    if not (fonts / "fonts" / "lepcha" / "NotoSansLepcha-Regular.ttf").is_file():
        pytest.skip("Run scripts/fetch_lingua_qa.py to install the pinned QA fonts")
    text = fixture_lines()["Lepc"]
    source = tmp_path / "source.jsonl"
    source.write_text(json.dumps({"text": text}) + "\n", encoding="utf-8")
    review = tmp_path / "review.jsonl"
    review.write_text(
        json.dumps(
            {
                "locator": "row:1",
                "kind": "line",
                "review_reference": "engineering-test",
                "original_sha256": checksum_text(text),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    args = SimpleNamespace(
        mode="approved",
        count=100,
        variants=100,
        max_pixels=400000,
        max_mib=8,
        asset="engineering-test",
        language="lep",
        reviews=review,
        qa_dir=fonts,
        output=tmp_path / "pilot",
        seed=14,
    )
    resolved = (
        SimpleNamespace(format="jsonl"),
        {"input_sha256": image_digest(source)},
        source,
    )
    report = generate_run(args, resolved)
    assert report["generated"] == 100
    assert report["training_eligible"] == 0
    args.pilot_report = args.output / "report.json"
    args.output = tmp_path / "scale"
    args.count = 501
    args.visual_review_reference = "engineering-test-render-review"
    args.seed += 1
    with pytest.raises(ValueError, match="matching 100"):
        generate_run(args, resolved)
    assert not args.output.exists()


def test_bharti_webdataset_audit_keeps_pairs_pending(tmp_path):
    picture = Image.new("L", (80, 32), 255)
    ImageDraw.Draw(picture).rectangle((4, 4, 45, 26), fill=15)
    buffer = io.BytesIO()
    picture.save(buffer, "WEBP")
    label = {
        "sample_key": "a",
        "tier": "Tier_3_Line",
        "font_name": "engineering-fixture-font",
        "language": "lep",
        "text": fixture_lines()["Lepc"],
        "canvas_size": [80, 32],
        "tokens": [{"bbox": [4, 4, 45, 26]}],
    }
    path = tmp_path / "engineering.tar"
    with tarfile.open(path, "w") as archive:
        for name, content in {
            "a.webp": buffer.getvalue(),
            "a.json": json.dumps(label).encode(),
            "b.webp": buffer.getvalue(),
            "b.json": json.dumps(
                {**label, "sample_key": "b", "tokens": [{"bbox": [0, 0, 81, 32]}]}
            ).encode(),
            "unpaired.json": json.dumps(label).encode(),
        }.items():
            member = tarfile.TarInfo(name)
            member.size = len(content)
            archive.addfile(member, io.BytesIO(content))
    output = tmp_path / "audit"
    report = inspect_shard(path, {"training_permission": "review-required"}, output)
    assert (
        report["candidate_keys"],
        report["paired_members"],
        report["basic_checks_passed"],
    ) == (3, 2, 1)
    assert report["issue_counts"] == {
        "incomplete_webdataset_pair": 1,
        "invalid_logical_bounding_box": 1,
    }
    assert all(
        not row["training_eligible"] for row in records(output / "samples.jsonl")
    )


@pytest.mark.parametrize("fmt", ["png", "pdf"])
def test_real_page_bundle_validates_bounds_preserves_text_and_copies_image(
    tmp_path, fmt
):
    source = tmp_path / f"page.{fmt}"
    Image.new("RGB", (90, 40), "white").save(source)
    project = tmp_path / "project"
    meta = prepare(
        source,
        fmt,
        1,
        {"input_sha256": image_digest(source)},
        "lep",
        "engineering-test-evaluation",
        project,
    )
    assert (project / "annotate.html").is_file()
    annotations = tmp_path / "regions.json"
    label = " " + fixture_lines()["Lepc"] + " "
    data = {
        "image_sha256": meta["image_sha256"],
        "regions": [{"bbox": [0, 0, 20000, 10], "kind": "line", "text": label}],
    }
    output = tmp_path / "validated"
    annotations.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="outside"):
        validate(project, annotations, output, None)
    assert not output.exists()
    data["regions"][0]["bbox"] = [0, 0, 30, 10]
    annotations.write_text(json.dumps(data), encoding="utf-8")
    assert (
        validate(project, annotations, output, "engineering-review")[
            "validated_regions"
        ]
        == 1
    )
    (row,) = records(output / "manifest.jsonl")
    assert row["original_text"] == label
    assert row["label"] == label.strip()
    assert row["split"] == "real_test_review"
    assert image_digest(output / Path(row["image"])) == meta["image_sha256"]
    assert not row["evaluation_eligible"]
