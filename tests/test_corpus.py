import hashlib
import json
import sqlite3

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from lingua_data.acquisition.policy import Asset
from lingua_data.acquisition.store import identity
from lingua_data.corpus.dedup import Dedup
from lingua_data.corpus.extract import extract
from lingua_data.corpus.pipeline import CORPUS_SCHEMA, Input, Plan, build
from lingua_data.corpus.quality import assess, sentence_spans
from lingua_data.discovery.cli import DEFAULT_REGISTRY, read_registry


def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_sentence_segmentation_preserves_tsheg_and_original_spans():
    original = "ཀི་ག༌།  ཁ༎\nᰀᰦ᰻"
    spans = list(sentence_spans(original))
    assert spans == ["ཀི་ག༌།  ", "ཁ༎\n", "ᰀᰦ᰻"]
    assert "".join(spans) == original
    assert list(sentence_spans("3.14 remains one unit. Another one!")) == [
        "3.14 remains one unit. ",
        "Another one!",
    ]


def test_script_cannot_verify_bhutia_and_broken_font_is_reviewed():
    original = "ཀཱི་"
    normalized, scripts, failures = assess(original, "sip", None, "", ())
    assert normalized == "ཀཱི་"
    assert scripts == {"Tibt": 1}
    assert "language_identity_unverified" in failures
    _, _, failures = assess("ཀའ།", "sip", "bo-Tibt", "issuer evidence", ())
    assert failures == ["language_label_conflict"]
    _, _, failures = assess(
        "ཀའ།\ue100(cid:117)\ufffd", "sip", None, "issuer evidence", ()
    )
    assert "possible_legacy_or_broken_font" in failures
    assert "mixed_script_letters" in failures


def test_exact_and_near_duplicates_are_scoped_to_language(tmp_path):
    with sqlite3.connect(tmp_path / "dedup.sqlite") as db:
        index = Dedup(db)
        original = "ཀཁགངཅཆཇཉཊཋཌཎཏཐདནཔཕབམཙཚཛཝཞཟའཡརལཤཥསཧ"
        near = original[:16] + "ཨ" + original[17:]
        assert index.find_or_add("sip", "original", original) is None
        assert index.find_or_add("sip", "duplicate", f"  {original}\n") == (
            "exact_duplicate",
            "original",
        )
        assert index.find_or_add("sip", "near", near) == ("near_duplicate", "original")
        assert index.find_or_add("lep", "other", original) is None


def test_html_preserves_inline_text_and_nearest_language_label(tmp_path):
    path = tmp_path / "sample.html"
    path.write_text(
        '<html lang="bo"><nav>skip</nav><main><p lang="sip">ཀ<strong>ཁ</strong><br>ག།</p>'
        "<aside>skip</aside><blockquote><p>ཀ་ཁ།</p></blockquote></main></html>",
        encoding="utf-8",
    )
    rows = list(extract(path, "html"))
    assert [piece.text for piece in rows] == ["ཀཁ\nག།", "ཀ་ཁ།"]
    assert [piece.language_label for piece in rows] == ["sip", "bo"]


@pytest.mark.parametrize("format", ["json", "jsonl", "csv", "tsv", "parquet"])
def test_structured_ingestion(format, tmp_path):
    path = tmp_path / ("input." + format)
    row = {"body": "ᰀᰦ\nᰀ᰻", "lang": "lep"}
    if format == "parquet":
        pq.write_table(pa.Table.from_pylist([row]), path)
    elif format == "json":
        path.write_text(json.dumps([row]), encoding="utf-8")
    elif format == "jsonl":
        path.write_text(json.dumps(row), encoding="utf-8")
    else:
        delimiter = "," if format == "csv" else "\t"
        path.write_bytes(
            f'body{delimiter}lang\n"{row["body"]}"{delimiter}lep\n'.encode()
        )
    records = list(extract(path, format, "body", "lang"))
    assert [
        (record.text, record.language_label, record.locator) for record in records
    ] == [(row["body"], "lep", "row:1")]


def _pdf_stream(content, dictionary=b""):
    return (
        b"<< /Length "
        + str(len(content)).encode()
        + b" "
        + dictionary
        + b" >>\nstream\n"
        + content
        + b"\nendstream"
    )


def test_pdf_text_and_raster_only_page_are_distinguished(tmp_path):
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R 6 0 R] /Count 2 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Resources "
            b"<< /Font << /F1 4 0 R >> >> /Contents 5 0 R >>"
        ),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        _pdf_stream(b"BT /F1 12 Tf 12 110 Td (Published text) Tj ET"),
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Resources "
            b"<< /XObject << /Im1 7 0 R >> >> /Contents 8 0 R >>"
        ),
        _pdf_stream(
            b"\x00",
            b"/Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceGray /BitsPerComponent 8",
        ),
        _pdf_stream(b"q 200 0 0 200 0 0 cm /Im1 Do Q"),
    ]
    pdf = bytearray(b"%PDF-1.4\n")
    offsets = []
    for index, content in enumerate(objects, 1):
        offsets.append(len(pdf))
        pdf.extend(f"{index} 0 obj\n".encode() + content + b"\nendobj\n")
    start = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode())
    for offset in offsets:
        pdf.extend(f"{offset:010} 00000 n \n".encode())
    pdf.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n".encode()
    )

    path = tmp_path / "sample.pdf"
    path.write_bytes(pdf)
    pieces = list(extract(path, "pdf"))
    assert [(p.text, p.page, p.flags) for p in pieces] == [
        ("Published text", 1, ()),
        ("", 2, ("likely_scan_needs_ocr",)),
    ]


@pytest.fixture
def corpus_project(tmp_path):
    source_template = read_registry(DEFAULT_REGISTRY)[0]
    root = tmp_path / "datasets"
    manifests = root / "manifests" / "acquisition"
    manifests.mkdir(parents=True)
    assets, sources = [], []
    for language, text in (("lep", "ᰀᰦᰂᰧ᰻"), ("sip", "ཀཱི་ཁ།")):
        asset = Asset(
            id=f"engineering-{language}",
            source_id=f"engineering-{language}",
            filename="sample.jsonl",
            format="jsonl",
            revision="fixture-v1",
            languages=(language,),
            origin="authentic",
            url=f"https://example.org/{language}.jsonl",
            approved=True,
            licence="CC0-1.0",
            rights_evidence="engineering fixture exclusion from production",
            training="allowed",
            redistribution="allowed",
        )
        rows = [{"body": text, "lang": language}, {"body": text, "lang": language}]
        if language == "sip":
            rows.append({"body": "ཀཁ།", "lang": "bod"})
        data = "".join(json.dumps(row) + "\n" for row in rows).encode()
        sha = hashlib.sha256(data).hexdigest()
        raw = root / "raw" / asset.id / sha / asset.filename
        raw.parent.mkdir(parents=True)
        raw.write_bytes(data)
        receipt = {
            "schema_version": 1,
            "asset_id": asset.id,
            "identity": identity(asset),
            "bytes": len(data),
            "sha256": sha,
            "source_url": asset.url,
            "downloaded_at": "fixture",
            "licence": asset.licence,
            "rights_evidence": asset.rights_evidence,
            "training": asset.training,
            "redistribution": asset.redistribution,
        }
        (manifests / f"{asset.id}.json").write_text(
            json.dumps(receipt), encoding="utf-8"
        )
        sources.append(
            {
                **source_template,
                "id": asset.source_id,
                "url": asset.url,
                "languages": list(asset.languages),
                "access": "immediately downloadable",
            }
        )
        assets.append(asset)
    catalogue = tmp_path / "catalogue.json"
    catalogue.write_text(
        json.dumps(
            {"schema_version": 1, "assets": [asset.model_dump() for asset in assets]}
        ),
        encoding="utf-8",
    )
    registry = tmp_path / "registry.json"
    registry.write_text(
        json.dumps({"schema_version": 1, "sources": sources}), encoding="utf-8"
    )
    return root, catalogue, registry


def test_integrity_gated_corpus_exports_and_review_queue(tmp_path, corpus_project):
    root, catalogue, registry = corpus_project
    plan = Plan(
        schema_version=1,
        inputs=[
            Input(
                asset_id=f"engineering-{lang}",
                mode="corpus",
                language=lang,
                language_evidence="test-only approved source designation",
                text_field="body",
                language_field="lang",
            )
            for lang in ("lep", "sip")
        ],
    )
    output = tmp_path / "output"
    result = build(plan, catalogue, registry, root, output, "sentence")
    for lang in ("lep", "sip"):
        table = pq.read_table(output / f"{lang}.parquet")
        rows = jsonl(output / f"{lang}.jsonl")
        assert table.schema == CORPUS_SCHEMA
        assert rows == table.to_pylist()
        assert len(rows) == 1
        assert rows[0]["language"] == lang and rows[0]["tier"] == "bronze"
        assert rows[0]["page"] is None and rows[0]["input_sha256"]
        assert result["corpora"][lang]["native_grapheme_types"] > 0
    assert [row["reasons"] for row in jsonl(output / "review.jsonl")] == [
        ["pending_expert_review"],
        ["exact_duplicate"],
        ["pending_expert_review"],
        ["exact_duplicate"],
        ["language_label_conflict"],
    ]
    assert jsonl(output / "sip.jsonl")[0]["original_text"] == "ཀཱི་ཁ།"
    assert jsonl(output / "sip.jsonl")[0]["normalized_text"] == "ཀཱི་ཁ།"


def test_empty_outputs_when_acquisition_has_wrong_hash(tmp_path, corpus_project):
    root, catalogue, registry = corpus_project
    raw = next((root / "raw" / "engineering-sip").rglob("sample.jsonl"))
    raw.write_bytes(b"corrupted")
    plan = Plan(
        schema_version=1,
        inputs=[
            Input(
                asset_id="engineering-sip",
                mode="corpus",
                language="sip",
                language_evidence="fixture",
            )
        ],
    )
    output = tmp_path / "output"
    result = build(plan, catalogue, registry, root, output, "paragraph")
    assert jsonl(output / "sip.jsonl") == []
    assert pq.read_table(output / "sip.parquet").schema == CORPUS_SCHEMA
    assert pq.read_table(output / "sip.parquet").num_rows == 0
    assert result["corpora"]["sip"]["native_grapheme_coverage"] is None
    assert jsonl(output / "review.jsonl")[0]["reasons"] == [
        "missing_or_invalid_acquisition_receipt"
    ]
