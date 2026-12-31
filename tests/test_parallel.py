import hashlib
import json

import pytest
from pydantic import ValidationError

from lingua_data.acquisition.policy import Asset
from lingua_data.acquisition.store import identity
from lingua_data.discovery.cli import DEFAULT_REGISTRY, read_registry
from lingua_data.parallel.align import align, entity_checks, metrics, profile
from lingua_data.parallel.cli import main
from lingua_data.parallel.inputs import Documents
from lingua_data.parallel.memory import open_memory


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_document_match_needs_nontitle_evidence():
    metadata = {
        "kind": "documents",
        "id": "test",
        "source_asset": "source",
        "target_asset": "target",
        "source_language": "lep",
        "target_language": "eng",
        "language_evidence": "fixture",
    }
    with pytest.raises(ValidationError):
        Documents.model_validate(metadata)
    with pytest.raises(ValidationError):
        Documents.model_validate(
            {**metadata, "match_evidence": {"kind": "same_title", "reference": "Title"}}
        )
    common = {
        **metadata,
        "target_asset": "source",
        "match_evidence": {
            "kind": "human_confirmed_translation",
            "reference": "fixture review",
        },
    }
    with pytest.raises(ValidationError, match="disjoint"):
        Documents.model_validate(
            {
                **common,
                "source_locator_prefix": "page:1",
                "target_locator_prefix": "page:1/paragraph:2",
            }
        )
    assert (
        Documents.model_validate(
            {
                **common,
                "source_locator_prefix": "page:1",
                "target_locator_prefix": "page:2",
            }
        ).target_locator_prefix
        == "page:2"
    )


def test_monotone_alignment_uses_number_anchors_and_reports_gaps():
    result = align(
        ["first item 12", "middle item 98", "last item 37"],
        ["entry one 12", "entry final 37"],
    )
    assert [(source, target) for source, target, _, _ in result] == [
        (0, 0),
        (1, None),
        (2, 1),
    ]
    assert result[0][2] > 0
    assert align(["alpha", "bravo"], ["charm", "dance"])[0][3]


def test_decimal_counts_length_and_attested_entity_checks():
    assert metrics(profile("᱄᱇ ༤༧ ४७"), profile("47 47 47"))["number_status"] == "match"
    assert metrics(profile("ཀ ༡༢"), profile("Item 13."))["number_status"] == "mismatch"
    assert metrics(profile("ཀ"), profile("A longer candidate."))["length_outlier"]
    terms = [{"term_id": "fixture", "source_term": "ཀཁ", "target_term": "Example"}]
    assert entity_checks("ཀཁ་", "Example.", terms)["status"] == "match"
    assert entity_checks("ཀཁ་", "Examples.", terms)["status"] == "mismatch"
    assert entity_checks("ཀཁི", "Different.", terms)["status"] == "not_evaluated"


@pytest.fixture
def workspace(tmp_path):
    root = tmp_path / "datasets"
    manifests = root / "manifests" / "acquisition"
    manifests.mkdir(parents=True)
    template = read_registry(DEFAULT_REGISTRY)[0]
    entries = [
        (
            "parallel",
            "jsonl",
            ("sip", "eng"),
            [
                {"left": "ཀཁ་ ༡༢།", "right": "Example 12.", "lang": "sip"},
                {"left": "  ཀཁ་ ༡༢། ", "right": "Example 12.", "lang": "sip"},
                {"left": "ཀཁ་ ༡༣།", "right": "Example 13.", "lang": "bo-Tibt"},
                {"left": "ཀཁ་ ༡༤།", "right": "Different 14.", "lang": "sip"},
            ],
        ),
        ("terms", "jsonl", ("sip", "eng"), [{"left": "ཀཁ", "right": "Example"}]),
        ("doc-left", "txt", ("lep",), "ᰀᰦᰂ ᱁᱂᰻\n\nᰀᰃᰄ ᱃᱄᰻"),
        ("doc-right", "txt", ("eng",), "Entry 12.\n\nItem 34."),
    ]
    assets, registry = [], []
    for name, ext, languages, content in entries:
        asset = Asset(
            id=name,
            source_id=name,
            filename=f"fixture.{ext}",
            format=ext,
            revision="fixture",
            languages=languages,
            origin="authentic",
            url=f"https://example.org/{name}.{ext}",
            approved=True,
            licence="CC0-1.0",
            rights_evidence="Engineering-only fixture",
            training="allowed",
            redistribution="allowed",
        )
        raw = (
            "".join(json.dumps(item) + "\n" for item in content).encode()
            if ext == "jsonl"
            else content.encode()
        )
        sha = hashlib.sha256(raw).hexdigest()
        path = root / "raw" / name / sha / asset.filename
        path.parent.mkdir(parents=True)
        path.write_bytes(raw)
        receipt = {
            "schema_version": 1,
            "asset_id": name,
            "identity": identity(asset),
            "sha256": sha,
            "bytes": len(raw),
            "source_url": asset.url,
            "downloaded_at": "fixture",
            "licence": asset.licence,
            "rights_evidence": asset.rights_evidence,
            "training": asset.training,
            "redistribution": asset.redistribution,
        }
        (manifests / f"{name}.json").write_text(json.dumps(receipt), encoding="utf-8")
        registry.append(
            {
                **template,
                "id": name,
                "url": asset.url,
                "languages": list(languages),
                "access": "immediately downloadable",
            }
        )
        assets.append(asset.model_dump())
    config = tmp_path / "catalogue.json"
    config.write_text(
        json.dumps({"schema_version": 1, "assets": assets}), encoding="utf-8"
    )
    registry_path = tmp_path / "registry.json"
    registry_path.write_text(
        json.dumps({"schema_version": 1, "sources": registry}), encoding="utf-8"
    )
    row_defaults = {
        "source_language": "sip",
        "target_language": "eng",
        "language_evidence": "fixture only",
        "source_field": "left",
        "target_field": "right",
        "evidence": "paired fixture fields",
    }
    plan = tmp_path / "plan.json"
    plan.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "inputs": [
                    {
                        **row_defaults,
                        "kind": "bitext",
                        "id": "pairs",
                        "asset": "parallel",
                        "source_language_field": "lang",
                    },
                    {
                        **row_defaults,
                        "kind": "glossary",
                        "id": "terms",
                        "asset": "terms",
                        "term_kind": "named_entity",
                    },
                    {
                        "kind": "documents",
                        "id": "doc-pair",
                        "source_language": "lep",
                        "target_language": "eng",
                        "source_asset": "doc-left",
                        "target_asset": "doc-right",
                        "language_evidence": "fixture only",
                        "match_evidence": {
                            "kind": "shared_source_identifier",
                            "reference": "two fixture counterparts",
                        },
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    return root, config, registry_path, plan


def test_end_to_end_corpus_review_and_training_exports(workspace, tmp_path, capsys):
    root, catalogue, registry, plan = workspace
    output = tmp_path / "out"
    run = [
        "build",
        "--datasets",
        str(root),
        "--catalogue",
        str(catalogue),
        "--registry",
        str(registry),
        "--plan",
        str(plan),
        "--output",
        str(output),
    ]
    assert main(run) == 0
    database = output / "translation_memory.sqlite"
    probe = json.loads((output / "report.json").read_text(encoding="utf-8"))
    assert probe["pairs"]["sip-eng"]["machine_aligned"] == 2
    assert probe["pairs"]["lep-eng"]["machine_aligned"] == 2
    assert probe["pairs"]["lep-hin"]["machine_aligned"] == 0
    assert probe["issue_counts"] == {
        "duplicate_pair": 1,
        "language_label_conflict_or_missing": 1,
    }
    assert probe["glossary"]["machine_aligned"] == 1
    rows = read_jsonl(output / "sip-eng" / "machine_aligned.jsonl")
    assert {p["checks"]["named_entities"]["status"] for p in rows} == {
        "match",
        "mismatch",
    }
    assert all(p["alignment"]["score"] is None for p in rows)
    aligned = read_jsonl(output / "lep-eng" / "machine_aligned.jsonl")
    assert all(p["alignment"]["paragraph_score"] >= 0 for p in aligned)
    assert all(p["provenance"]["source"]["input_sha256"] for p in aligned)
    assert read_jsonl(output / "sip-eng" / "training_candidates.jsonl") == []

    chosen = next(
        row for row in rows if row["checks"]["named_entities"]["status"] == "match"
    )
    reference = ["review", "--database", str(database), "pair", chosen["pair_id"]]
    assert (
        main(
            [
                *reference,
                "--reviewer",
                "first",
                "--evidence",
                "fixture review",
                "--decision",
                "expert_validated",
            ]
        )
        == 1
    )
    assert (
        main(
            [
                *reference,
                "--reviewer",
                "first",
                "--evidence",
                "fixture review",
                "--decision",
                "human_reviewed",
            ]
        )
        == 0
    )
    assert (
        main(
            [
                *reference,
                "--reviewer",
                "FIRST",
                "--evidence",
                "fixture review",
                "--decision",
                "expert_validated",
            ]
        )
        == 1
    )
    assert (
        main(
            [
                *reference,
                "--reviewer",
                "second",
                "--evidence",
                "fixture expert",
                "--decision",
                "expert_validated",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert (
        main(
            [
                "lookup",
                "--database",
                str(database),
                "--pair",
                "sip-eng",
                "--text",
                chosen["source_text"],
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["review_status"] == "expert_validated"

    snapshot = tmp_path / "export"
    assert main(["export", "--database", str(database), "--output", str(snapshot)]) == 0
    assert read_jsonl(snapshot / "sip-eng" / "expert_validated.jsonl") == read_jsonl(
        snapshot / "sip-eng" / "training_candidates.jsonl"
    )
    with open_memory(database) as db:
        assert db.execute("SELECT COUNT(*) FROM reviews").fetchone()[0] == 2
    assert main(run) == 1


def test_corrupt_receipts_block_publisher_rows(workspace, tmp_path):
    root, catalogue, registry, plan = workspace
    next((root / "raw" / "parallel").rglob("fixture.jsonl")).write_bytes(b"changed")
    output = tmp_path / "out"
    assert (
        main(
            [
                "build",
                "--datasets",
                str(root),
                "--catalogue",
                str(catalogue),
                "--registry",
                str(registry),
                "--plan",
                str(plan),
                "--output",
                str(output),
            ]
        )
        == 0
    )
    assert read_jsonl(output / "sip-eng" / "machine_aligned.jsonl") == []
    assert read_jsonl(output / "review-issues.jsonl")[0]["reason"] == "input_blocked"
