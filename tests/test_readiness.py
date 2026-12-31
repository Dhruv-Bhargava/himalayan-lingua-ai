import json
import random
import sqlite3
from collections import Counter
from contextlib import closing

import pytest

from lingua_data.acquisition.policy import Asset
from lingua_data.acquisition.store import identity
from lingua_data.discovery.cli import DEFAULT_REGISTRY, read_registry
from lingua_data.readiness import grouping
from lingua_data.readiness.__main__ import main
from lingua_data.readiness.intake import lines
from lingua_data.readiness.model import Candidate, annotation_review, digest, file_hash
from lingua_data.readiness.release import verify


def write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content), encoding="utf-8")


def jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def fixture_asset(tmp_path, source_template, index, training="allowed"):
    name = f"fixture-{index}"
    asset = Asset(
        id=name,
        source_id=name,
        filename="fixture.txt",
        format="txt",
        revision="isolated-test",
        languages=("sip",),
        origin="authentic",
        url=f"https://example.org/{name}/fixture.txt",
        approved=True,
        licence="isolated test scope",
        rights_evidence="isolated test evidence",
        training=training,
        redistribution="prohibited",
    )
    root = tmp_path / "datasets"
    staging = root / "raw" / name / "scratch.txt"
    write(staging, {"engineering": name})
    sha = file_hash(staging)
    raw = staging.parent / sha / asset.filename
    raw.parent.mkdir()
    staging.rename(raw)
    receipt = {
        "schema_version": 1,
        "asset_id": name,
        "identity": identity(asset),
        "bytes": raw.stat().st_size,
        "sha256": sha,
        "downloaded_at": "isolated-test",
        "source_url": asset.url,
        "licence": asset.licence,
        "rights_evidence": asset.rights_evidence,
        "training": asset.training,
        "redistribution": asset.redistribution,
    }
    write(root / "manifests" / "acquisition" / f"{name}.json", receipt)
    registry = {
        **source_template,
        "id": name,
        "url": asset.url,
        "languages": ["sip"],
        "access": "immediately downloadable",
    }
    return (
        asset.model_dump(),
        registry,
        {
            "asset_id": name,
            "sha256": sha,
            "locator": "row:1",
            "language": "sip",
        },
    )


def vote(record, role, **overrides):
    return {
        "reviewer": role + "-fixture",
        "role": role,
        "reference": "test-only review",
        "decision": "approve",
        "annotation_sha256": record.annotation_sha256,
        **overrides,
    }


def test_release_grouping_integrity_and_withdrawal(tmp_path):
    assets, sources, payload, reviews = [], [], [], []
    template = read_registry(DEFAULT_REGISTRY)[0]
    # Deterministic glyph runs are engineering inputs scoped to this temporary test.
    alphabet = [chr(point) for point in range(0x0F40, 0x0F69) if point != 0x0F48]
    for index in range(11):
        asset, src, meta = fixture_asset(
            tmp_path,
            template,
            index,
            training="review-required" if index == 9 else "allowed",
        )
        assets.append(asset)
        sources.append(src)
        if index == 10:
            new_source = meta
            continue
        text = "".join(random.Random(index).sample(alphabet, 34)) + "\u0f0d"
        record = Candidate(
            id=f"fixture-record-{index}",
            language="sip",
            modality="monolingual",
            script="Tibt",
            origin="authentic",
            text=text,
            original_text=text,
            sources=[meta],
            language_evidence="test-only attestation",
            unit="sentence",
            groups={"family": ["paired-fixtures"]} if index in {0, 1} else {},
        )
        payload.append(record.model_dump())
        reviews.append(
            {
                "binding": record.binding,
                "votes": [vote(record, "reviewer"), vote(record, "expert")],
                "evaluation_reference": "fixture evaluation grant"
                if index < 9
                else None,
                "cloud_reference": "fixture private processor grant"
                if index % 2 == 0
                else None,
            }
        )
    duplicate = Candidate.model_validate({**payload[2], "id": "fixture-duplicate"})
    payload.append(duplicate.model_dump())
    catalogue, registry = tmp_path / "catalogue.json", tmp_path / "registry.json"
    write(catalogue, {"schema_version": 1, "assets": assets})
    write(registry, {"schema_version": 1, "sources": sources})
    dataset = tmp_path / "input.jsonl"
    ledger = tmp_path / "review.jsonl"
    jsonl(dataset, payload)
    with dataset.open("a", encoding="utf-8") as stream:
        stream.write("{invalid-json}\n")
    jsonl(ledger, reviews)
    args = [
        "build",
        "--datasets",
        str(tmp_path / "datasets"),
        "--catalogue",
        str(catalogue),
        "--registry",
        str(registry),
        "--input",
        str(tmp_path / "datasets"),
        "--records",
        str(dataset),
        "--reviews",
        str(ledger),
        "--index-mib",
        "16",
        "--max-mib",
        "4",
    ]
    out = tmp_path / "version-one"
    assert main([*args, "--output", str(out)]) == 0
    info = json.loads((out / "report.json").read_bytes())
    assert len(info["receipts"]) == 11 and all(
        r["status"] == "verified" for r in info["receipts"]
    )
    assert info["schema_issues"] == {"invalid_json_row": 1}
    assert info["duplicates"]["exact_duplicate_records"] == 1
    assert info["exclusions"]["licence_training_permission_missing"] == 1
    local = out / "data" / "local"
    manifest = local / "sip" / "monolingual"
    rows = [row for path in sorted(manifest.glob("*.jsonl")) for row in lines(path)]
    assert {row["split"] for row in rows} == {"train", "validation", "test"}
    assert all(row["tier"] == "Gold" for row in rows)
    related = [
        row for row in rows if row["id"] in {"fixture-record-0", "fixture-record-1"}
    ]
    assert len(related) == 2 and len({row["group_id"] for row in related}) == 1
    assert all(
        row["cloud_reference"]
        for path in (out / "data" / "cloud" / "sip" / "monolingual").glob("*.jsonl")
        for row in lines(path)
    )
    lock = verify(out)
    repeated = tmp_path / "same"
    assert main([*args, "--output", str(repeated)]) == 0
    assert verify(repeated)["content_sha256"] == lock["content_sha256"]
    next_version = tmp_path / "version-two"
    assert main([*args, "--previous", str(out), "--output", str(next_version)]) == 0
    assert (
        verify(next_version)["files"]["data/local/evaluation.lock.json"]
        == lock["files"]["data/local/evaluation.lock.json"]
    )
    held_out = next(row for row in rows if row["split"] == "test")
    replacement = (
        held_out["text"][:-2] + ("ཨ" if held_out["text"][-2] != "ཨ" else "ཧ") + "།"
    )
    novel = Candidate(
        id="new-source-near-prior-evaluation",
        language="sip",
        modality="monolingual",
        script="Tibt",
        origin="authentic",
        text=replacement,
        sources=[new_source],
        language_evidence="test-only attestation",
        unit="sentence",
    )
    jsonl(dataset, [novel.model_dump()])
    jsonl(ledger, [{"binding": novel.binding, "votes": [vote(novel, "reviewer")]}])
    inherited = tmp_path / "version-with-near-match"
    assert main([*args, "--previous", str(out), "--output", str(inherited)]) == 0
    inherited_report = json.loads((inherited / "report.json").read_bytes())
    assert inherited_report["near_duplicate_joins"]["near_text_edges"] >= 1
    assert not list(
        lines(inherited / "data" / "local" / "sip" / "monolingual" / "train.jsonl")
    )
    jsonl(ledger, [{"binding": rows[0]["binding"], "withdrawn": True}])
    assert main(["verify", str(out), "--reviews", str(ledger)]) == 1
    with (manifest / "test.jsonl").open("a", encoding="utf-8") as stream:
        stream.write("{}\n")
    with pytest.raises(ValueError, match="integrity mismatch"):
        verify(out)


def test_expert_review_and_independent_adjudication():
    record = Candidate(
        id="fixture",
        language="sip",
        modality="monolingual",
        script="Tibt",
        origin="authentic",
        text="ཀཱི།",
        votes=[
            vote(
                Candidate(
                    id="fixture",
                    language="sip",
                    modality="monolingual",
                    script="Tibt",
                    origin="authentic",
                    text="ཀཱི།",
                ),
                "reviewer",
            )
        ],
    )
    assert annotation_review(record, []) == ("Silver", "single_review")
    approved = record.model_copy(
        update={
            "votes": [
                *record.votes,
                type(record.votes[0]).model_validate(vote(record, "expert")),
            ]
        }
    )
    assert annotation_review(approved, []) == ("Gold", "agreed")
    disagreed = record.model_copy(
        update={
            "votes": [
                *record.votes,
                type(record.votes[0]).model_validate(
                    vote(
                        record,
                        "expert",
                        annotation_sha256=digest("other fixture label"),
                    )
                ),
            ]
        }
    )
    adjudicator = type(record.votes[0]).model_validate(vote(record, "adjudicator"))
    assert annotation_review(disagreed, []) == ("Bronze", "disagreement_or_nonapproval")
    assert annotation_review(disagreed, [adjudicator]) == ("Silver", "adjudicated")


def test_transitive_speaker_document_and_near_text_group():
    with closing(sqlite3.connect(":memory:")) as db:
        grouping.init(db)
        counts = Counter()
        source_text = "ཀཁགངཅཆཇཉཊཋཌཎཏཐདནཔཕབམཙཚཛཝཞཟའཡརལཤཥསཧ"
        variants = [
            (source_text, {"speaker": ["speaker-reference"]}),
            (
                "ཇ་ཅ།",
                {"speaker": ["speaker-reference"], "session": ["session-reference"]},
            ),
            (
                "ག་ཁ།",
                {"session": ["session-reference"], "document": ["document-reference"]},
            ),
            (
                "བ་ལ།",
                {"document": ["document-reference"], "family": ["family-reference"]},
            ),
            ("ར་ཙ།", {"family": ["family-reference"]}),
            (source_text[:-1] + "ཨ", {}),
            ("ང་ན།", {}),
        ]
        for idx, (text, groups) in enumerate(variants, 1):
            record = Candidate(
                id=f"fixture-{idx}",
                language="sip",
                script="Tibt",
                modality="monolingual",
                origin="authentic",
                text=text,
            )
            grouping.add(db, idx, record, {"groups": groups, "features": {}}, counts)
        assert len({grouping.root(db, node) for node in range(1, 7)}) == 1
        assert grouping.root(db, 7) != grouping.root(db, 1)
        assert counts["near_text_edges"] == 1
