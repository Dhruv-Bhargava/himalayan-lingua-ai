import io
import json
from pathlib import Path

import pytest
from lingua_core import (
    TextRecord,
    graphemes,
    script_counts,
    text_statistics,
    vocabulary,
)
from lingua_core.batch import corpus_vocabulary, read_records
from lingua_core.cli import main
from lingua_core.coverage import byt5_coverage, ctc_coverage
from lingua_core.lexicon import LexiconEntry
from lingua_core.transliteration import MappingScheme, TableTransliterator
from pydantic import ValidationError

FIXTURES = Path(__file__).parent / "fixtures" / "lingua_native.jsonl"


def engineering_records():
    with FIXTURES.open("rb") as stream:
        return tuple(read_records(stream, format="jsonl"))


def test_original_text_and_tibetan_canonical_normalization():
    original = "\u0f40\u0f73\u0f0b\u0f0c\u0f0d\u0f0e"
    record = TextRecord(text=original)
    assert record.text == original
    assert record.nfc == "\u0f40\u0f71\u0f72\u0f0b\u0f0c\u0f0d\u0f0e"
    assert text_statistics(record.nfc)["punctuation"] == dict.fromkeys(original[2:], 1)
    assert record.language is None


def test_extended_grapheme_clusters_keep_native_marks_and_stacks():
    lepcha = "\u1c00\u1c26\u1c2d"
    tibetan = "\u0f66\u0f90\u0f72"
    assert list(graphemes(lepcha + tibetan + "\u0f0b")) == [lepcha, tibetan, "\u0f0b"]
    assert list(graphemes("👩\u200d🔬e\u0301")) == ["👩\u200d🔬", "e\u0301"]


def test_script_properties_do_not_infer_language():
    assert script_counts("\u1c00\u1c26A,.") == {"Latn": 1, "Lepc": 2, "Zyyy": 2}
    assert script_counts("\u1c4a") == {"Zzzz": 1}  # Unassigned within the Lepcha block.
    for language in ("sip", "bod", "dzo", None):
        item = TextRecord(text="\u0f40\u0f0b.", language=language)
        assert text_statistics(item.nfc)["scripts"] == ["Tibt"]
        assert item.language == language
    info = text_statistics(engineering_records()[-1].nfc)
    assert info["scripts"] == ["Latn", "Lepc", "Tibt"]
    assert info["mixed_script"]
    assert not text_statistics("... 👩")["mixed_script"]


def test_vocabulary_policy_excludes_only_punctuation_tokens_when_requested():
    text = "\u1c00\u1c26 \u1c00\u1c26\u0f0b\u0f0c\u0f0d"
    assert vocabulary([text])["\u0f0c"] == 1
    assert vocabulary([text], include_punctuation=False) == {"\u1c00\u1c26": 2}
    assert text.endswith("\u0f0b\u0f0c\u0f0d")


def test_bounded_reader_and_disk_backed_counts():
    records = read_records(io.BytesIO(b"first\nabcdef\n"), format="text", max_bytes=5)
    assert next(records).text == "first"
    with pytest.raises(ValueError, match="Record 2 exceeds"):
        next(records)
    records = read_records(io.BytesIO(b"x\r\nx y\nz"), format="text", max_bytes=3)
    assert list(corpus_vocabulary(records)) == [("x", 2), ("y", 1), ("z", 1)]
    records = read_records(io.BytesIO(b"x\ry\r"), format="text")
    assert next(records).text == "x\ry\r"


def evidence(**kwargs):
    return dict(
        {
            "source_id": "unit-tests",
            "locator": "fixture",
            "licence": "fixture",
            "origin": "engineering-fixture",
        },
        **kwargs,
    )


def test_lexicon_requires_provenance_and_keeps_declared_language():
    data = {
        "language": "sip",
        "script": "Tibt",
        "original_form": "\u0f40\u0f73",
        "evidence": evidence(),
    }
    entry = LexiconEntry.model_validate(data)
    assert entry.language == "sip"
    assert entry.nfc_form != entry.original_form
    assert entry.pronunciations == ()
    with pytest.raises(ValidationError, match="review reference"):
        LexiconEntry.model_validate(
            {**data, "evidence": evidence(status="provisional")}
        )


def test_literal_transliteration_prefers_longest_complete_mapping():
    scheme = {
        "name": "engineering symbols",
        "language": "lep",
        "source_script": "Lepc",
        "target_script": "Latn",
        "evidence": evidence(),
    }
    rules = [
        {"source": "\u1c00", "replacement": "X"},
        {"source": "\u1c00\u1c01", "replacement": "Y"},
    ]
    converter = TableTransliterator(
        MappingScheme.model_validate({**scheme, "rules": rules})
    )
    original_cluster = "\u1c00\u1c26"
    result = converter.transliterate("\u1c00\u1c01" + original_cluster)
    assert result.text == "Y" + original_cluster
    assert result.unmapped == (original_cluster,)
    strict = TableTransliterator(
        MappingScheme.model_validate({**scheme, "rules": rules, "unknown": "error"})
    )
    with pytest.raises(ValueError, match="Unmapped grapheme"):
        strict.transliterate(original_cluster)
    with pytest.raises(ValidationError, match="collide"):
        MappingScheme.model_validate(
            {
                **scheme,
                "rules": [
                    {"source": "é", "replacement": "1"},
                    {"source": "e\u0301", "replacement": "2"},
                ],
            }
        )


def test_candidate_ctc_and_byt5_coverage():
    labels = set(vocabulary(["\u1c00\u1c26\u0f40\u0f0b"]))
    assert ctc_coverage("\u1c00\u1c26 \u0f40\u0f0d", labels) == {
        "grapheme_slots": 3,
        "covered_slots": 2,
        "unknown_graphemes": ["\u0f0d"],
        "whitespace_graphemes": 1,
    }
    for record in engineering_records():
        result = byt5_coverage(record.nfc)
        assert result == {
            "tokens": len(record.nfc.encode("utf-8")),
            "unknown_tokens": 0,
            "exact_roundtrip": True,
        }


def test_inspect_jsonl_cli_roundtrip(capsys):
    assert main(["inspect", str(FIXTURES), "--format", "jsonl", "--graphemes"]) == 0
    output = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [item["original"] for item in output] == [
        item.text for item in engineering_records()
    ]
    assert all(item["language"] is None for item in output)
    assert output[-1]["statistics"]["mixed_script"]
