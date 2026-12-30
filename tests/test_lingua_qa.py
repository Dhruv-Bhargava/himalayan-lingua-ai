"""Official conformance and release-asset checks, enabled with LINGUA_QA_DIR."""

import os
from pathlib import Path

import pytest
import unicodedata2 as ucd
from lingua_core.batch import read_records
from lingua_core.coverage import load_trocr_bpe, trocr_coverage
from lingua_core.render import render_sample
from lingua_core.text import graphemes

FIXTURES = Path(__file__).parent / "fixtures" / "lingua_native.jsonl"


@pytest.fixture(scope="module")
def qa():
    value = os.getenv("LINGUA_QA_DIR")
    if value is None:
        pytest.skip("Set LINGUA_QA_DIR to the Phase 03 release assets")
    return Path(value)


def test_uax29_grapheme_break_conformance(qa):
    rows = 0
    with (qa / "ucd" / "GraphemeBreakTest.txt").open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            tokens = line.partition("#")[0].split()
            if not tokens:
                continue
            expected = []
            for boundary, value in zip(tokens[::2], tokens[1::2], strict=False):
                character = chr(int(value, 16))
                if boundary == "÷":
                    expected.append(character)
                else:
                    expected[-1] += character
            assert list(graphemes("".join(expected))) == expected, (
                f"GraphemeBreakTest line {number}"
            )
            rows += 1
    assert rows > 700


def test_uax15_nfc_conformance(qa):
    rows = 0
    with (qa / "ucd" / "NormalizationTest.txt").open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            data = line.partition("#")[0].strip()
            if not data or data.startswith("@"):
                continue
            columns = data.split(";")[:5]
            c1, c2, c3, c4, c5 = (
                "".join(chr(int(value, 16)) for value in column.split())
                for column in columns
            )
            assert [ucd.normalize("NFC", text) for text in (c1, c2, c3, c4, c5)] == [
                c2,
                c2,
                c2,
                c4,
                c4,
            ], f"NormalizationTest line {number}"
            rows += 1
    assert rows > 19000


def test_checkpoint_trocr_bpe_has_exact_fixture_roundtrips(qa):
    tokenizer = load_trocr_bpe(qa / "trocr" / "vocab.json", qa / "trocr" / "merges.txt")
    assert tokenizer.token_to_id("<unk>") is not None
    with FIXTURES.open("rb") as stream:
        for record in read_records(stream, format="jsonl"):
            result = trocr_coverage(record.nfc, tokenizer)
            assert result["unknown_tokens"] == 0
            assert result["exact_roundtrip"]


@pytest.mark.parametrize(
    ("fixture_index", "folder", "filename"),
    [
        (0, "lepcha", "NotoSansLepcha-Regular.ttf"),
        (1, "tibetan", "NotoSerifTibetan.ttf"),
    ],
)
def test_noto_renders_fixture_using_complex_layout(
    qa, tmp_path, fixture_index, folder, filename
):
    with FIXTURES.open("rb") as stream:
        text = list(read_records(stream, format="jsonl"))[fixture_index].nfc
    output = tmp_path / "sample.png"
    result = render_sample(text, qa / "fonts" / folder / filename, output)
    assert result["layout"] == "HarfBuzz+FreeType"
    assert result["ink_pixels"] > 100
    assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
