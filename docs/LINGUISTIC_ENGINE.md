# Phase 03 native linguistic processing

`lingua-core` is an installable Python package in `packages/lingua_core`. It provides text records, normalization, grapheme iteration, script statistics, vocabulary counting, lexicon and pronunciation schemas, and a configurable transliteration interface. The root workspace installs it in editable mode through uv. Font and checkpoint-tokenizer checks use the optional `qa` extra.

## Unicode behavior

- Preserve the exact original Unicode string and compute a separate NFC value. Canonical composition, decomposition and mark ordering can change code points in the NFC field. Compatibility folding, manual mark stripping, ASCII conversion, and script substitution are outside this normalization. [UAX #15](https://www.unicode.org/reports/tr15/)
- Segment default extended grapheme clusters with `regex` `\X`. A cluster is a text-processing unit. It does not identify a word, syllable, morpheme, or phoneme. [UAX #29](https://www.unicode.org/reports/tr29/)
- Count the UCD Script property per code point, including `Lepc`, `Tibt`, and other scripts. Common, inherited and unknown characters remain visible in the counts, but do not independently trigger mixed-script status. The engine reports the primary Script property and leaves contextual Script_Extensions resolution to consumers. A record's language comes from caller-supplied metadata. The Tibetan script can carry Bhutia, Tibetan, Dzongkha and other languages. [UAX #24](https://www.unicode.org/reports/tr24/)
- Count Unicode punctuation and preserve it in both the original and NFC fields. Keep Tibetan tsheg, nonbreaking tsheg, shad, and nyis shad as distinct code points. The optional vocabulary filter removes only graphemes made entirely of punctuation from counts. [Unicode Chapter 13, Tibetan and Lepcha](https://www.unicode.org/versions/Unicode17.0.0/core-spec/chapter-13/)
- Normalization and grapheme conformance were checked against Unicode 17.0.0. The locked FontTools Script property data uses Unicode 18.0.0. Record both when comparing generated reports across dependency versions.

## CLI

```powershell
$env:UV_CACHE_DIR = Join-Path $PWD '.uv-cache'
uv sync --locked --python 3.12
uv run --locked lingua-core inspect tests/fixtures/lingua_native.jsonl --format jsonl --graphemes
uv run --locked lingua-core vocab tests/fixtures/lingua_native.jsonl --format jsonl
uv run --locked lingua-core coverage tests/fixtures/lingua_native.jsonl --format jsonl --model byt5
uv run --locked lingua-core schema
```

Inspect and coverage accept UTF-8 plain text or JSONL with one object per line. JSONL fields are `text`, optional `language` (ISO 639-3), and optional `source_id`. For plain text use `--language` and `--source-id` to attach declared provenance. Plain-text LF or CRLF frames records and JSONL preserves whitespace inside the text field. Use `-` for standard input. Results are JSONL. Each record defaults to a 256 KiB ceiling. The vocabulary command writes its global counts to temporary SQLite storage and streams results by count and code point order. It counts graphemes, with whitespace omitted. The whitespace-delimited statistic is a mechanical count.

`lingua-core transliterate FILE --scheme PATH --language lep` applies an explicitly supplied scheme to plain text. JSONL input declares language on each record. A scheme includes language, source and target script, evidence, and literal mapping rules. The longest complete grapheme-sequence match wins. Unmapped clusters are reported and preserved verbatim by default, or rejected in strict mode. No language mapping tables ship with the package.

The lexicon schema records language, script, original form, optional glosses and pronunciations, source locator, licence, origin, and validation information. A pronunciation can specify IPA, ASJP or another documented notation. `PronunciationProvider.lookup` returns attested candidates or an empty tuple. Reviewed entries require a review reference. No automatic letter-to-sound implementation is installed.

## Repeat the release-asset checks

```powershell
uv run --locked python scripts/fetch_lingua_qa.py
$env:LINGUA_QA_DIR = Join-Path $PWD 'local_data/phase03'
uv run --locked pytest -q
uv run --locked lingua-core coverage tests/fixtures/lingua_native.jsonl --format jsonl --model trocr --trocr-dir local_data/phase03/trocr
```

The [pinned QA manifest](../configs/lingua_qa_assets.json) lists URLs, byte limits, and SHA-256 values. The helper fetches Unicode conformance files, Noto fonts with their OFL notices, and tokenizer files. All downloaded assets remain in ignored local storage. No model weights are involved. The optional QA tests use `LINGUA_QA_DIR`; they skip when it is absent. The observed run used all assets, passed all 766 grapheme cases and 20,034 NFC cases, and rendered both native-script samples using HarfBuzz and FreeType. Noto Sans Lepcha 2.006 yielded 9 shaped glyphs on a 273 × 121 image. Noto Serif Tibetan 2.103 yielded 9 shaped glyphs on a 320 × 165 image. Both samples passed the character-map and missing-glyph checks and were visually inspected as engineering fixtures. Font files and licence notices are pinned to one Google Fonts commit. [Noto Sans Lepcha](https://github.com/notofonts/lepcha) · [Noto Serif Tibetan](https://github.com/notofonts/tibetan)

| Candidate | Observed on the fixtures |
| --- | --- |
| XLS-R 300M ASR | The base release exposes no native CTC vocabulary. A proposed CTC grapheme inventory built from the two single-script fixtures covered their 4/4 and 8/8 slots and covered 1/8 slots on a separate mixed-script fixture. The first two counts are inventory sanity checks. `--model ctc --labels PATH` accepts a JSON list of NFC grapheme labels. Whitespace is reported separately. |
| ByT5-small MT | The documented UTF-8 byte mapping round-tripped all three strings with zero unknown tokens. The per-record lengths were 28, 30, and 25 bytes, excluding framing tokens. |
| TrOCR-base-printed OCR | The published byte-level BPE vocab and merges at commit `93450be3f1ed40a930690d951ef3932687cc1892` round-tripped all three strings with zero unknown tokens and emitted 27, 26, and 18 tokens, excluding decoder framing. |

These are encoding and rendering checks. They supply no accuracy or linguistic validation evidence. [XLS-R 300M](https://huggingface.co/facebook/wav2vec2-xls-r-300m) · [ByT5 tokenizer documentation](https://huggingface.co/docs/transformers/v5.24.0/en/model_doc/byt5) · [TrOCR tokenizer configuration](https://huggingface.co/microsoft/trocr-base-printed/blob/93450be3f1ed40a930690d951ef3932687cc1892/tokenizer_config.json)

## Corpus evidence and native-speaker review

The Phase 02 ASJP Lepcha and Sikkimese exports were processed as source-labelled comparative wordlists. They produced 39 and 29 framed records respectively, with 56 distinct graphemes in each full export, including metadata lines. Neither contained Lepcha- or Tibetan-script code points. The historical OCR derivative was excluded as native-script evidence because the Phase 02 audit found no Lepcha Unicode characters. The three checked-in strings are explicitly marked engineering fixtures and carry no asserted language identity. Tibetan-script fixtures exercise the script used by Bhutia. BhartiOCR is still subject to source access and item rights.

Native speakers and language specialists must validate:

- Which Lepcha mark combinations, variant spellings and historical forms are valid for the intended community and dataset.
- Bhutia orthographic conventions, stacked-letter examples, tsheg and shad usage, punctuation boundaries, and treatment of code-switched text.
- Word and syllable annotation, spoken pronunciation and dialect variants, IPA and ASJP correspondence, and any grapheme-to-phoneme rules.
- Named transliteration systems, ambiguities, reversibility, and exceptions. Confirm whether mappings are intended for orthography, phonetics, or search.
- Readable Noto placement, printed glyph fidelity, and audit examples for OCR that include actual native-authored sources.

Store validated decisions with their scheme version, evidence and review reference before using them in a linguistic benchmark.
