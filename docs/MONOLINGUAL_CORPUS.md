# Phase 04 monolingual corpus construction

Phase 04 reads the Phase 02 acquisition catalogue and local receipts. The build rechecks each file's byte length and SHA-256 against its receipt before reading text. The [input plan](../configs/corpus_inputs.json) records the purpose and language evidence for each asset.

## Run

```powershell
$env:UV_CACHE_DIR = Join-Path $PWD '.uv-cache'
uv sync --locked --python 3.12 --group corpus
uv run --locked python -m lingua_data.corpus --output local_data/phase04-new
```

The default unit is a punctuation-delimited sentence candidate. Use `--unit paragraph` for coarser passages. The default plan is `configs/corpus_inputs.json`. To add an approved asset, update a copy of the plan and pass `--plan PATH`. An asset must have an approved catalogue entry and a valid receipt under `--datasets`. Use `--catalogue PATH` for local approval decisions. Every run requires a new output directory. Outputs are staged on the same filesystem and published together after successful completion. Keep output directories under ignored local storage.

## Sources and extraction

| Format | Processing |
| --- | --- |
| PDF | pdfplumber checks one numbered page at a time and releases cached page layout. Paragraphs follow extracted blank lines. A page with no extractable text and a raster image covering at least 55% of the page is flagged for OCR. Image-heavy pages with text are flagged as possible OCR layers. Blank or vector-only pages can also require inspection. The engine does not execute OCR. Tiled and rotated scans can evade the raster-area heuristic. |
| HTML | BeautifulSoup reads local snapshots without running scripts. It removes common navigation and hidden elements, prefers main or article content, and preserves block text and the closest HTML language tag. One document is capped at 8 MiB. |
| Text and structured data | TXT uses blank-line paragraphs in corpus mode and physical lines for reference and diagnostic audits. CSV, TSV and JSONL stream records. JSON array input is capped at 8 MiB. PyArrow reads selected Parquet columns in batches of up to 64 rows and enforces a 64 MiB uncompressed selected-column budget per row group. A plan can specify `text_field` and an optional `language_field`. |

Input lines and CSV rows have a 256 KiB limit. Oversized extracted passages are queued. The PDF reader caps source files at 128 MiB and processes one page layout at a time. Parquet output flushes at 128 rows or roughly 2 MiB of original and normalized text. SQLite keeps the deduplication index and vocabulary counts on disk. The pipeline runs serially by default. No model or network access is used by the build itself. [pdfplumber page API](https://github.com/jsvine/pdfplumber#the-pdfplumberpage-class) · [PyArrow ParquetFile API](https://arrow.apache.org/docs/python/generated/pyarrow.parquet.ParquetFile.html)

## Eligibility and review

- **Reference mode** audits lexicons and comparative notation. It produces source-level findings.
- **Diagnostic mode** audits approved local-review inputs, including machine OCR derivatives. It produces OCR and correction findings.
- **Corpus mode** requires an authentic asset, training permission in both the current catalogue and receipt, a declared target language that agrees with the registry and acquisition, and a documented language-evidence reference. An available document or row language label must agree. A Tibetan-script sequence alone gives no evidence that the record is Bhutia.
- Flags for replacement characters, private-use characters, PDF CID placeholders and unexpected controls send passages for review. Off-script PDF text is flagged for inspection of the document language or font mapping. These are diagnostic signals. Review can establish whether the cause was a legacy encoding, language mismatch, or an extraction defect.
- NFC preserves the original extracted string in a separate field. Sentence candidates split on selected punctuation while retaining the original symbols and whitespace, including tsheg and shad. The heuristic can split abbreviations and requires native-speaker review for sentence boundaries.
- Exact duplicates use NFC and collapsed whitespace for comparison. Near duplicates use Jaccard similarity of grapheme trigram sets at 0.80 for records of 12–1,024 graphemes. The first accepted passage within each language is retained. Review rows record which passage was kept.
- Accepted records are exported as bronze and unreviewed and appear in the expert review queue. The pipeline provides no gold promotion. Export files and review queues stay local and each record carries its redistribution permission.

## Outputs and measured result

The verified run is in `local_data/phase04-verified/`. It includes `lep.jsonl`, `lep.parquet`, `sip.jsonl`, `sip.parquet`, both `*.vocab.jsonl` inventories, `report.json`, and `review.jsonl`. JSONL and Parquet use the same record fields, including original and normalized text, language and reported label, asset and source URLs, source page and locator, checksum, licence, review status, and processing version.

| Verified Phase 02 input | Pieces audited | Native-script letters | Corpus rows | Finding |
| --- | ---: | ---: | ---: | --- |
| ASJP Lepcha | 39 | 0 | 0 | Comparative Latin-script notation. Keep as reference. |
| ASJP Sikkimese | 29 | 0 | 0 | Comparative Latin-script notation. Keep as reference. |
| Mainwaring dictionary OCR text | 72,854 | 0 | 0 | The derivative has no Lepcha letters. Obtain access to eligible source pages, then use native-script OCR with human correction or transcribe the relevant pages manually. |

Both exports contain **0 eligible records and 0 native grapheme types**. Corpus native-grapheme coverage is undefined with no rows and is stored as `null`. The denominator for future runs is all non-whitespace graphemes in retained records, including punctuation. The source report also provides native-letter share among recognized script letters. The review queue contains 3 source-level items. No acquired PDF was available for page-level diagnostics. Engineering tests exercised text-bearing and scanned PDF pages, structured and HTML extraction, accepted rows for both languages, and rejection of Tibetan-labelled rows from the Bhutia corpus.

BhartiOCR remains subject to repository access and item rights. Additional eligible native-authored PDFs, HTML snapshots or structured text with documented language evidence are required to populate either corpus. The current run used only the three existing Phase 02 payloads.
