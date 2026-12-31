# Phase 05 parallel translation corpus

The builder prioritizes Lepcha–English and Bhutia–English. It has separate Lepcha–Hindi and Bhutia–Hindi outputs for authentic future input. It rechecks original payloads against Phase 02 receipts and requires matching acquisition and source language declarations, authentic origin, and training permission. It preserves the exact extracted text and NFC, the asset and source identifiers, both locations and checksums, both licences, and the evidence linking the two texts.

## Discovery and measured outcome

| Lead | Evidence and next gate |
| --- | --- |
| Sikkim Legislative Assembly | The Assembly says its business is translated into Lepcha, Bhutia, Hindi and English, among other languages. No exact aligned release or reuse grant was verified. Ask the Secretariat for the same bill, question or sitting ID, translated versions, column or page links, and written rights. [Assembly language policy](https://www.sikkim.gov.in/departments/sikkim-legislative-assembly/language-used-in-assembly) |
| Sikkim Herald | The publication lists different language editions. The catalogue establishes editions, and article-level equivalence is still unverified. Require publisher-equivalent article IDs or bilingual verification of the actual articles and a scoped reuse grant. [IPR documents](https://ipr.sikkim.gov.in/documents/) |
| COVID-19 Mythbusters | The paper describes a multilingual translation database and English originals. The database host could not be reached during this run. Obtain exact target language rows and translation-specific rights from the authors. [ACL paper](https://aclanthology.org/2022.lrec-1.326/) |
| Historical manuals and dictionaries | Sandberg’s 1895 manual identifies a Lepcha and Sikkim Bhutia example section. This is a review lead for historical forms. Verify the edition, rights, columns and language before extracting examples. The acquired Mainwaring OCR derivative has no Lepcha Unicode and is cleared for local examination. [Sandberg record](https://glottolog.org/resource/reference/id/132805) · [PAHAR scan catalogue](https://pahar.in/item/1895-manual-of-the-sikkim-bhutia-language/) |
| ICU Drenjongke POS corpus | The research paper describes part-of-speech annotation. The local acquisition entry remains blocked pending source rights. Bilingual sentence fields and their alignment remain unverified. [ACL paper](https://aclanthology.org/2020.aacl-srw.9/) |
| OPUS | Four Phase 05 Moses-format API queries returned zero matches for `lep–en`, `sip–en`, `lep–hi` and `sip–hi`. These are query results for those identifiers and preprocessing, with no claim about all corpora. [OPUS API](https://opus.nlpl.eu/opusapi) |

The real run rehashed all three local acquisitions. Both ASJP wordlists contain comparative notation and concept references. The Mainwaring OCR derivative remains diagnostic-only. None supplies eligible sentence translations or native-script term pairs. No new corpus payloads were downloaded.

| Language pair | Machine-aligned | Human-reviewed | Expert-validated | Training candidates |
| --- | ---: | ---: | ---: | ---: |
| Lepcha–English | 0 | 0 | 0 | 0 |
| Bhutia–English | 0 | 0 | 0 | 0 |
| Lepcha–Hindi | 0 | 0 | 0 | 0 |
| Bhutia–Hindi | 0 | 0 | 0 | 0 |

The run also has zero glossary entries and zero rejected pairs. Source-level exclusions are listed separately in `report.json`. Tests exercise populated engineering fixtures in isolated temporary directories. The actual outputs are in `local_data/phase05-verified`.

## Build and review

```powershell
uv run --locked --group corpus python -m lingua_data.parallel build --output local_data/phase05-new
uv run --locked --group corpus python -m lingua_data.parallel queue --database local_data/phase05-new/translation_memory.sqlite --pair lep-eng
uv run --locked --group corpus python -m lingua_data.parallel export --database local_data/phase05-new/translation_memory.sqlite --output local_data/phase05-reviewed
```

Use a new output directory for each build or export. Copy [the input plan](../configs/parallel_inputs.json) to ignored local storage and pass `--plan PATH`. Set `--catalogue`, `--registry` or `--datasets` when using local approved versions.

- A `documents` entry has an ID, source and target asset IDs, language codes, a language-evidence reference, and `match_evidence` with `kind` and `reference`. Supported linkage is a publisher cross-reference, a shared source identifier that establishes translation, or a human-confirmed translation. Shared titles and dates are discovery signals only. Use `source_locator_prefix` and `target_locator_prefix` for attested slices. Two disjoint locator prefixes allow one verified multilingual asset to supply both sides.
- A `bitext` entry has an ID, one asset, explicitly paired source and target columns, source and target language codes, language evidence and publisher pairing evidence. Use `source_language_field` and `target_language_field` when row labels are available, and `key_field` for a shared segment or prompt ID. When a declared label is missing or disagrees, the row enters the issues queue. Only use this path for a release with genuinely paired sentence rows.
- A `glossary` entry uses the same column mapping for attested terms. It also supports `term_kind` (`term` or `named_entity`), `domain`, and an optional `context_field`. Dictionary and glossary rows stay in the glossary table. Each term keeps its own language, exact form, NFC, source evidence, and review state.

Within matched documents, bounded monotone alignment compares paragraphs and then punctuation-delimited sentence candidates. It allows gaps and reports unmatched segments. A slice is limited to 128 units and 512 KiB per document side. Character-level signals use non-whitespace grapheme length and decimal-number multisets independent of digit script. Spelled-out numbers, units, dates and different grouping conventions need review. Named-entity checks use attested glossary forms and Unicode boundaries. If no matching glossary entry was available, the result is `not_evaluated`. The text gate requires letters in the expected script and rejects common encoding defects. Bhutia identity additionally depends on source evidence and matching language labels where available.

Each aligned pair stores a method, uncertainty flags and numeric heuristic scores where applicable. These are uncalibrated alignment signals. Publisher-paired rows have a null numeric score. Multilingual embeddings were excluded because suitability for both target languages was not established. No translation-generating model was used. Exact pair duplicates are identified by language direction plus NFC and collapsed whitespace on both sides. Their additional provenance remains in the issues queue.

Reviewers inspect source locations, language identity, adequacy, omissions, boundary grouping, spelling, names and numbers. Run `review --database PATH pair PAIR_ID --reviewer PSEUDONYM --evidence REFERENCE --decision human_reviewed`. Use `expert_validated` only after a separate qualified reviewer attests validation. A rejected pair is omitted from candidate exports. Review state and evidence are appended to the database history. Corrections require a new source-backed record or acquisition rather than overwriting original text. Terms follow the same workflow using `term TERM_ID`. The `lookup` command finds reviewed translations by normalized source text and direction.

Every direction has separate JSONL files for machine-aligned, human-reviewed, expert-validated and rejected pairs, plus a dataset card. Training candidates contain human-reviewed and expert-validated pairs. Exports retain per-side redistribution permissions and are local. Split construction and training are outside this phase. [Prioritized contribution plan](TRANSLATION_CONTRIBUTION_PLAN.md)
