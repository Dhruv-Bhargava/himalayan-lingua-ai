# Phase 09 dataset validation and releases

Use this workflow to audit the data in the local workspace, group correlated records, and freeze evaluation manifests before a training run. The CLI reads Phase 02 acquisition receipts and extracted archive trees, Phase 04 corpora, Phase 05 parallel review snapshots, Phase 06 speech manifests, Phase 07 OCR outputs, and the live Phase 08 community database. It also accepts canonical JSONL from separately prepared sources. The build uses one CPU worker, a disk-backed SQLite index, and relative media paths.

## Build and verify locally

```powershell
uv sync --locked --python 3.12 --group ocr
uv run --locked --group ocr python -m lingua_data.readiness build --output local_data/phase09-v1
uv run --locked --group ocr python -m lingua_data.readiness verify local_data/phase09-v1
uv run --locked --group ocr python -m lingua_data.readiness version local_data/phase09-v1 --uvx
```

Use FFmpeg on PATH to validate speech. Build into a fresh private directory for every version. Defaults are 256 MiB for the release and 512 MiB for the SQLite index with a 128 MiB free-space reserve. Override the caps explicitly with `--max-mib` and `--index-mib`. Use `--catalogue`, `--datasets`, and `--community` for alternate operator-approved storage. `--input` can be repeated to select producer output trees. The default inputs include `local_data` and `datasets/processed`. The default community database is `local_data/community/community.sqlite3`; point to another production database explicitly if needed.

The build produces `report.json` with source verification, schema errors, duplicate and annotation-agreement counts, and the readiness matrix. `candidate_audit.jsonl` lists record IDs, content bindings, tiers, and exclusion reasons, including unmatched review evidence in the report. `data/local/<language>/<modality>/{train,validation,test}.jsonl` and their equivalents under `data/cloud` are directly usable JSONL subsets. Dataset cards and frozen evaluation locks accompany both scopes. `release.lock.json` seals the full `data/` tree with SHA-256 checksums. An empty frozen manifest has a real hash and is not a benchmark.

Manifest media paths are relative to the scope directory, such as `data/cloud/media/`. Resolve them against that directory and verify the recorded SHA-256. OCR rows can reference an image with pixel-space `region` or an authorized PDF and a one-based `page` for CPU rasterization. Train on the selected language and modality's training manifest. For synthetic OCR, evaluate with the corresponding real OCR manifests. For unlabelled speech adaptation, evaluate separately with the ASR manifests. Keep eval records out of optimization and augmentation.

## Validation and permissions

- The audit rechecks raw file hashes, file-level catalogue decisions, language metadata, and item-level sources. It checks monolingual JSONL and Parquet consistency. Archive extraction trees receive measured file counts and tree checksums. Their extracted members remain inventory-only unless a reviewed candidate carries matching provenance and media evidence.
- The pipeline validates native-script and encoding checks while preserving originals and emitting NFC. Script identity cannot establish language identity. Tibetan and Dzongkha retain their source labels and stay outside the target-language readiness counts.
- Speech validation decodes a bounded recording and checks actual duration, signal, and recorded PCM hashes when applicable. Reviewers must attest the speaker and session with pseudonymous IDs. Raw community account IDs group contributed material but do not qualify as unique speakers. TTS also requires explicit synthesis permission. OCR images must decode, have contrast and have valid regions or pages. BhartiOCR inspection depends on a verified Phase 02 receipt.
- English and Hindi translation sides retain authentic source provenance. Phase 05 alignment ambiguity, length outliers, and number mismatches require correction before inclusion. A glossary entry is not counted as a sentence pair or as a pronunciation entry.
- **Gold** requires two independent matching approvals, with a recorded expert approval. **Silver** includes a single provisional human approval, matching non-expert approvals, or an approved adjudication. **Bronze** covers unreviewed, nonapproved or unresolved material. The report gives raw agreement only when at least two independent decisions are available. Missing agreement is reported as null.
- Training requires cleared licence and consent plus Silver or Gold validation. Held-out evaluation requires authentic Gold and explicit benchmark-use evidence. Licence eligibility alone does not establish review quality. Engineering fixtures are counted separately. Cloud subsets additionally require source- and purpose-specific clearance for the approved private cloud location. No upload is part of this workflow.

`--reviews` accepts a private JSONL ledger keyed by the `binding` shown in `candidate_audit.jsonl`. Each optional approval vote contains `reviewer`, `role` (`reviewer`, `expert`, or `adjudicator`), `decision`, `annotation_sha256` from the audit, and an evidence `reference`. These are operator-supplied decisions. Supply `evaluation_reference` or `cloud_reference` only against actual documented permission, and `media_sha256` if the producer did not checksum a derivative. A ledger may supply pseudonymous cross-source `groups` with keys `speaker`, `session`, `document`, and `family`. Set `withdrawn` to true to revoke a previously reviewed binding. The canonical input and ledger contracts are defined in [model.py](../lingua_data/readiness/model.py). `--records` accepts canonical JSONL relative to its own media directory. A community record requires the live consent and review trail in SQLite.

## Grouping, freezing, and DVC

Splits are computed across languages and modalities so linked derivatives cannot straddle training and evaluation. The graph joins shared speakers, sessions, source documents, attested sentence families, canonical text, and identical media or PCM. Near-duplicate screening joins text with character-trigram Jaccard similarity of at least 0.80 and image or audio signatures within four bits. The signatures identify likely edits and re-encodings. They have limited recall for severe cropping, transformations, short text, and unlinked recordings. Annotators and source owners should supply known family links. Components affected by conflicting inherited splits are quarantined.

For every later release, pass the immediately preceding verified release with `--previous`. Exact group keys and near-duplicate fingerprints carry forward even when older rows are absent from the new intake. A stable hash assigns eligible new components to the train, validation, or test pool, targeting 80/10/10 before sparse-set corrections. Components spanning earlier evaluation and training assignments are excluded until reviewed. Report actual counts, since proportions can vary with source grouping. Keep the previous release's frozen evaluation checksum for model comparisons.

`version` runs DVC locally inside the private release directory and creates pointers for `data/` and `release.lock.json`. It uses DVC's content-addressed cache and a no-SCM project so it does not modify the source repository. The pinned `--uvx` option uses DVC 3.68.0 in an isolated environment. To maintain Git history for dataset pointers, use a separate authorized private DVC/Git project. Retain the release SHA-256 alongside the pointers. Apply licence, cloud and withdrawal scopes to any later use of DVC remotes. [DVC add](https://doc.dvc.org/command-reference/add) · [DVC init](https://doc.dvc.org/command-reference/init)

Run `verify` with the current `--community` database and `--reviews` ledger before reusing a release. It rejects a revoked binding or a changed community approval or training consent. Rebuild after rights changes, and remove withdrawn records from administered copies and caches under the [data governance policy](DATA_GOVERNANCE.md).

## Readiness gates

The classes are `NOT_READY`, `PILOT_READY`, and `TRAINING_READY`. Gates are planning thresholds and may be tightened after expert review. The report distinguishes physically observed records, records with training licence eligibility, validated candidates, and rows published in each split. Readiness is calculated separately for local and cloud scopes.

| Modality | Minimum train data for a pilot | Minimum train data for training-ready |
| --- | --- | --- |
| Monolingual | 100 reviewed sentences | 10,000 |
| Parallel | 50 reviewed sentence pairs | 5,000 |
| ASR | 20 clips, five minutes, two speakers | 500 clips, ten hours, ten speakers |
| Unlabelled speech | 20 clips, ten minutes, two speakers | 500 clips, ten hours, ten speakers |
| TTS | 30 clips, ten minutes, explicit synthesis consent | 500 clips, five hours, explicit synthesis consent |
| Synthetic OCR | 100 reviewed images | 10,000 |
| Real OCR | 20 reviewed pages or regions | 500 |
| Pronunciation | 20 reviewed entries, two speakers | 500 entries, five speakers |

All pilot gates also require published authentic Gold validation and test data for the task or its listed evaluation modality. Training-ready also requires at least three independent train components and 50 held-out evaluation records across both splits. The report recommends a minimal experiment only when the gate passes.

## Measured local audit

The verified run is under `local_data/phase09-verified/`. All three acquisition receipts matched the raw files, totaling 2,297,074 bytes. The two CC BY 4.0 ASJP wordlists have item-level training permission and use Latin-script comparative notation. Neither supplies a verified native-script sentence, transcript, or pronunciation entry. The 2,295,592-byte historical Mainwaring OCR derivative is marked `review-required` for training and redistribution. Its 72,854 lines contain no Lepcha-script letters. There are no extracted acquisition trees, verified BhartiOCR samples, or production community records. The ignored Phase 08 smoke databases contain engineering test material.

| Measured modality | Lepcha | Bhutia | Readiness for both |
| --- | ---: | ---: | --- |
| Audio hours and known unique speakers | 0 h / 0 | 0 h / 0 | `NOT_READY` |
| Reviewed transcribed hours | 0 h | 0 h | `NOT_READY` for ASR |
| Unlabelled speech and synthesis-consented TTS | 0 h / 0 h | 0 h / 0 h | `NOT_READY` for each |
| Parallel sentence pairs | 0 | 0 | `NOT_READY` |
| Monolingual sentences | 0 | 0 | `NOT_READY` |
| Target-language synthetic OCR samples | 0 | 0 | `NOT_READY` |
| Real OCR annotations | 0 | 0 | `NOT_READY` |
| Pronunciation entries | 0 | 0 | `NOT_READY` |

The two OCR snapshots contained the same 120 engineering images. The audit checked all 240 file references, counted 60 Lepcha-script and 60 Tibetan-script images once, and kept them in Bronze. Gold and Silver are both zero. There were zero schema failures and no independent annotation decisions to compare. All 16 language–modality combinations are `NOT_READY` locally and for cloud. No training experiment qualifies yet.

The DVC status reported a clean cache and workspace. The release SHA-256 is `9d1c74a286e21c049710e54581c7c00c770961f696ec341995d056fa7dae079d`. The local and cloud evaluation SHA-256 is `a7bd2bb7edb3f1ca4f12f78c7b5dfcc5060f1643020c421bdf3d99e4ee94b7bf`, which covers empty validation and test manifests.
