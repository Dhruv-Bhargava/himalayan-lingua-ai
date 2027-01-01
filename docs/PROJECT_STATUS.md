# Project status

Phase 12 OCR training tooling is implemented. The verified release has zero eligible target training and test rows. Development uses Windows CPython 3.12.16. Further phases require user approval.

## Phase 12 acceptance

- [x] Added grouped synthetic diagnostics and supervised real-line fine-tuning with split and parent checkpoint lineage checks.
- [x] Implemented CTC and a licence-gated TrOCR challenger, mixed precision, early stopping, recovery, private exports and separate real and synthetic reporting.
- [x] Added page deskew, PaddleOCR-compatible polygon extraction, reading order, confidence estimates and reviewed lexicon suggestions that retain raw output.
- [x] Ran CPU engineering checks for CTC overfitting, checkpoint interruption, recovery and export using the preinstalled CPU PyTorch on a separate Python 3.14 runtime.
- [x] Audited the verified release. Both languages have zero eligible synthetic and real OCR rows. L17 and the BhartiOCR pilot remain pending.
- [ ] Real model training, challenger comparison and held-out OCR metrics need approved data and an authorized compatible runtime. No hosted GPU run or target checkpoint was produced.

See the [OCR training guide](OCR_TRAINING.md).

## Phase 11 acceptance

- [x] Audited nine pinned checkpoint entries across 22 task, language and direction combinations. Verified Meta's Omnilingual ASR LLM 7B as a Bhutia candidate for `sip_Tibt`.
- [x] Added frozen split and provenance checks, adapters, quality and runtime metrics, blinded TTS review scoring and lightweight run logging. Added a private evaluation notebook and JSON, CSV and Markdown exports.
- [x] Verified the current frozen release and observed zero eligible ASR recordings, MT pairs, TTS prompts and OCR examples. The Bhutia ASR preflight stopped at `BLOCKED_DATA`, and evaluation-only cloud packing refused an empty archive.
- [x] Exercised the pipeline locally with engineering fixtures. Both ByT5 and TrOCR round-tripped all three Phase 03 tokenizer fixtures.
- [ ] Target-language inference requires eligible evaluation data and, for the Bhutia 7B candidate, a compatible approved cloud runtime. No model weights or CUDA session were used in Phase 11.

See the [model registry](MODEL_REGISTRY.md) and [benchmark guide](BASELINE_BENCHMARKS.md).

## Phase 10 acceptance

- [x] Added shared task configs, a notebook setup script, CUDA and precision probing, model profiles, adaptive micro-batching, and provider-specific secret access.
- [x] Added verified private dataset bundles and mounting, checkpoint recovery, run logging, held-out evaluation, and private model export in Python modules.
- [x] Added separate OCR, ASR, MT and TTS notebook wrappers for Kaggle and Colab.
- [x] Ran all four engineering CPU smokes. Each processed 11 fixture examples across three optimizer updates, resumed from a saved checkpoint, and evaluated four fixture examples.
- [x] Confirmed that the verified Phase 09 release fails cloud packaging because it has zero eligible rows.
- [ ] Actual CUDA training and evaluation require a ready cloud data subset and an authorized GPU runtime. No GPU session or full local training was launched.

See the [cloud training guide](CLOUD_TRAINING_GUIDE.md) for setup, recovery, and download instructions.

## Phase 09 acceptance

- [x] Reverified the three raw acquisitions and audited extracted-data inventories, corpus and speech manifests, OCR snapshots, and the production community database location.
- [x] Added versioned schemas, licence and consent checks, Gold/Silver/Bronze tiers, agreement reporting, and duplicate and near-duplicate grouping.
- [x] Added leakage-resistant split assignment and carry-forward, frozen SHA-256 evaluation manifests, per-language and modality dataset cards and private cloud-ready subsets.
- [x] Built and verified a local DVC release. All 16 language–modality combinations are `NOT_READY`. The release has zero eligible training or evaluation records and the audit counted 120 unique Bronze engineering images.

See the [readiness guide](DATASET_READINESS.md) for measured counts, readiness gates, and verification commands.

## Phase 08 acceptance

- [x] Added an opt-in FastAPI and Next.js workspace for contributor accounts, consent, recordings, text, translation, documents, pronunciation and status.
- [x] Added language-scoped independent review, adjudication, audio playback, OCR page previews, and audit events.
- [x] Added bounded SQLite and filesystem storage, device-only drafts, training-consent filtering and export revocation.
- [x] Added isolated integration tests and documented local setup. There are zero real community contributions.

See the [community collection guide](COMMUNITY_COLLECTION.md) for accounts, workflow, setup and export usage.

## Phase 07 acceptance

- [x] Added a bounded BhartiOCR TAR audit that verifies the pinned acquisition receipt and flags missing pairs, suspect labels, invalid image metadata, and logical bounding box errors.
- [x] Added deterministic HarfBuzz and FreeType synthetic generation with licensed and pinned Noto fonts, augmentation, image-label provenance, and a visual review requirement before scaling.
- [x] Generated 120 engineering images with zero generator issues and inspected the 24-image contact sheet. There are zero eligible OCR training images and zero approved real evaluation pages.
- [x] Added a local real-document annotation page, validation and separate evaluation staging, and documented a CPU cloud option.
- [ ] Sample-level BhartiOCR inspection awaits an approved and checksum-verified local Lepcha shard. A native-language pilot awaits authenticated, rights-cleared text and human-reviewed spans.

See the [OCR dataset guide](OCR_DATASET.md) for the exact pilot, audit, annotation and cloud commands.

## Phase 06 acceptance

- [x] Reviewed Phase 01 speech leads and registered the Lepcha Oral Epics and ICULD-0007 intonation leads.
- [x] Implemented a consent-gated FFmpeg and WebRTC VAD pipeline, original preservation, timestamp alignment, transcript review, and source-scoped speaker pseudonyms.
- [x] Tested actual audio decoding, silence and clipping checks, 16 kHz ASR and source-rate TTS derivatives, duplicates, and separate synthesis consent.
- [x] Published local ASR, unlabelled-speech and TTS manifests and a measured report. The workspace has zero authorized speech acquisitions, so all three manifests contain zero usable hours for both languages.

See the [speech acquisition and corpus guide](SPEECH_CORPUS.md) for exact archive requests, review commands, and audio quality thresholds.

## Phase 05 acceptance

- [x] Checked parallel-source leads and reverified the three existing acquisitions. No file provided eligible paired sentences or native-script bilingual terms.
- [x] Implemented attested document matching, bounded paragraph and sentence alignment, structured paired-row ingestion, and length, number, entity and duplicate diagnostics.
- [x] Added translation memory, glossary, independent review transitions, dataset cards, and training-candidate exports.
- [x] Published local outputs with zero machine-aligned, human-reviewed and expert-validated pairs for all four language directions.
- [x] Prepared a prioritized contribution plan for authentic Lepcha and Bhutia translations.

See the [parallel corpus guide](PARALLEL_CORPUS.md) and [contribution plan](TRANSLATION_CONTRIBUTION_PLAN.md).

## Phase 04 acceptance

- [x] Implemented page and record extraction, Unicode and language checks, bounded deduplication, and review queues.
- [x] Reverified and audited all three approved Phase 02 files.
- [x] Wrote and cross-checked separate JSONL and Parquet manifests for Lepcha and Bhutia. Each has zero eligible rows.
- [x] Published a local source quality report and vocabulary inventories. Flagged the historical OCR derivative for native OCR or manual transcription from source images.
- [x] Tested populated exports, language conflicts, text-bearing and scanned PDF pages, structured input, and HTML extraction. All 54 tests and Ruff checks passed.

See the [corpus construction guide](MONOLINGUAL_CORPUS.md) for settings, quality findings, and ingestion requirements.

## Phase 03 acceptance

- [x] Added the reusable `lingua-core` package and bounded CLI for original text, NFC, script and grapheme handling, vocabulary, statistics, lexicon schemas and configurable transliteration.
- [x] Passed Unicode 17.0.0 normalization and grapheme conformance tests.
- [x] Verified Noto Lepcha and Tibetan rendering and candidate tokenizer coverage on explicitly labelled engineering fixtures.
- [x] Processed both acquired ASJP wordlists as comparative notation. Native-authored records remain a data dependency.

See the [linguistic engine guide](LINGUISTIC_ENGINE.md) for commands, observed QA results, and speaker-review requirements.

## Phase 02 acceptance

- [x] Built the acquisition CLI with file-level approval checks, bounded streaming, resume, retries, throttling, safe extraction, and integrity verification.
- [x] Acquired two ASJP comparative wordlists and one historical OCR text derivative. Local receipts and read-only raw files are ignored by Git.
- [x] Verified three payloads by file size and SHA-256. The Internet Archive derivative also matched the published MD5.
- [x] Inspected BhartiOCR metadata and selected one Lepcha-only shard. Access and item rights remain pending.
- [x] Added a tagged Tibetan OCR transfer candidate and documented the exact academic speech permission steps.
- [x] All 28 tests passed along with Ruff lint and format checks and uv lock verification.

See the [acquisition guide and verified receipts summary](DATA_ACQUISITION.md).

## Phase 01 acceptance

- [x] Verified initial research leads and documented source-specific access outcomes, including OLAC and ELAR failures.
- [x] Published all six research deliverables covering dataset, licence, and model metadata, evidence, and proposed acquisition order.
- [x] Verified registry validation, filtering, CSV regeneration and live GitHub and Hugging Face metadata searches.
- [x] Nine tests pass. Ruff lint and format checks, locked resolution, and installed dependency compatibility checks pass.
- [x] Dataset directories contain only placeholders. No weights were fetched, no training ran, and Phase 02 did not start.

The [source verification report](../research/SOURCE_VERIFICATION.md) explains evidence limits. The [acquisition plan](../research/DATA_ACQUISITION_PLAN.md) records the requested permissions and the exact next actions.

## Phase 00 acceptance

- [x] Hardware and tool inventory recorded.
- [x] Git repository initialized on main with the proposed module directories.
- [x] Project specification, architecture, roadmap, governance, decisions, dependency matrix, research log, model registry and cloud guide written.
- [x] Minimal uv dependency lock, environment template and conservative CPU settings added.
- [x] FastAPI liveness responds with HTTP 200 and `{"status":"ok"}` through a live loopback Uvicorn process.
- [x] Four pytest tests pass. Ruff lint and format checks, uv lock verification and installed dependency compatibility checks pass.
- [x] Git ignores were spot-checked for `.env`, local databases, raw media and the virtual environment.
- [x] Initial online metadata review completed without corpus or weight downloads, training or paid services.

## Open dependencies for later phases

The three local files remain unreviewed. The dictionary OCR has no Lepcha Unicode text. The project has no native-speaker evaluation, installed target checkpoint, or project-measured model score. BhartiOCR requires a Hugging Face request and item rights. PhoPhoNO/ICULD, IPR, corpus authors and community custodians may require requests for specific reuse rights. BHASHINI requires onboarding and language/task checks in its integration phase.
