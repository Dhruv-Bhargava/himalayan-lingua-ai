# Himalayan Lingua AI

Himalayan Lingua AI builds language technology for **Lepcha** (`lep`, Lepcha script) and **Bhutia / Sikkimese / Drenjongke** (`sip`, Tibetan script). The goal is to make it practical to read, translate, transcribe, and search material in both languages. Bhutia shares a script with Tibetan and Dzongkha. The project tracks those languages separately and requires source evidence before labelling a record.

**LinguaData Engine** is the part you can run today. It finds candidate resources, checks permissions, preserves originals, and prepares text, translation, speech, and OCR datasets for human review. **Himalayan Sahayak** is the planned citizen-facing app for translation, speech, and document OCR.

## What works today

| Component | What you can do | Guide |
| --- | --- | --- |
| Source discovery and acquisition | Search public catalogue metadata, inspect licences and access requirements, and download approved files with checksums and receipts. | [Source registry](research/DATASET_REGISTRY.json) · [Acquisition guide](docs/DATA_ACQUISITION.md) |
| Native-script processing | Preserve original text alongside Unicode NFC, inspect scripts and graphemes, count vocabulary, and check font rendering and tokenizer coverage. | [Linguistic engine](docs/LINGUISTIC_ENGINE.md) |
| Monolingual corpora | Extract approved PDFs, HTML and structured text, flag scan or encoding problems, and export candidates for review as JSONL and Parquet with provenance. | [Monolingual corpus](docs/MONOLINGUAL_CORPUS.md) |
| Parallel corpora | Align documents with documented translation evidence, flag mismatched numbers and names, and manage reviews in a SQLite translation memory. | [Parallel corpus](docs/PARALLEL_CORPUS.md) |
| Speech corpora | Prepare authorized audio for ASR, unlabelled speech, or TTS using FFmpeg, voice activity detection, quality checks, and transcript review. TTS requires explicit synthesis consent. | [Speech corpus](docs/SPEECH_CORPUS.md) |
| OCR datasets | Generate synthetic word and line samples with pinned Noto fonts, audit an authorized Lepcha shard, and annotate authentic evaluation pages. | [OCR dataset guide](docs/OCR_DATASET.md) |
| Community collection | Record or upload consented language material, collect independent reviews, and export approved records with provenance. | [Community workspace](docs/COMMUNITY_COLLECTION.md) |
| Dataset readiness | Audit rights and review evidence, group related records, freeze evaluation manifests, and version private local and cloud-ready subsets with DVC. | [Dataset readiness guide](docs/DATASET_READINESS.md) |
| Cloud training infrastructure | Verify approved datasets and CUDA, run checkpointed experiments, and export private model artifacts in Kaggle or Colab. | [Cloud training guide](docs/CLOUD_TRAINING_GUIDE.md) |
| Existing-model benchmarks | Audit pinned checkpoints and evaluate eligible frozen ASR, MT, TTS and OCR holdouts with reproducible metrics and reports. | [Benchmark guide](docs/BASELINE_BENCHMARKS.md) |
| Native-script OCR training | Prepare CTC training and TrOCR adaptation, evaluate on approved real lines, and run page OCR with a private trained checkpoint. | [OCR training guide](docs/OCR_TRAINING.md) |
| Local API | Start the FastAPI service and verify it responds at `GET /health`. | [Architecture](docs/ARCHITECTURE.md) |

## Data and model status

The Phase 09 audit verified two ASJP comparative wordlists and a historical Lepcha dictionary OCR derivative. The wordlists use Latin-script notation and the OCR derivative contains no Lepcha-script characters. The local and cloud-ready releases contain **zero eligible native-script records**. All target-language tasks are marked `NOT_READY`. The OCR generator produced 120 engineering images for rendering review.

Phase 11 verified Bhutia support (`sip_Tibt`) in Meta's Omnilingual ASR LLM 7B. The frozen evaluation release has zero eligible examples, so project metrics for both languages remain unmeasured. [Model registry](docs/MODEL_REGISTRY.md) · [Measured project status](docs/PROJECT_STATUS.md) · [Roadmap](docs/ROADMAP.md)

## Try it locally

Install [uv](https://docs.astral.sh/uv/) and use CPython 3.11 or 3.12. The commands below use Windows PowerShell and Python 3.12. Run them from the checkout. FFmpeg and FFprobe are required for speech processing. The catalogue check and linguistic fixture work without acquiring datasets or model weights.

```powershell
$env:UV_CACHE_DIR = Join-Path $PWD '.uv-cache'
uv sync --locked --python 3.12
uv run --locked python -m lingua_data.discovery check
uv run --locked lingua-core inspect tests/fixtures/lingua_native.jsonl --format jsonl --graphemes
```

To start the local API:

```powershell
uv run --locked uvicorn services.api.main:create_app --factory --host 127.0.0.1 --port 8000 --workers 1
```

Open the [API docs](http://127.0.0.1:8000/docs) or request [`/health`](http://127.0.0.1:8000/health). The health endpoint returns `{"status":"ok"}`. For local API settings, copy `.env.example` to `.env` and add `--env-file .env` to the server command.

To run tests and lint checks:

```powershell
uv run --locked pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
```

The [linguistic engine guide](docs/LINGUISTIC_ENGINE.md) explains how to enable the optional Unicode, font and tokenizer QA tests. Corpus and speech guides include runnable build and review commands.

## Contribute

The most valuable contributions are rights-cleared native-script documents, attested translations with shared source IDs, consented speech with transcripts, and reviews by native speakers. Start by sharing a source link and describing its language, provenance, and permitted uses. Keep credentials, participant details, consent records, and restricted recordings in authorized private storage. [Data governance](docs/DATA_GOVERNANCE.md) · [Translation contribution plan](docs/TRANSLATION_CONTRIBUTION_PLAN.md) · [Speech archive request steps](docs/SPEECH_CORPUS.md)
