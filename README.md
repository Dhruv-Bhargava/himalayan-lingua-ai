# Himalayan Lingua AI

Himalayan Lingua AI is a community-driven language technology project for Lepcha and Bhutia. LinguaData Engine will manage governed data acquisition and curation. Himalayan Sahayak will provide citizen-facing language tools.

Phase 05 adds attested parallel alignment, a local translation memory, and review-tier exports. See [project status](docs/PROJECT_STATUS.md) and [roadmap](docs/ROADMAP.md).

## Build parallel corpora

```powershell
uv run --locked --group corpus python -m lingua_data.parallel build --output local_data/phase05-new
```

See the [parallel corpus guide](docs/PARALLEL_CORPUS.md) and [translation contribution plan](docs/TRANSLATION_CONTRIBUTION_PLAN.md).

## Build monolingual corpora

```powershell
uv run --locked --group corpus python -m lingua_data.corpus --output local_data/phase04-new
```

See the [corpus construction guide](docs/MONOLINGUAL_CORPUS.md) for eligibility rules, outputs, and the measured Phase 04 result.

## Process native-script text

```powershell
uv run --locked lingua-core inspect tests/fixtures/lingua_native.jsonl --format jsonl --graphemes
uv run --locked lingua-core vocab tests/fixtures/lingua_native.jsonl --format jsonl
```

See the [linguistic engine guide](docs/LINGUISTIC_ENGINE.md) for API behavior, script and tokenizer checks, and reproducible font QA.

## Discover sources

```powershell
uv run --locked python -m lingua_data.discovery check
uv run --locked python -m lingua_data.discovery list --language lep
uv run --locked python -m lingua_data.discovery search --provider github --query Drenjongke
```

See [source verification](research/SOURCE_VERIFICATION.md) and the [acquisition plan](research/DATA_ACQUISITION_PLAN.md) for source evidence, rights and next steps.

## Acquire approved resources

```powershell
uv run --locked python -m lingua_data.acquisition preview asjp-lepcha-wordlist
uv run --locked python -m lingua_data.acquisition download asjp-lepcha-wordlist
uv run --locked python -m lingua_data.acquisition check asjp-lepcha-wordlist
```

See the [acquisition guide](docs/DATA_ACQUISITION.md) for resume, extraction, receipts, and approval instructions.

## Run locally

Use uv with CPython 3.11 (preferred) or 3.12. On this laptop use the installed 3.12. Use the workspace cache on Windows if the shared uv cache is inaccessible.

```powershell
$env:UV_CACHE_DIR = Join-Path $PWD '.uv-cache'
uv sync --locked --python 3.12
uv run --locked uvicorn services.api.main:create_app --factory --host 127.0.0.1 --port 8000 --workers 1
```

Open [API documentation](http://127.0.0.1:8000/docs) or call `Invoke-RestMethod http://127.0.0.1:8000/health` from another terminal. A successful response contains `{"status":"ok"}` and indicates API liveness.

To customize settings, copy `.env.example` to `.env`, then add `--env-file .env` to the server command. Worker and memory settings are budgets reserved for future data jobs. Uvicorn's process count is set separately by its CLI flag.

```powershell
uv run --locked pytest
uv run --locked ruff check .
uv run --locked ruff format --check .
```

See [hardware](docs/HARDWARE_REPORT.md), [dependencies](docs/DEPENDENCY_MATRIX.md), [governance](docs/DATA_GOVERNANCE.md), and [research](docs/RESEARCH_LOG.md).
