# Project status

Phase 01 is complete as of 2026-12-30. Development uses Windows CPython 3.12.16. Phase 02 requires user approval.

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

The workspace contains zero local datasets and has no native-speaker evaluation, installed target checkpoint, or project-measured model score. Acquisition depends on item-level rights and access evidence. Benchmark construction depends on expert review. BhartiOCR requires a Hugging Face request. PhoPhoNO/ICULD, IPR, corpus authors and community custodians may require requests for specific reuse rights. BHASHINI requires onboarding and language/task checks in its integration phase.
