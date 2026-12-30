# Architecture

Phase 00 runs one local FastAPI process. GET /health reports liveness. App startup reads environment settings and rejects nonpositive resource budgets. The process needs no storage or model connections.

The following boundaries describe later phases.

| Directory | Responsibility |
| --- | --- |
| apps/citizen-portal, apps/expert-portal | Citizen workflows and restricted validation tools |
| services/api | Versioned inference contracts, capability discovery, local and remote adapters |
| packages/lingua_core, packages/data_core | Linguistic primitives and reusable manifests, consent, provenance and split contracts |
| lingua_data | Discovery, rights gates, bounded acquisition, extraction, validation and export |
| datasets | Local working areas for manifests, raw and derived files, validated resources and frozen benchmarks |
| training, notebooks, evaluation | Reusable task runners, cloud wrappers and repeatable evaluation |
| configs, scripts, research, infrastructure | Operational configuration, utilities, research records and future deployment |

Discovery records leads. Rights review authorizes scoped acquisition. Verified raw inputs feed transformation, deduplication and linguistic review. Export pins input checksums, processing revision and split membership. Use SQLite for metadata and review state, local files for objects, and chunked exports such as Parquet when warranted.

A later gateway will check model/task/language capability before routing. Remote adapters will require configured credentials, bounded requests and data-transfer authorization. Keep browser credentials out of frontend code. Missing capability returns a structured unavailable response. Keep BHASHINI service discovery, configuration and compute server-side.
