# Decisions

- **CPU-first local development.** Use the installed CPython 3.12 for verification, with CPython 3.11 retained as a supported baseline. Keep deep-learning packages out of the API environment.
- **One service and no database dependency in Phase 00.** Add SQLite and filesystem-backed objects when acquisition or review needs persistence.
- **Rights review before acquisition.** Repository directories reserve module boundaries. Store eligible corpus files and private records outside Git history.
- **Liveness-only health endpoint.** Add model capabilities and readiness when real model adapters exist.
- **Candidate-first model registry.** Promote a checkpoint only after licence, actual task/language support and evaluation checks.
