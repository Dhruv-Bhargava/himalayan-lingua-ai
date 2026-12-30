# Dependency matrix

The uv lock captures direct and transitive versions and hashes. The Phase 00 runtime is Python 3.11 or 3.12, with Windows CPython 3.12.16 exercised locally. Resolve and exercise training environments separately once a provider and GPU are known.

| Dependency | Locked or detected | Use |
| --- | --- | --- |
| FastAPI | 0.170.6 | API routing and OpenAPI |
| Uvicorn | 0.58.0 | Local ASGI server |
| Pydantic | 2.14.4, transitive via FastAPI | Startup configuration and response validation |
| python-dotenv | 1.2.5 | Optional local environment file via Uvicorn |
| HTTPX | 0.28.1 | Bounded catalogue metadata requests and in-process ASGI tests |
| pytest | 9.2.0 | Automated tests |
| Ruff | 0.17.8 | Lint and format checks |
| uv | 0.13.9 | Dependency management |
| SQLite and SQLAlchemy | Python SQLite available for later use, SQLAlchemy deferred | Metadata, consent and annotation storage |
| Node, pnpm | 24.19.0, 12.21.0 | Future TypeScript, Next.js, Tailwind and shadcn/ui portals |
| FFmpeg | 9.1 | Future audio ETL |
| Data and ML packages | Deferred | Select extraction, processing, training and evaluation dependencies phase by phase |

Runtime metadata and provenance are available on [PyPI](https://pypi.org/project/fastapi/0.170.6/) and in the lock. Test transport uses [HTTPX ASGI transport](https://www.python-httpx.org/advanced/transports/#asgi-transport).
