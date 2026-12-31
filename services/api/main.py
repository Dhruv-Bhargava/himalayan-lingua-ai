"""Phase 00 API entry point."""

import os
from pathlib import Path
from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, PositiveInt


class LocalSettings(BaseModel):
    data_dir: Path
    workers: PositiveInt
    memory_budget_mib: PositiveInt
    device: Literal["cpu"] = "cpu"


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"


def create_app() -> FastAPI:
    app = FastAPI(title="Himalayan Lingua AI", version="0.0.1")
    app.state.settings = LocalSettings(
        data_dir=os.getenv("HLA_DATA_DIR", "local_data"),
        workers=os.getenv("HLA_WORKERS", "1"),
        memory_budget_mib=os.getenv("HLA_MEMORY_BUDGET_MIB", "512"),
    )

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse()

    if os.getenv("HLA_COMMUNITY_ENABLED", "0") == "1":
        from .community import mount

        mount(app, app.state.settings.data_dir / "community")

    return app
