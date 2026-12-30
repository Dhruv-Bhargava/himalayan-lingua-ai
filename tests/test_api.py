import asyncio

import httpx
import pytest
from pydantic import ValidationError

from services.api.main import create_app


def test_health_returns_liveness():
    async def get_health():
        transport = httpx.ASGITransport(app=create_app())
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            return await client.get("/health")

    response = asyncio.run(get_health())
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_default_settings_are_cpu_first(monkeypatch):
    for variable in ("HLA_DATA_DIR", "HLA_WORKERS", "HLA_MEMORY_BUDGET_MIB"):
        monkeypatch.delenv(variable, raising=False)

    settings = create_app().state.settings
    assert str(settings.data_dir) == "local_data"
    assert settings.device == "cpu"
    assert settings.workers == 1
    assert settings.memory_budget_mib == 512


def test_environment_overrides_settings(monkeypatch, tmp_path):
    monkeypatch.setenv("HLA_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("HLA_WORKERS", "2")
    monkeypatch.setenv("HLA_MEMORY_BUDGET_MIB", "256")

    settings = create_app().state.settings
    assert settings.data_dir == tmp_path
    assert settings.workers == 2
    assert settings.memory_budget_mib == 256


def test_zero_worker_budget_is_rejected(monkeypatch):
    monkeypatch.setenv("HLA_WORKERS", "0")

    with pytest.raises(ValidationError, match="workers"):
        create_app()
