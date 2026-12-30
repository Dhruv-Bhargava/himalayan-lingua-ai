import csv
import json

import httpx

from lingua_data.discovery.cli import (
    DEFAULT_REGISTRY,
    main,
    read_registry,
    search_catalog,
)


def test_registry_exports_match_committed_views(tmp_path):
    assert main(["check"]) == 0
    assert main(["export", "--output-dir", str(tmp_path)]) == 0
    for filename in ("DATASET_REGISTRY.csv", "LICENCE_MATRIX.csv"):
        committed = DEFAULT_REGISTRY.with_name(filename)
        generated = tmp_path / filename
        assert committed.read_text(encoding="utf-8") == generated.read_text(
            encoding="utf-8"
        )
        with generated.open(encoding="utf-8", newline="") as document:
            assert len(list(csv.DictReader(document))) == len(
                read_registry(DEFAULT_REGISTRY)
            )


def test_registry_list_filters_language_and_access(capsys):
    assert (
        main(["list", "--language", "sip", "--access", "immediately downloadable"]) == 0
    )
    sources = json.loads(capsys.readouterr().out)
    assert "meta-sikkimese" in {source["id"] for source in sources}
    assert all("sip" in source["languages"] for source in sources)
    assert {source["access"] for source in sources} == {"immediately downloadable"}


def test_registry_rejects_duplicate_source_ids(tmp_path, capsys):
    record = read_registry(DEFAULT_REGISTRY)[0]
    path = tmp_path / "duplicate.json"
    path.write_text(
        json.dumps({"schema_version": 1, "sources": [record, record]}), encoding="utf-8"
    )

    assert main(["--registry", str(path), "check"]) == 1
    assert "Duplicate source id" in capsys.readouterr().err


def test_catalog_search_only_queries_metadata():
    def handler(request):
        assert request.method == "GET"
        assert request.url.path == "/api/datasets"
        assert request.url.params["search"] == "Sikkimese"
        assert "Authorization" not in request.headers
        return httpx.Response(200, json=[{"id": "example/results"}])

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        assert search_catalog(client, "hf-datasets", "Sikkimese", 5) == [
            {
                "id": "example/results",
                "url": "https://huggingface.co/datasets/example/results",
            }
        ]


def test_catalog_search_rejects_oversized_metadata():
    import pytest

    from lingua_data.discovery.cli import MAX_METADATA_BYTES, fetch_metadata

    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, content=b" " * (MAX_METADATA_BYTES + 1))
    )
    with (
        httpx.Client(transport=transport) as client,
        pytest.raises(ValueError, match="limit"),
    ):
        fetch_metadata(client, "https://huggingface.co/api/datasets", {})
