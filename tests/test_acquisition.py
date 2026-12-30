import hashlib
import io
import json
import stat
import tarfile
import zipfile

import httpx
import pytest

from lingua_data.acquisition.archives import allowed_path, extract, unpack
from lingua_data.acquisition.cli import DEFAULT_CATALOGUE, main
from lingua_data.acquisition.policy import Asset, Catalogue, blockers
from lingua_data.acquisition.store import acquire, asset_paths, check
from lingua_data.acquisition.transfer import (
    CHUNK,
    AcquisitionError,
    Limits,
    TransferClient,
)
from lingua_data.discovery.cli import DEFAULT_REGISTRY, read_registry


class InterruptedStream(httpx.SyncByteStream):
    def __iter__(self):
        yield b"a" * CHUNK
        raise httpx.ReadError("connection interrupted")


@pytest.fixture
def source():
    return next(
        item for item in read_registry(DEFAULT_REGISTRY) if item["id"] == "asjp-lepcha"
    )


def file_asset(payload, **extra):
    values = {
        "id": "example-file",
        "source_id": "asjp-lepcha",
        "filename": "sample.txt",
        "format": "txt",
        "revision": "test revision",
        "languages": ["lep"],
        "origin": "authentic",
        "url": "https://example.org/sample.txt",
        "expected_bytes": len(payload),
        "expected_sha256": hashlib.sha256(payload).hexdigest(),
        "approved": True,
        "licence": "CC BY 4.0",
        "rights_evidence": "Test approval",
        "training": "allowed",
        "redistribution": "allowed",
    }
    return Asset(**{**values, **extra})


def response(payload, status=200, **headers):
    return httpx.Response(status, headers=headers, stream=httpx.ByteStream(payload))


def worker(handler, *, budget=4 * CHUNK, retries=0):
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return client, TransferClient(client, Limits(budget, 0, 10**12, retries, 0))


def test_resume_across_runs_and_verify_manifest(tmp_path, source):
    payload = b"a" * CHUNK + b"remaining content"
    asset = file_asset(payload)

    def interrupt(request):
        assert "Range" not in request.headers
        return httpx.Response(
            200,
            headers={"ETag": '"test-v1"', "Content-Length": str(len(payload))},
            stream=InterruptedStream(),
        )

    client, transfer = worker(interrupt)
    with client, pytest.raises(AcquisitionError, match="retries exhausted"):
        acquire(tmp_path, asset, source, transfer, None, resume=False)
    staging, manifest = asset_paths(tmp_path, asset)
    assert (staging / "payload.part").stat().st_size == CHUNK
    assert not manifest.exists()

    def resume(request):
        assert request.headers["Range"] == f"bytes={CHUNK}-"
        assert request.headers["If-Range"] == '"test-v1"'
        return response(
            payload[CHUNK:],
            206,
            ETag='"test-v1"',
            **{"Content-Range": f"bytes {CHUNK}-{len(payload) - 1}/{len(payload)}"},
        )

    client, transfer = worker(resume)
    with client:
        data = acquire(tmp_path, asset, source, transfer, None, resume=True)
        assert acquire(tmp_path, asset, source, transfer, None, resume=False) == data
    checked, path = check(tmp_path, asset)
    assert checked == json.loads(manifest.read_text(encoding="utf-8")) == data
    assert data["verification"] == "matched publisher SHA-256"
    assert path.read_bytes() == payload
    path.chmod(stat.S_IREAD | stat.S_IWRITE)
    path.write_bytes(b"x" * len(payload))
    with pytest.raises(AcquisitionError, match="integrity"):
        check(tmp_path, asset)


def test_full_response_after_range_restarts_without_concatenation(tmp_path, source):
    payload = b"approved complete payload"
    asset = file_asset(payload)
    staging, _ = asset_paths(tmp_path, asset)
    staging.mkdir(parents=True)
    (staging / "payload.part").write_bytes(b"obsolete")
    (staging / "transfer.json").write_text('{"etag":"\\"old\\""}', encoding="utf-8")

    def handler(request):
        assert request.headers["Range"] == "bytes=8-"
        return response(payload, ETag='"new"')

    client, transfer = worker(handler)
    with client:
        acquire(tmp_path, asset, source, transfer, None, resume=True)
    assert check(tmp_path, asset)[1].read_bytes() == payload


@pytest.mark.parametrize(
    ("payload", "sha", "size", "budget", "error"),
    [
        (b"abc", "0" * 64, 3, 20, "checksum mismatch"),
        (b"long body", None, None, 4, "byte count"),
    ],
)
def test_invalid_download_never_publishes(
    tmp_path, source, payload, sha, size, budget, error
):
    asset = file_asset(payload, expected_sha256=sha, expected_bytes=size)
    client, transfer = worker(lambda request: response(payload), budget=budget)
    with client, pytest.raises(AcquisitionError, match=error):
        acquire(tmp_path, asset, source, transfer, None, resume=False)
    assert not (tmp_path / "raw").exists()
    assert not asset_paths(tmp_path, asset)[1].exists()


def test_retry_after_and_hub_credentials_are_not_forwarded(
    tmp_path, source, monkeypatch
):
    monkeypatch.setattr(
        "lingua_data.acquisition.transfer.time.sleep", lambda seconds: None
    )
    data = b"contents"
    asset = file_asset(
        data,
        url=None,
        hf_repo="publisher/dataset",
        hf_path="sample.txt",
        revision="a" * 40,
    )
    seen = []

    def handler(request):
        seen.append(request.url.host)
        if len(seen) == 1:
            assert request.headers["Authorization"] == "Bearer example"
            return response(b"", 429, **{"Retry-After": "1"})
        if len(seen) == 2:
            return response(b"", 302, Location="https://storage.example.org/file")
        assert "Authorization" not in request.headers
        return response(data)

    client, transfer = worker(handler, retries=1)
    with client:
        acquire(tmp_path, asset, source, transfer, "example", resume=False)
    assert seen == ["huggingface.co", "huggingface.co", "storage.example.org"]


def test_bhartiocr_policy_blocks_missing_grant_and_wrong_shard(
    tmp_path, capsys, monkeypatch
):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    assert main(["--root", str(tmp_path), "download", "bhartiocr-lep-pilot"]) == 1
    assert "HF_TOKEN" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())

    assets = Catalogue.model_validate_json(DEFAULT_CATALOGUE.read_bytes()).assets
    expected = next(item for item in assets if item.id == "bhartiocr-lep-pilot")
    source = next(
        item
        for item in read_registry(DEFAULT_REGISTRY)
        if item["id"] == expected.source_id
    )
    approved = expected.model_copy(
        update={"approved": True, "access_evidence": "Test grant"}
    )
    assert blockers(approved, source, "example") == []
    rejected = approved.model_copy(
        update={"hf_path": "data/lepcha/lep_train_00006.tar"}
    )
    assert any(
        "pilot shard" in problem for problem in blockers(rejected, source, "example")
    )


def test_no_network_when_disk_reserve_is_unavailable(tmp_path, source, monkeypatch):
    class Disk:
        free = 1

    monkeypatch.setattr(
        "lingua_data.acquisition.transfer.shutil.disk_usage", lambda path: Disk()
    )
    asset = file_asset(b"abc")
    client, transfer = worker(lambda req: pytest.fail("Unexpected network access"))
    with client, pytest.raises(AcquisitionError, match="disk space"):
        acquire(tmp_path, asset, source, transfer, None, resume=False)


def test_legacy_publisher_checksum_is_checked_before_publish(tmp_path, source):
    payload = b"archive text"
    asset = file_asset(payload, expected_sha256=None, expected_md5="0" * 32)
    client, transfer = worker(lambda request: response(payload))
    with client, pytest.raises(AcquisitionError, match="checksum mismatch"):
        acquire(tmp_path, asset, source, transfer, None, resume=False)
    assert not (tmp_path / "raw").exists()


def test_resume_rejects_mismatched_content_range(tmp_path, source):
    payload = b"approved file"
    asset = file_asset(payload)
    staging, manifest = asset_paths(tmp_path, asset)
    staging.mkdir(parents=True)
    partial = staging / "payload.part"
    partial.write_bytes(payload[:4])

    def handler(request):
        assert request.headers["Range"] == "bytes=4-"
        return response(
            payload[3:],
            206,
            **{"Content-Range": f"bytes 3-{len(payload) - 1}/{len(payload)}"},
        )

    client, transfer = worker(handler)
    with client, pytest.raises(AcquisitionError, match="Content-Range"):
        acquire(tmp_path, asset, source, transfer, None, resume=True)
    assert partial.read_bytes() == payload[:4]
    assert not manifest.exists()


@pytest.mark.parametrize(
    "name", ["../word.txt", "/word.txt", "C:/word.txt", "aux.txt", "x/word.txt:stream"]
)
def test_unsafe_member_paths_are_rejected(name):
    with pytest.raises(AcquisitionError, match="unsafe"):
        allowed_path(name, False, {})


@pytest.mark.parametrize("fmt", ["zip", "tar", "tar.gz", "tar.bz2"])
def test_extract_verified_archive_to_derived_store(tmp_path, source, fmt):
    archive_bytes = io.BytesIO()
    if fmt == "zip":
        with zipfile.ZipFile(
            archive_bytes, "w", compression=zipfile.ZIP_DEFLATED
        ) as archive:
            archive.writestr("folder/words.txt", b"sample")
    else:
        mode = {"tar": "w", "tar.gz": "w:gz", "tar.bz2": "w:bz2"}[fmt]
        with tarfile.open(fileobj=archive_bytes, mode=mode) as archive:
            item = tarfile.TarInfo("folder/words.txt")
            item.size = 6
            archive.addfile(item, io.BytesIO(b"sample"))
    data = archive_bytes.getvalue()
    asset = file_asset(data, filename=f"sample.{fmt}", format=fmt)
    client, transfer = worker(lambda request: response(data))
    with client:
        acquire(tmp_path, asset, source, transfer, None, resume=False)
    with pytest.raises(AcquisitionError, match="expanded size"):
        extract(tmp_path, asset, 4, 0)
    result = extract(tmp_path, asset, 1024, 0)
    assert (
        tmp_path / result["path"] / "folder" / "words.txt"
    ).read_bytes() == b"sample"
    assert check(tmp_path, asset)[1].read_bytes() == data


def test_tar_link_is_rejected(tmp_path):
    path = tmp_path / "sample.tar"
    with tarfile.open(path, "w") as archive:
        item = tarfile.TarInfo("link")
        item.type = tarfile.SYMTYPE
        item.linkname = "another-file"
        archive.addfile(item)
    with pytest.raises(AcquisitionError, match="link or special"):
        unpack(path, tmp_path, "tar", 1024)
