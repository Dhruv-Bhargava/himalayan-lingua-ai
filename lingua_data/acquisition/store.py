"""Publish verified files and provenance without overwriting raw objects."""

import hashlib
import json
import os
import stat
from contextlib import contextmanager
from datetime import UTC, datetime

from .transfer import CHUNK, AcquisitionError, write_json


@contextmanager
def exclusive(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise AcquisitionError(
                "Another acquisition worker is active in this dataset root"
            ) from None
        yield


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def asset_paths(root, asset):
    staging = root / "acquisition-staging" / asset.id
    return staging, root / "manifests" / "acquisition" / f"{asset.id}.json"


def matches_md5(path, expected):
    if expected is None:
        return True
    with path.open("rb") as handle:
        checksum = hashlib.file_digest(
            handle, lambda: hashlib.md5(usedforsecurity=False)
        )
    return checksum.hexdigest() == expected


def identity(asset):
    return {
        "source_id": asset.source_id,
        "url": asset.download_url,
        "revision": asset.revision,
        "filename": asset.filename,
        "languages": list(asset.languages),
        "origin": asset.origin,
        "expected_bytes": asset.expected_bytes,
        "expected_sha256": asset.expected_sha256,
        **({"expected_md5": asset.expected_md5} if asset.expected_md5 else {}),
    }


def check(root, asset):
    _, manifest_path = asset_paths(root, asset)
    if not manifest_path.exists():
        raise AcquisitionError("No completed manifest for this asset")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    digest = data.get("sha256", "")
    if (
        data.get("schema_version") != 1
        or data.get("asset_id") != asset.id
        or data.get("identity") != identity(asset)
        or not isinstance(digest, str)
        or len(digest) != 64
        or any(ch not in "0123456789abcdef" for ch in digest)
    ):
        raise AcquisitionError("Manifest does not match the selected asset")
    raw = root / "raw" / asset.id / digest / asset.filename
    if (
        not raw.is_file()
        or raw.stat().st_size != data.get("bytes")
        or sha256(raw) != digest
        or not matches_md5(raw, asset.expected_md5)
        or (asset.expected_sha256 is not None and digest != asset.expected_sha256)
        or (
            asset.expected_bytes is not None
            and raw.stat().st_size != asset.expected_bytes
        )
    ):
        raise AcquisitionError("Raw file missing or integrity verification failed")
    return data, raw


def acquire(root, asset, source, transfer, token, *, resume):
    staging, manifest_path = asset_paths(root, asset)
    with exclusive(staging.parent / "worker.lock"):
        staging.mkdir(parents=True, exist_ok=True)
        if manifest_path.exists():
            return check(root, asset)[0]

        part = staging / "payload.part"
        checkpoint = staging / "transfer.json"
        selected = staging / "identity.json"
        current = identity(asset)
        if (
            selected.exists()
            and json.loads(selected.read_text(encoding="utf-8")) != current
        ):
            raise AcquisitionError(
                "Asset identity changed; use a new asset ID for the new version"
            )
        if not resume and part.exists():
            raise AcquisitionError("Partial transfer exists; use resume")
        if not selected.exists():
            write_json(selected, current)

        size, etag = transfer.fetch(asset, part, checkpoint, token)
        digest = sha256(part)
        if (
            asset.expected_sha256 and digest != asset.expected_sha256
        ) or not matches_md5(part, asset.expected_md5):
            part.unlink()
            checkpoint.unlink(missing_ok=True)
            raise AcquisitionError(
                "Publisher checksum mismatch; downloaded object discarded"
            )

        destination = root / "raw" / asset.id / digest / asset.filename
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            if destination.stat().st_size != size or sha256(destination) != digest:
                raise AcquisitionError(
                    "Cannot overwrite an existing raw object that fails verification"
                )
            part.unlink()
        else:
            part.replace(destination)
        destination.chmod(stat.S_IREAD)

        verification = "locally recorded SHA-256"
        if asset.expected_sha256:
            verification = "matched publisher SHA-256"
        if asset.expected_md5:
            verification += "; matched publisher MD5"
        data = {
            "schema_version": 1,
            "asset_id": asset.id,
            "identity": current,
            "source_url": source["url"],
            "source_evidence_urls": source["evidence_urls"],
            "source_access": source["access"],
            "downloaded_at": datetime.now(UTC).isoformat(),
            "bytes": size,
            "sha256": digest,
            "verification": verification,
            "etag": etag,
            "raw_path": destination.relative_to(root).as_posix(),
            "format": asset.format,
            "licence": asset.licence,
            "rights_evidence": asset.rights_evidence,
            "training": asset.training,
            "redistribution": asset.redistribution,
            "access_evidence": asset.access_evidence,
            "recording_consent_evidence": asset.recording_consent_evidence,
            "linguistic_validation": "unreviewed",
            "linguistic_validation_requirements": source["linguistic_validation"],
        }
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        write_json(manifest_path, data)
        checkpoint.unlink(missing_ok=True)
        return check(root, asset)[0]
