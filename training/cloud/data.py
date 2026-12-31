"""Build, mount, and verify a private, provider-bound Phase 09 cloud subset."""

import hashlib
import json
import os
import re
import shutil
import sqlite3
import zipfile
from contextlib import closing
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from .config import MODALITIES

FILES_LIMIT = 64 * 1024 * 1024
ROW_LIMIT = 1024 * 1024
BUNDLE_VERSION = 1
SHASUM = re.compile(r"[a-f0-9]{64}")


def dump(value):
    return json.dumps(
        value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def hash_value(value):
    return hashlib.sha256(dump(value).encode()).hexdigest()


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def relative_file(root, name):
    relative = PurePosixPath(name)
    if (
        relative.is_absolute()
        or not relative.parts
        or relative.as_posix() != name
        or any(
            piece in {".", ".."} or ":" in piece or "\\" in piece
            for piece in relative.parts
        )
    ):
        raise ValueError("Invalid relative bundle path")
    path = root.joinpath(*relative.parts)
    if not path.resolve().is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError("Bundle file is missing or escapes its root")
    return path


def metadata(path):
    with path.open("rb") as stream:
        payload = stream.read(FILES_LIMIT + 1)
    if len(payload) > FILES_LIMIT:
        raise ValueError("Bundle metadata exceeds its byte limit")
    return json.loads(payload)


def rows(path):
    with path.open("rb") as stream:
        while line := stream.readline(ROW_LIMIT + 1):
            if len(line) > ROW_LIMIT:
                raise ValueError("Manifest row exceeds its byte limit")
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("Malformed manifest row")
                yield row


def from_release(
    release, output, provider, authorization_reference, community, ledger, max_mib
):
    from lingua_data.readiness.__main__ import check_withdrawals
    from lingua_data.readiness.release import verify

    release_lock = verify(release)
    check_withdrawals(release, community, ledger)
    cloud = release / "data" / "cloud"
    prefix = "data/cloud/"
    files = {
        key[len(prefix) :]: value
        for key, value in release_lock["files"].items()
        if key.startswith(prefix)
    }
    manifest_has_data = any(
        name.endswith("/train.jsonl") and data["bytes"] for name, data in files.items()
    )
    if not manifest_has_data:
        raise ValueError(
            "The verified release has zero cloud training rows. Acquire and clear data first."
        )
    if not authorization_reference.strip():
        raise ValueError(
            "Record authorization for this specific private provider destination"
        )
    size = sum(item["bytes"] for item in files.values())
    if size > max_mib * 1024**2:
        raise ValueError("Cloud subset exceeds the requested bundle size cap")
    lock = {
        "schema_version": BUNDLE_VERSION,
        "provider": provider,
        "authorization_reference": authorization_reference,
        "release_sha256": release_lock["content_sha256"],
        "files": files,
        "evaluation_sha256": metadata(cloud / "evaluation.lock.json")[
            "evaluation_sha256"
        ],
    }
    lock["bundle_sha256"] = hash_value(lock)
    if output.exists():
        raise ValueError("Bundle output already exists")
    output.parent.mkdir(parents=True, exist_ok=True)
    require_space(output.parent, size)
    with TemporaryDirectory(dir=output.parent) as scratch:
        temp = Path(scratch) / "bundle.zip"
        with zipfile.ZipFile(
            temp, "w", compression=zipfile.ZIP_STORED, allowZip64=False
        ) as archive:
            for name in sorted(files):
                source = relative_file(cloud, name)
                if file_hash(source) != files[name]["sha256"]:
                    raise ValueError("Cloud release changed while packing")
                archive.write(source, name)
            archive.writestr("cloud.lock.json", dump(lock) + "\n")
        if temp.stat().st_size > max_mib * 1024**2:
            raise ValueError("ZIP including metadata exceeds the bundle size limit")
        archive_hash = file_hash(temp)
        os.replace(temp, output)
    return {
        "bundle_sha256": lock["bundle_sha256"],
        "archive_sha256": archive_hash,
        "bytes": output.stat().st_size,
    }


def require_space(path, size):
    if shutil.disk_usage(path).free < size + 128 * 1024**2:
        raise ValueError("Insufficient free disk space with a 128 MiB reserve")


def verify_bundle(root, expected, provider):
    root = root.resolve()
    lock = metadata(relative_file(root, "cloud.lock.json"))
    fields = {key: value for key, value in lock.items() if key != "bundle_sha256"}
    if (
        not SHASUM.fullmatch(expected)
        or hash_value(fields) != expected
        or lock.get("bundle_sha256") != expected
        or lock.get("schema_version") != BUNDLE_VERSION
        or lock.get("provider") != provider
        or not str(lock.get("authorization_reference", "")).strip()
    ):
        raise ValueError("Bundle fingerprint or provider approval does not match")
    files = lock["files"]
    actual = set()
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError("Symbolic links are excluded from bundle contents")
        if path.is_file():
            actual.add(path.relative_to(root).as_posix())
    if actual != set(files) | {"cloud.lock.json"}:
        raise ValueError("Bundle has missing or extra files")
    for name, evidence in files.items():
        path = relative_file(root, name)
        if (
            path.stat().st_size != evidence["bytes"]
            or file_hash(path) != evidence["sha256"]
        ):
            raise ValueError(f"Integrity check failed for {name}")
    eval_lock = metadata(root / "evaluation.lock.json")
    evaluation = {
        name: evidence
        for name, evidence in files.items()
        if name.endswith(("/validation.jsonl", "/test.jsonl"))
    }
    if (
        eval_lock["files"] != evaluation
        or eval_lock["evaluation_sha256"] != hash_value(evaluation)
        or lock["evaluation_sha256"] != hash_value(evaluation)
    ):
        raise ValueError("Frozen evaluation manifest hashes differ")
    return lock


def mount(source, output, expected, provider, archive_sha256, max_mib):
    from lingua_data.acquisition.archives import unpack

    if source.is_dir():
        return verify_bundle(source, expected, provider)
    if (
        not source.is_file()
        or not archive_sha256
        or not SHASUM.fullmatch(archive_sha256)
    ):
        raise ValueError(
            "Mounting an archive requires its independently recorded SHA-256"
        )
    budget = max_mib * 1024**2
    if source.stat().st_size > budget or file_hash(source) != archive_sha256:
        raise ValueError("Archive exceeds the limit or has a different SHA-256")
    if not output or output.exists():
        raise ValueError("Select a fresh output directory for the archive")
    output.parent.mkdir(parents=True, exist_ok=True)
    require_space(output.parent, budget)
    with TemporaryDirectory(dir=output.parent) as scratch:
        temp = Path(scratch) / "verified"
        temp.mkdir()
        unpack(source, temp, "zip", budget)
        verified = verify_bundle(temp, expected, provider)
        os.replace(temp, output)
    return verified


def provider_secret(provider, name):
    if provider == "colab":
        from google.colab import userdata

        return userdata.get(name)
    if provider == "kaggle":
        from kaggle_secrets import UserSecretsClient

        return UserSecretsClient().get_secret(name)
    raise ValueError("Unsupported provider secret store")


def download(url, destination, host, sha256, max_mib, token=None):
    import httpx

    parsed = urlsplit(url)
    if (
        parsed.scheme != "https"
        or parsed.hostname != host
        or parsed.username
        or parsed.password
        or parsed.fragment
        or parsed.query
        or not SHASUM.fullmatch(sha256)
    ):
        raise ValueError(
            "Require an approved HTTPS host, a plain URL, and an expected SHA-256"
        )
    if destination.exists():
        raise ValueError("Download destination already exists")
    destination.parent.mkdir(parents=True, exist_ok=True)
    budget = max_mib * 1024**2
    require_space(destination.parent, budget)
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    with TemporaryDirectory(dir=destination.parent) as scratch:
        partial = Path(scratch) / "download"
        digest = hashlib.sha256()
        size = 0
        try:
            with (
                httpx.stream(
                    "GET", url, headers=headers, follow_redirects=False, timeout=30
                ) as response,
                partial.open("wb") as file,
            ):
                response.raise_for_status()
                for chunk in response.iter_bytes(chunk_size=128 * 1024):
                    size += len(chunk)
                    if size > budget:
                        raise ValueError("Download exceeds the configured size limit")
                    digest.update(chunk)
                    file.write(chunk)
        except httpx.HTTPError as error:
            raise ValueError(
                f"Dataset download failed ({type(error).__name__})"
            ) from error
        if not size or digest.hexdigest() != sha256:
            raise ValueError("Dataset archive failed SHA-256 verification")
        os.replace(partial, destination)


def validate_record(row, split, modality, language, files):
    if (
        row.get("schema_version") != 1
        or row.get("split") != split
        or row.get("modality") != modality
        or row.get("language") != language
        or not row.get("cloud_reference")
        or not row.get("binding")
        or not row.get("group_id")
        or row.get("origin") not in {"authentic", "synthetic", "machine-derived"}
    ):
        raise ValueError(
            "Manifest row has invalid provenance, language, or cloud scope"
        )
    if split != "train":
        if (
            row.get("tier") != "Gold"
            or row.get("origin") != "authentic"
            or not row.get("evaluation_reference")
        ):
            raise ValueError(
                "Evaluation requires authentic Gold material and explicit benchmark permission"
            )
    elif (
        row.get("tier") not in {"Silver", "Gold"}
        or not row.get("source_rights")
        or any(
            source.get("training_permission") != "allowed"
            for source in row["source_rights"]
        )
    ):
        raise ValueError("Training row lacks review or affirmative licence evidence")
    if modality in {"asr", "tts"} and not row.get("consent_reference"):
        raise ValueError("Recording consent is absent")
    if modality == "tts" and not row.get("synthesis_reference"):
        raise ValueError("Synthesis consent is absent")
    if modality in {"asr", "tts", "ocr_real", "ocr_synthetic"}:
        media = row.get("media") or {}
        recorded = {name: media.get(name) for name in ("sha256", "bytes")}
        if (
            not media.get("path", "").startswith("media/")
            or files.get(media["path"]) != recorded
        ):
            raise ValueError("Media reference is missing from the verified bundle")
    if not str(row.get("text", "")).strip() or (
        modality == "parallel" and not str(row.get("translation", "")).strip()
    ):
        raise ValueError("Labelled training and evaluation require reference text")


class Dataset:
    def __init__(self, root, lock, config, denylist=None):
        self.root, self.lock, self.config = root, lock, config
        self.revoked = set()
        if denylist:
            self.revoked = {
                entry["binding"] for entry in rows(denylist) if entry.get("withdrawn")
            }

    def select(self, split):
        for modality in MODALITIES[self.config.task]:
            if split != "train" and modality == "ocr_synthetic":
                continue
            path = self.root / self.config.language / modality / f"{split}.jsonl"
            if not path.is_file():
                continue
            for row in rows(path):
                validate_record(
                    row, split, modality, self.config.language, self.lock["files"]
                )
                if (
                    not self.config.target_language
                    or row.get("target_language") == self.config.target_language
                ):
                    yield row

    def validate(self):
        counts = dict.fromkeys(("train", "validation", "test"), 0)
        with (
            TemporaryDirectory() as scratch,
            closing(sqlite3.connect(Path(scratch) / "groups.sqlite3")) as db,
        ):
            db.execute("CREATE TABLE seen (key TEXT PRIMARY KEY, split TEXT)")
            for name in sorted(self.lock["files"]):
                parts = PurePosixPath(name).parts
                if len(parts) != 3 or parts[-1] not in {
                    "train.jsonl",
                    "validation.jsonl",
                    "test.jsonl",
                }:
                    continue
                _lang, _modality, filename = parts
                split = filename.removesuffix(".jsonl")
                for row in rows(self.root / name):
                    if row.get("binding") in self.revoked:
                        raise ValueError(
                            "The cloud bundle contains withdrawn material. Repack the current release."
                        )
                    key_groups = row.get("group_keys", {})
                    keys = [
                        row["group_id"],
                        row["binding"],
                        *(key for family in key_groups.values() for key in family),
                    ]
                    for key in keys:
                        db.execute(
                            "INSERT OR IGNORE INTO seen VALUES(?,?)", (key, split)
                        )
                        if (
                            db.execute(
                                "SELECT split FROM seen WHERE key=?", (key,)
                            ).fetchone()[0]
                            != split
                        ):
                            raise ValueError(
                                "A record or correlated group crosses frozen splits"
                            )
            for split in counts:
                counts[split] = sum(1 for _ in self.select(split))
        return counts

    def ready(self):
        card = (self.root / "DATASET_CARD.md").read_text(encoding="utf-8")
        for line in card.splitlines():
            fields = [field.strip() for field in line.strip("|").split("|")]
            if (
                len(fields) >= 3
                and fields[0] == self.config.language
                and fields[1] in MODALITIES[self.config.task]
                and fields[2] in {"PILOT_READY", "TRAINING_READY"}
            ):
                return True
        return False
