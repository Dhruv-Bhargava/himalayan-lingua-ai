"""Validate frozen Phase 09 holdouts and make evaluation-only cloud bundles."""

import os
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

from training.cloud.data import (
    dump,
    file_hash,
    hash_value,
    metadata,
    relative_file,
    require_space,
    rows,
    verify_bundle,
)

from .contracts import MODALITY

SCRIPTS = {"lep": "Lepc", "sip": "Tibt"}
SPLITS = ("validation", "test")


class MissingBenchmark:
    @property
    def identity(self):
        return {
            "release_sha256": None,
            "evaluation_sha256": None,
            "scope": "local",
            "provider": None,
        }

    @staticmethod
    def capture(task, language, split, target):
        return 0, 0, set()


def check_local(release, community, ledger):
    from lingua_data.readiness.__main__ import check_withdrawals
    from lingua_data.readiness.release import verify

    seal = verify(release)
    check_withdrawals(release, community, ledger)
    return seal


class Benchmark:
    def __init__(self, root, seal, scope, provider=None, denylist=None):
        self.root = root
        self.seal = seal
        self.scope = scope
        self.provider = provider
        self.evaluation = metadata(root / "evaluation.lock.json")
        self.revoked = (
            {row["binding"] for row in rows(denylist) if row.get("withdrawn")}
            if denylist
            else set()
        )
        if self.revoked:
            for path in self.evaluation["files"]:
                for row in rows(relative_file(root, path)):
                    if row.get("binding") in self.revoked:
                        raise ValueError("Frozen benchmark contains a withdrawn record")

    @classmethod
    def local(cls, release, community, ledger):
        seal = check_local(release, community, ledger)
        return cls(release / "data" / "local", seal["content_sha256"], "local")

    @classmethod
    def cloud(cls, root, expected, provider, denylist):
        seal = verify_bundle(root, expected, provider)
        if seal.get("purpose") != "benchmark":
            raise ValueError("Use a Phase 11 evaluation-only cloud bundle")
        return cls(root, seal["release_sha256"], "cloud", provider, denylist)

    @property
    def identity(self):
        return {
            "release_sha256": self.seal,
            "evaluation_sha256": self.evaluation["evaluation_sha256"],
            "scope": self.scope,
            "provider": self.provider,
        }

    def select(self, task, language, split, target=None):
        name = f"{language}/{MODALITY[task]}/{split}.jsonl"
        if name not in self.evaluation["files"]:
            return
        for row in rows(relative_file(self.root, name)):
            if row.get("binding") in self.revoked:
                raise ValueError("Benchmark contains a withdrawn record")
            if (
                row.get("schema_version") != 1
                or row.get("language") != language
                or row.get("script") != SCRIPTS[language]
                or row.get("split") != split
                or row.get("modality") != MODALITY[task]
                or row.get("origin") != "authentic"
                or row.get("tier") != "Gold"
                or not row.get("group_id")
                or not row.get("binding")
                or not row.get("evaluation_reference")
                or not row.get("source_rights")
                or (self.scope == "cloud" and not row.get("cloud_reference"))
            ):
                raise ValueError(
                    "Frozen row failed eligibility, tier, provenance or language checks"
                )
            if task == "mt" and row.get("target_language") != target:
                continue
            if task in {"asr", "tts"} and not row.get("consent_reference"):
                raise ValueError(
                    "Recording consent is missing from the frozen reference"
                )
            if task == "tts" and not row.get("synthesis_reference"):
                raise ValueError(
                    "Explicit synthesis permission is missing from the frozen reference"
                )
            if not str(row.get("text", "")).strip() or (
                task == "mt" and not str(row.get("translation", "")).strip()
            ):
                raise ValueError("Frozen benchmark includes an empty reference")
            if task in {"ocr", "asr", "tts"}:
                relative_file(self.root, row["media"]["path"])
            yield row

    def capture(self, task, language, split, target=None):
        count = 0
        duration = 0
        source_evidence = set()
        for row in self.select(task, language, split, target):
            count += 1
            duration += row.get("duration_ms", 0) or 0
            for source in row["source_rights"]:
                source_evidence.update(
                    str(source[key]).casefold()
                    for key in ("asset_id", "source", "source_url", "download_url")
                    if source.get(key)
                )
        return count, duration, source_evidence


def pack_cloud(release, output, provider, reference, max_mib, community, ledger):
    seal = check_local(release, community, ledger)
    root = release / "data" / "cloud"
    prefix = "data/cloud/"
    cloud_files = {
        key[len(prefix) :]: item
        for key, item in seal["files"].items()
        if key.startswith(prefix)
    }
    evaluation = metadata(root / "evaluation.lock.json")
    selected = set(evaluation["files"]) | {"evaluation.lock.json"}
    count = 0
    for path in evaluation["files"]:
        for row in rows(relative_file(root, path)):
            if not row.get("cloud_reference") or not row.get("evaluation_reference"):
                raise ValueError(
                    "Missing cloud or benchmark permission in frozen holdout"
                )
            count += 1
            if media := row.get("media"):
                selected.add(media["path"])
    if not count:
        raise ValueError("No eligible cloud validation or test rows are available")
    files = {key: cloud_files[key] for key in sorted(selected)}
    limit = max_mib * 1024**2
    size = sum(evidence["bytes"] for evidence in files.values())
    if size > limit or output.exists() or not reference.strip():
        raise ValueError(
            "Choose a fresh output, an authorization reference and a sufficient size budget"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    require_space(output.parent, size)
    lock = {
        "schema_version": 1,
        "purpose": "benchmark",
        "provider": provider,
        "authorization_reference": reference,
        "release_sha256": seal["content_sha256"],
        "evaluation_sha256": evaluation["evaluation_sha256"],
        "files": files,
    }
    lock["bundle_sha256"] = hash_value(lock)
    with TemporaryDirectory(dir=output.parent) as scratch:
        temp = Path(scratch) / "bench.zip"
        with zipfile.ZipFile(
            temp, "w", compression=zipfile.ZIP_STORED, allowZip64=False
        ) as archive:
            for name in files:
                data = relative_file(root, name)
                if file_hash(data) != files[name]["sha256"]:
                    raise ValueError("Frozen cloud release changed while packaging")
                archive.write(data, name)
            archive.writestr("cloud.lock.json", dump(lock) + "\n")
        if temp.stat().st_size > limit:
            raise ValueError("Complete archive exceeds the configured byte limit")
        archive_hash = file_hash(temp)
        os.replace(temp, output)
    return {
        "archive_sha256": archive_hash,
        "bundle_sha256": lock["bundle_sha256"],
        "evaluation_sha256": lock["evaluation_sha256"],
        "evaluation_rows": count,
        "bytes": output.stat().st_size,
    }
