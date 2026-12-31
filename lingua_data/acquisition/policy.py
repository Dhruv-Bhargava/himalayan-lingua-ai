"""Validate file-level acquisition decisions against the discovery registry."""

from pathlib import PurePosixPath
from typing import Literal
from urllib.parse import quote, urlsplit

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator

FORMATS = {
    "pdf",
    "wav",
    "mp3",
    "flac",
    "ogg",
    "opus",
    "m4a",
    "aac",
    "csv",
    "tsv",
    "txt",
    "json",
    "jsonl",
    "xml",
    "parquet",
    "png",
    "jpg",
    "jpeg",
    "webp",
    "html",
    "htm",
    "zip",
    "tar",
    "tar.gz",
    "tgz",
    "tar.bz2",
    "tar.xz",
}
OPEN_ACCESS = "immediately downloadable"


class Asset(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$")
    source_id: str
    filename: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,159}$")
    format: str
    revision: str = Field(min_length=1)
    languages: tuple[str, ...] = Field(min_length=1)
    origin: Literal["authentic", "synthetic", "machine-derived", "mixed"]
    url: str | None = None
    hf_repo: str | None = Field(
        default=None, pattern=r"^[A-Za-z0-9_-]+/[A-Za-z0-9_.-]+$"
    )
    hf_path: str | None = None
    expected_bytes: PositiveInt | None = None
    expected_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    expected_md5: str | None = Field(default=None, pattern=r"^[a-f0-9]{32}$")
    approved: bool = False
    licence: str = Field(min_length=1)
    rights_evidence: str = Field(min_length=1)
    training: Literal["allowed", "review-required", "prohibited"]
    redistribution: Literal["allowed", "review-required", "prohibited"]
    access_evidence: str | None = None
    recording_consent_evidence: str | None = None

    @model_validator(mode="after")
    def validate_location(self):
        if self.format not in FORMATS or not self.filename.lower().endswith(
            "." + self.format
        ):
            raise ValueError("Filename must end with a supported format")
        stem = self.filename.split(".")[0].upper()
        if stem in {"CON", "PRN", "AUX", "NUL"} or stem in {
            f"{kind}{number}" for kind in ("COM", "LPT") for number in range(1, 10)
        }:
            raise ValueError("Reserved Windows filename")
        if self.hf_repo is not None:
            if self.url is not None or not self.hf_path:
                raise ValueError("Hub assets require a repository and path only")
            if len(self.revision) != 40 or any(
                c not in "0123456789abcdef" for c in self.revision
            ):
                raise ValueError("Hub downloads must use a pinned commit")
            parts = self.hf_path.split("/")
            if any(part in {"", ".", ".."} or "\\" in part for part in parts):
                raise ValueError("Invalid Hub path")
            if PurePosixPath(self.hf_path).name != self.filename:
                raise ValueError("Hub path and filename differ")
        else:
            parsed = urlsplit(self.url or "")
            if (
                self.hf_path is not None
                or parsed.scheme not in {"http", "https"}
                or not parsed.hostname
                or parsed.username is not None
                or parsed.fragment
            ):
                raise ValueError("HTTP assets require a public HTTP(S) URL")
            if parsed.hostname == "huggingface.co":
                raise ValueError("Use a pinned Hub entry for huggingface.co assets")
        return self

    @property
    def download_url(self):
        if self.url is not None:
            return self.url
        return (
            f"https://huggingface.co/datasets/{self.hf_repo}/resolve/{self.revision}/"
            f"{quote(self.hf_path, safe='/')}"
        )


class Catalogue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1]
    assets: list[Asset]

    @model_validator(mode="after")
    def unique_ids(self):
        if len({asset.id for asset in self.assets}) != len(self.assets):
            raise ValueError("Duplicate asset id")
        return self


def blockers(asset, source, token):
    issues = []
    if (
        not asset.approved
        or not asset.rights_evidence.strip()
        or not asset.licence.strip()
    ):
        issues.append("File-level download approval and licence evidence are required")
    if source["access"] in {"unavailable", "unverified"}:
        issues.append(
            "Update the discovery record with verified access before approval"
        )
    if source["access"] != OPEN_ACCESS and not (asset.access_evidence or "").strip():
        issues.append("Document the applicable access grant for this file and revision")
    if source["access"] == "gated" and (not asset.hf_repo or not token):
        issues.append("Use an approved Hugging Face dataset and set HF_TOKEN locally")
    if not set(asset.languages) <= set(source["languages"]):
        issues.append("Asset language codes must match the verified source")
    modalities = " ".join(source["modality"]).lower()
    is_recording = asset.format in {
        "wav",
        "mp3",
        "flac",
        "ogg",
        "opus",
        "m4a",
        "aac",
    } or any(term in modalities for term in ("speech", "recording", "audio"))
    if (
        is_recording
        and asset.origin != "synthetic"
        and not (asset.recording_consent_evidence or "").strip()
    ):
        issues.append("Document recording consent for this acquisition purpose")
    is_bhartiocr = (
        asset.source_id == "bhartiocr-lep"
        or (asset.hf_repo or "").lower() == "broadintelligencelabs/bhartiocr"
    )
    if is_bhartiocr and (
        asset.source_id != "bhartiocr-lep"
        or asset.languages != ("lep",)
        or asset.hf_repo != "broadintelligencelabs/BhartiOCR"
        or asset.hf_path != "data/lepcha/lep_train_00005.tar"
        or asset.revision != source["revision"]
        or asset.origin != "synthetic"
    ):
        issues.append(
            "Only the exact catalogued Lepcha synthetic pilot shard is eligible"
        )
    return issues
