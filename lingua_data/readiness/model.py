"""Versioned candidate and review evidence contracts for dataset releases."""

import hashlib
import json
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

VERSION = "phase09-v1"
LANGUAGES = ("lep", "sip")
MODALITIES = (
    "monolingual",
    "parallel",
    "asr",
    "unlabelled",
    "tts",
    "ocr_synthetic",
    "ocr_real",
    "pronunciation",
)
SCRIPTS = {
    "lep": "Lepc",
    "sip": "Tibt",
    "bod": "Tibt",
    "dzo": "Tibt",
    "eng": "Latn",
    "hin": "Deva",
}
GROUPS = ("speaker", "session", "document", "family")
SPLITS = ("train", "validation", "test")
Hash = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
Key = Annotated[str, Field(min_length=1, max_length=512, pattern=r"\S")]
Text = Annotated[str, Field(max_length=32768)]


def canonical(value):
    return json.dumps(
        value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def digest(value):
    return hashlib.sha256(canonical(value).encode("ascii")).hexdigest()


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def contained(root, relative):
    path = Path(relative)
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise ValueError("Expected a path relative to its input root")
    result = (root / path).resolve()
    if not result.is_relative_to(root.resolve()):
        raise ValueError("Input path escapes its root")
    return result


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Source(Strict):
    asset_id: Key
    sha256: Hash
    locator: Key
    language: Literal["lep", "sip", "bod", "dzo", "eng", "hin"]


class Vote(Strict):
    reviewer: Key
    role: Literal["reviewer", "expert", "adjudicator"]
    decision: Literal["approve", "reject", "correct"]
    annotation_sha256: Hash
    reference: Key


class Candidate(Strict):
    id: Key
    language: Literal["lep", "sip", "bod", "dzo"] | None
    script: Literal["Lepc", "Tibt"]
    modality: Literal[
        "monolingual",
        "parallel",
        "asr",
        "unlabelled",
        "tts",
        "ocr_synthetic",
        "ocr_real",
        "pronunciation",
    ]
    origin: Literal["authentic", "synthetic", "machine-derived", "engineering_fixture"]
    text: Text = ""
    original_text: Text = ""
    translation: Text = ""
    original_translation: Text = ""
    target_language: Literal["eng", "hin"] | None = None
    sources: list[Source] = Field(default_factory=list, max_length=4)
    groups: dict[Literal["speaker", "session", "document", "family"], list[Key]] = (
        Field(default_factory=dict)
    )
    media: Key | None = None
    media_sha256: Hash | None = None
    pcm_sha256: Hash | None = None
    duration_ms: int = Field(default=0, ge=0, le=180000)
    consent_reference: Key | None = None
    synthesis_reference: Key | None = None
    language_evidence: Key | None = None
    state: Key = "pending"
    issues: list[Key] = Field(default_factory=list)
    votes: list[Vote] = Field(default_factory=list)
    community_id: Key | None = None
    community_revision: int | None = Field(default=None, ge=1)
    unit: Key | None = None
    font_licence: Key | None = None
    font_sha256: Hash | None = None
    font_licence_url: Key | None = None
    region: list[int] | None = Field(default=None, min_length=4, max_length=4)
    page: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def identity(self):
        if (self.language is None) != (self.origin == "engineering_fixture"):
            raise ValueError("Only engineering fixtures may omit language")
        if self.language is not None and SCRIPTS[self.language] != self.script:
            raise ValueError("Declared script conflicts with language")
        if self.modality == "parallel" and not self.target_language:
            raise ValueError("A translation pair needs a target language")
        if any(not values or len(values) > 16 for values in self.groups.values()):
            raise ValueError("Provide up to 16 nonempty keys per group dimension")
        if any(
            len(value.encode("utf-8")) > 32768
            for value in (
                self.text,
                self.original_text,
                self.translation,
                self.original_translation,
            )
        ):
            raise ValueError("Text fields are limited to 32 KiB of valid UTF-8 each")
        return self

    @property
    def annotation_sha256(self):
        from lingua_data.corpus.quality import normalize

        return digest([normalize(self.text), normalize(self.translation)])

    @property
    def binding(self):
        return digest(self.model_dump(exclude={"votes", "state", "issues", "media"}))


class Attestation(Strict):
    binding: Hash
    votes: list[Vote] = Field(default_factory=list, max_length=16)
    # Global alias IDs connect related material across independently acquired sources.
    groups: dict[Literal["speaker", "session", "document", "family"], list[Key]] = (
        Field(default_factory=dict)
    )
    evaluation_reference: Key | None = None
    cloud_reference: Key | None = None
    media_sha256: Hash | None = None
    withdrawn: bool = False


def annotation_review(record, extra):
    votes = {}
    for vote in (*record.votes, *extra):
        key = vote.reviewer.casefold()
        if key in votes and votes[key] != vote:
            return "Bronze", "conflicting_review_identity"
        votes[key] = vote
    independent = [v for v in votes.values() if v.role != "adjudicator"]
    if record.state in {"rejected", "withdrawn"}:
        return "Bronze", record.state
    if not independent:
        return "Bronze", "unreviewed"
    outcome = {(v.decision, v.annotation_sha256) for v in independent}
    adjudicators = [v for v in votes.values() if v.role == "adjudicator"]
    agreed = ("approve", record.annotation_sha256)
    if outcome == {agreed}:
        tier = (
            "Gold"
            if len(independent) >= 2 and any(v.role == "expert" for v in independent)
            else "Silver"
        )
        return tier, "agreed" if len(independent) >= 2 else "single_review"
    if len(independent) >= 2 and len(adjudicators) == 1:
        verdict = adjudicators[0]
        if (verdict.decision, verdict.annotation_sha256) == agreed:
            return "Silver", "adjudicated"
    return "Bronze", "disagreement_or_nonapproval"
