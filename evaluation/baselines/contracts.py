"""Review evidence, model registry and input contracts."""

from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REGISTRY = ROOT / "configs" / "baselines.json"
LANGUAGES = ("lep", "sip")
TARGETS = ("eng", "hin")
TASKS = ("asr", "mt", "tts", "ocr")
MODALITY = {"asr": "asr", "mt": "parallel", "tts": "tts", "ocr": "ocr_real"}
Hash = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
Key = Annotated[str, Field(min_length=1, max_length=512, pattern=r"\S")]
Task = Literal["asr", "mt", "tts", "ocr"]
Engine = Literal[
    "ctc", "mms", "whisper", "seq2seq", "nllb", "vits", "paddle", "trocr", "omnilingual"
]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Pin(Strict):
    bytes: int = Field(gt=0)
    sha256: Hash


class Candidate(Strict):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]+$")
    task: Task
    checkpoint: Key
    revision: str = Field(pattern=r"^[a-f0-9]{40}$")
    licence: Key
    licence_scope: Literal["permissive", "noncommercial", "unverified"]
    task_head: Literal["trained", "pretraining"]
    engine: Engine
    placement: Literal["either", "cuda"]
    support: dict[
        Literal["lep", "sip"], Literal["supported", "unsupported", "unverified"]
    ]
    language_codes: dict[str, Key] = Field(default_factory=dict)
    target_codes: dict[str, Key] = Field(default_factory=dict)
    tokenizer_evidence: Key
    evidence: list[str] = Field(min_length=1)
    weights: dict[str, Pin] = Field(default_factory=dict)
    known_training_sources: list[Key] = Field(default_factory=list)

    @model_validator(mode="after")
    def complete(self):
        if set(self.support) != set(LANGUAGES) or any(
            not link.startswith("https://") for link in self.evidence
        ):
            raise ValueError("Both target languages and source evidence are required")
        return self


class Registry(Strict):
    schema_version: Literal[1]
    models: list[Candidate]

    @model_validator(mode="after")
    def unique(self):
        if len({model.id for model in self.models}) != len(self.models):
            raise ValueError("Duplicate model ID")
        return self


class Term(Strict):
    binding: Hash
    source: Key
    accepted_targets: list[Key] = Field(min_length=1, max_length=30)
    review_reference: Key


class Rating(Strict):
    clip_id: Hash
    audio_sha256: Hash
    reviewer: Key
    mos: int = Field(ge=1, le=5)
    transcription: str = Field(max_length=4096)
    blinded: Literal[True]
