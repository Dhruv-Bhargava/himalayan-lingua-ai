"""Contracts shared across Colab, Kaggle, and local engineering smoke tests."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Task = Literal["ocr", "asr", "mt", "tts"]
TASKS = ("ocr", "asr", "mt", "tts")
MODALITIES = {
    "ocr": ("ocr_synthetic", "ocr_real"),
    "asr": ("asr",),
    "mt": ("parallel",),
    "tts": ("tts",),
}


class RunConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    task: Task
    language: Literal["lep", "sip"]
    target_language: Literal["eng", "hin"] | None = None
    model: Literal["auto", "tiny", "small", "base"] = "auto"
    precision: Literal["auto", "fp32", "fp16", "bf16"] = "auto"
    gpu_index: int = Field(default=0, ge=0, le=15)
    seed: int = Field(default=1019, ge=0, le=2**32 - 1)
    target_batch: int = Field(default=16, ge=1, le=256)
    micro_batch_cap: int = Field(default=8, ge=1, le=64)
    learning_rate: float = Field(default=0.0005, gt=0, le=1)
    epochs: int = Field(default=3, ge=1, le=200)
    max_updates: int = Field(default=200, ge=1, le=250_000)
    checkpoint_every: int = Field(default=20, ge=1, le=10_000)
    grad_clip: float = Field(default=1.0, gt=0, le=100)
    max_audio_seconds: int = Field(default=16, ge=1, le=60)
    max_image_width: int = Field(default=640, ge=128, le=1600)
    max_text_bytes: int = Field(default=512, ge=64, le=2048)

    @model_validator(mode="after")
    def validate_task(self):
        if (self.task == "mt") != (self.target_language is not None):
            raise ValueError("Specify a target language only for MT")
        return self

    @classmethod
    def load(cls, path: Path):
        return cls.model_validate_json(path.read_bytes())


@dataclass(frozen=True)
class Profile:
    width: int
    layers: int
    micro_batch: int
    min_free_mib: int


PROFILES = {
    "tiny": Profile(64, 1, 2, 768),
    "small": Profile(128, 2, 4, 3000),
    "base": Profile(256, 3, 8, 7000),
}
