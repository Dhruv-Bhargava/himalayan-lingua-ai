"""Configuration for a single target script, stage and recognizer."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    language: Literal["lep", "sip"]
    architecture: Literal["ctc", "trocr"] = "ctc"
    stage: Literal["synthetic", "real"] = "synthetic"
    seed: int = Field(default=1019, ge=0, le=2**32 - 1)
    epochs: int = Field(default=20, ge=1, le=200)
    batch: int = Field(default=8, ge=1, le=64)
    micro_batch: int = Field(default=2, ge=1, le=8)
    checkpoint_every: int = Field(default=25, ge=1, le=1000)
    patience: int = Field(default=4, ge=1, le=30)
    learning_rate: float = Field(default=0.0005, gt=0, le=0.1)
    precision: Literal["auto", "fp32", "fp16", "bf16"] = "auto"
    gpu_index: int = Field(default=0, ge=0, le=15)
    max_width: int = Field(default=768, ge=128, le=1280)
    max_tokens: int = Field(default=160, ge=16, le=256)
    profile: Literal["tiny", "small"] = "tiny"
