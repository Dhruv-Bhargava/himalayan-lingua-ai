"""Typed, local consent and segmentation records."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Nonempty = Annotated[str, Field(min_length=1, max_length=1024, pattern=r"\S")]
Identifier = Annotated[
    str, Field(pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$", max_length=120)
]
Language = Literal["lep", "sip"]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class Consent(Strict):
    reference: Nonempty
    local_processing: bool
    asr_training: bool = False
    unlabelled_processing: bool = False
    tts_training: bool = False
    synthesis_evidence: Nonempty | None = None
    research_only: bool = True
    withdrawn: bool = False


class Conditions(Strict):
    setting: Literal["studio", "quiet_room", "field", "telephone", "unknown"] = (
        "unknown"
    )
    device: Literal["studio_microphone", "recorder", "phone", "unknown"] = "unknown"
    noise: Literal["low", "moderate", "high", "unknown"] = "unknown"
    single_speaker: bool = False
    quality_review_reference: Nonempty | None = None


class Transcript(Strict):
    start_ms: int = Field(ge=0)
    end_ms: int = Field(gt=0)
    text: str = Field(min_length=1, max_length=8192, pattern=r"\S")
    reference: Nonempty

    @model_validator(mode="after")
    def valid_interval(self):
        if self.end_ms <= self.start_ms:
            raise ValueError("Transcript end must follow its start")
        return self


class Recording(Strict):
    id: Identifier
    asset_id: Identifier
    language: Language
    language_evidence: Nonempty
    speaker_key: Nonempty
    session_key: Nonempty
    kind: Literal["isolated_word", "read_speech", "spontaneous_speech", "song"]
    consent: Consent
    conditions: Conditions = Field(default_factory=Conditions)
    parquet_row: int | None = Field(default=None, ge=0)
    audio_column: Identifier = "audio"
    language_column: str | None = Field(
        default=None, pattern=r"^[A-Za-z_][A-Za-z0-9_]*$"
    )
    transcript_column: str | None = Field(
        default=None, pattern=r"^[A-Za-z_][A-Za-z0-9_]*$"
    )
    transcripts: tuple[Transcript, ...] = Field(default=(), max_length=1000)

    @model_validator(mode="after")
    def scoped_intervals(self):
        last = 0
        for interval in self.transcripts:
            if interval.start_ms < last:
                raise ValueError(
                    "Transcript intervals must be ordered and nonoverlapping"
                )
            last = interval.end_ms
        if self.transcript_column and (self.parquet_row is None or self.transcripts):
            raise ValueError(
                "Use either explicit timed transcripts or an authenticated Parquet row transcript"
            )
        return self


class SourceLead(Strict):
    source: Identifier
    disposition: Nonempty


class Plan(Strict):
    schema_version: Literal[1]
    recordings: tuple[Recording, ...]
    leads: tuple[SourceLead, ...] = ()

    @model_validator(mode="after")
    def unique_records(self):
        if len({rec.id for rec in self.recordings}) != len(self.recordings):
            raise ValueError("Duplicate recording ID")
        return self


class Review(Strict):
    segment_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    reviewer: Identifier
    evidence: Nonempty
    decision: Literal["approved", "rejected"]
    text: str | None = Field(default=None, max_length=8192, pattern=r"\S")
    reviewed_at: Nonempty | None = None
