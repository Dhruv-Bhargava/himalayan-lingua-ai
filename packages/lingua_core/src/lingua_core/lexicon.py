"""Source-scoped schemas and transcription interfaces for reviewed linguistic data."""

from typing import Annotated, Literal, Protocol

import unicodedata2 as ucd
from pydantic import BaseModel, ConfigDict, Field, model_validator

LanguageCode = Annotated[str, Field(pattern=r"^[a-z]{3}$")]
ScriptCode = Annotated[str, Field(pattern=r"^[A-Z][a-z]{3}$")]
Nonempty = Annotated[str, Field(min_length=1, pattern=r"\S")]


class LinguisticEvidence(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    source_id: Nonempty
    locator: Nonempty
    licence: Nonempty
    origin: Literal["authentic", "synthetic", "machine-derived", "engineering-fixture"]
    status: Literal["unreviewed", "provisional", "expert-reviewed"] = "unreviewed"
    review_reference: Nonempty | None = None

    @model_validator(mode="after")
    def require_review_evidence(self):
        if self.status != "unreviewed" and self.review_reference is None:
            raise ValueError("Reviewed records require a review reference")
        if self.origin == "engineering-fixture" and self.status == "expert-reviewed":
            raise ValueError(
                "Engineering fixtures cannot be expert-reviewed corpus records"
            )
        return self


class Pronunciation(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    notation: Literal["IPA", "ASJP", "other"]
    transcription: Nonempty
    dialect: Nonempty | None = None
    evidence: LinguisticEvidence


class LexiconEntry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    language: LanguageCode
    script: ScriptCode
    original_form: Nonempty
    glosses: dict[LanguageCode, tuple[Nonempty, ...]] = Field(default_factory=dict)
    pronunciations: tuple[Pronunciation, ...] = ()
    evidence: LinguisticEvidence

    @property
    def nfc_form(self) -> str:
        return ucd.normalize("NFC", self.original_form)


class PronunciationProvider(Protocol):
    def lookup(
        self, text: str, *, language: str, dialect: str | None = None
    ) -> tuple[Pronunciation, ...]:
        """Return attested candidates or an empty tuple for an unknown form."""
        ...
