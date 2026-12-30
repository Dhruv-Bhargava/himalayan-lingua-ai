"""Configurable literal mappings over complete grapheme sequences."""

from dataclasses import dataclass
from typing import Literal, Protocol

import unicodedata2 as ucd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .lexicon import LanguageCode, LinguisticEvidence, Nonempty, ScriptCode
from .text import graphemes


@dataclass(frozen=True)
class TransliterationResult:
    text: str
    unmapped: tuple[str, ...]


class Transliterator(Protocol):
    def transliterate(self, text: str) -> TransliterationResult: ...


class MappingRule(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    source: Nonempty
    replacement: str


class MappingScheme(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    name: Nonempty
    language: LanguageCode
    source_script: ScriptCode
    target_script: ScriptCode
    evidence: LinguisticEvidence
    rules: tuple[MappingRule, ...] = Field(min_length=1)
    unknown: Literal["preserve", "error"] = "preserve"

    @model_validator(mode="after")
    def unique_canonical_sources(self):
        sources = {ucd.normalize("NFC", rule.source) for rule in self.rules}
        if len(sources) != len(self.rules):
            raise ValueError("Mapping keys collide under NFC")
        return self


class TableTransliterator:
    def __init__(self, scheme: MappingScheme):
        self.scheme = scheme
        self.rules = {
            tuple(graphemes(ucd.normalize("NFC", rule.source))): rule.replacement
            for rule in scheme.rules
        }
        self.max_key = max(map(len, self.rules))

    def transliterate(self, text: str) -> TransliterationResult:
        # Segment the originals so unmatched clusters can be returned verbatim.
        original = tuple(graphemes(text))
        keys = tuple(ucd.normalize("NFC", unit) for unit in original)
        output = []
        unmapped = {}
        offset = 0
        while offset < len(original):
            for end in range(min(offset + self.max_key, len(original)), offset, -1):
                key = keys[offset:end]
                if key in self.rules:
                    output.append(self.rules[key])
                    offset = end
                    break
            else:
                cluster = original[offset]
                if self.scheme.unknown == "error":
                    raise ValueError(
                        f"Unmapped grapheme at cluster {offset}: {cluster!r}"
                    )
                unmapped[cluster] = None
                output.append(cluster)
                offset += 1
        return TransliterationResult("".join(output), tuple(unmapped))
