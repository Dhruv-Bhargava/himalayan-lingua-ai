"""Canonical Unicode processing and orthography-neutral statistics."""

from collections import Counter
from collections.abc import Iterable, Iterator

import regex
import unicodedata2 as ucd
from fontTools.unicodedata import script
from pydantic import BaseModel, ConfigDict, Field

_GRAPHEME = regex.compile(r"\X")
_NEUTRAL_SCRIPTS = {"Zyyy", "Zinh", "Zzzz"}


class TextRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str
    language: str | None = Field(default=None, pattern=r"^[a-z]{3}$")
    source_id: str | None = None

    @property
    def nfc(self) -> str:
        return ucd.normalize("NFC", self.text)


def graphemes(text: str) -> Iterator[str]:
    """Yield default UAX #29 extended grapheme clusters without transforming text."""
    for match in _GRAPHEME.finditer(text):
        yield match.group()


def script_counts(text: str) -> dict[str, int]:
    """Count ISO 15924 Script values, keeping neutral counts visible."""
    return dict(sorted(Counter(map(script, text)).items()))


def text_statistics(text: str) -> dict:
    scripts = script_counts(text)
    strong = sorted(scripts.keys() - _NEUTRAL_SCRIPTS)
    categories = Counter(ucd.category(char)[0] for char in text)
    punctuation = Counter(char for char in text if ucd.category(char).startswith("P"))
    return {
        "codepoints": len(text),
        "utf8_bytes": len(text.encode("utf-8")),
        "graphemes": sum(1 for _ in graphemes(text)),
        "whitespace_delimited_units": len(text.split()),
        "combining_mark_codepoints": categories["M"],
        "punctuation": dict(sorted(punctuation.items())),
        "script_counts": scripts,
        "scripts": strong,
        "mixed_script": len(strong) > 1,
    }


def vocabulary(
    texts: Iterable[str], *, include_punctuation: bool = True
) -> Counter[str]:
    """Count NFC graphemes. Whitespace is excluded; punctuation is retained by default."""
    counts: Counter[str] = Counter()
    for text in texts:
        counts.update(
            cluster
            for cluster in graphemes(ucd.normalize("NFC", text))
            if not cluster.isspace()
            and (
                include_punctuation
                or not all(ucd.category(char).startswith("P") for char in cluster)
            )
        )
    return counts
