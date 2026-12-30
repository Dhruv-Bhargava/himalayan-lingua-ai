"""Tokenizer coverage probes. These do not load weights or estimate accuracy."""

from collections.abc import Collection
from pathlib import Path

from .text import graphemes


def ctc_coverage(text: str, labels: Collection[str]) -> dict:
    """Check proposed grapheme labels. Report whitespace separately from label slots."""
    units = [unit for unit in graphemes(text) if not unit.isspace()]
    missing = [unit for unit in units if unit not in labels]
    return {
        "grapheme_slots": len(units),
        "covered_slots": len(units) - len(missing),
        "unknown_graphemes": sorted(set(missing)),
        "whitespace_graphemes": sum(unit.isspace() for unit in graphemes(text)),
    }


def byt5_coverage(text: str) -> dict:
    """Exercise the published ByT5 UTF-8 byte offset without framing tokens."""
    payload = text.encode("utf-8")
    ids = [byte + 3 for byte in payload]
    decoded = bytes(token - 3 for token in ids).decode("utf-8")
    return {"tokens": len(ids), "unknown_tokens": 0, "exact_roundtrip": decoded == text}


def load_trocr_bpe(vocabulary: Path, merges: Path):
    from tokenizers import ByteLevelBPETokenizer

    return ByteLevelBPETokenizer(str(vocabulary), str(merges), add_prefix_space=False)


def trocr_coverage(text: str, tokenizer) -> dict:
    """Probe the checkpoint's published byte-level BPE without decoder framing."""
    encoded = tokenizer.encode(text, add_special_tokens=False)
    unknown = tokenizer.token_to_id("<unk>")
    decoded = tokenizer.decode(encoded.ids, skip_special_tokens=False)
    return {
        "tokens": len(encoded.ids),
        "unknown_tokens": encoded.ids.count(unknown),
        "exact_roundtrip": decoded == text,
    }
