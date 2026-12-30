"""Conservative script and extraction diagnostics, without language prediction."""

import re
from collections import Counter

import unicodedata2 as ucd
from fontTools.unicodedata import script
from lingua_core import graphemes

TARGET_SCRIPTS = {"lep": "Lepc", "sip": "Tibt"}
NEUTRAL = {"Zyyy", "Zinh", "Zzzz"}
CID = re.compile(r"\(cid:[0-9]+\)")
# Conventional punctuation boundaries only. Tsheg is intentionally absent.
BOUNDARY = re.compile(r"[.!?\u0f0d\u0f0e\u0f0f\u0f10\u0f11\u1c3b\u1c3c]+")
MAX_SEGMENT_BYTES = 256 * 1024


def normalize(text):
    return ucd.normalize("NFC", text)


def sentence_spans(text):
    start = 0
    for match in BOUNDARY.finditer(text):
        end = match.end()
        # Avoid a boundary inside decimals, Latin abbreviations, or contiguous prose.
        if match.group().isascii() and end < len(text) and not text[end].isspace():
            continue
        while end < len(text) and text[end].isspace():
            end += 1
        if end > start:
            yield text[start:end]
            start = end
    if start < len(text):
        yield text[start:]


def letters_by_script(text):
    return Counter(
        prop
        for char in text
        if ucd.category(char).startswith("L") and (prop := script(char)) not in NEUTRAL
    )


def encoding_flags(text):
    counts = Counter(ucd.category(char) for char in text)
    return (
        ("possible_legacy_or_broken_font",)
        if "\ufffd" in text
        or counts["Co"]
        or CID.search(text)
        or any(ord(c) < 32 and c not in "\r\n\t" for c in text)
        else ()
    )


def assess(original, language, observed_label, language_evidence, flags):
    reasons = list(flags)
    normalized = normalize(original)
    scripts = letters_by_script(normalized)
    target = TARGET_SCRIPTS.get(language)
    reasons.extend(encoding_flags(normalized))
    if not original.strip() and not reasons:
        reasons.append("empty_text")
    if target is None or not language_evidence:
        reasons.append("language_identity_unverified")
    if observed_label and observed_label.strip().lower().split("-")[0] != language:
        reasons.append("language_label_conflict")
    if target and original.strip():
        if not scripts[target]:
            reasons.append("no_native_script_letters")
        if scripts.keys() - {target}:
            reasons.append(
                "foreign_script_letters"
                if not scripts[target]
                else "mixed_script_letters"
            )
    if len(original.encode("utf-8")) > MAX_SEGMENT_BYTES:
        reasons.append("segment_exceeds_byte_limit")
    return normalized, scripts, list(dict.fromkeys(reasons))


def native_tokens(text, target_script):
    counts = Counter()
    non_whitespace = 0
    for cluster in graphemes(text):
        if cluster.isspace():
            continue
        non_whitespace += 1
        if target_script in letters_by_script(cluster):
            counts[cluster] += 1
    return counts, non_whitespace
