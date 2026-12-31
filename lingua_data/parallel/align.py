"""Bounded monotone alignment and diagnostics for attested document matches."""

import re
from collections import Counter
from dataclasses import dataclass
from math import log

import regex
import unicodedata2 as ucd
from lingua_core import graphemes

MAX_UNITS = 128
GAP_COST = 0.75
DECIMALS = re.compile(r"\d+")
SPACE = re.compile(r"\s+")


@dataclass(frozen=True)
class Profile:
    length: int
    numbers: Counter


def profile(text):
    digits = (str(ucd.decimal(ch)) if ch.isdecimal() else ch for ch in text)
    return Profile(
        sum(not cluster.isspace() for cluster in graphemes(text)),
        Counter(
            token.lstrip("0") or "0" for token in DECIMALS.findall("".join(digits))
        ),
    )


def metrics(left, right):
    ratio = right.length / max(1, left.length)
    return {
        "source_graphemes": left.length,
        "target_graphemes": right.length,
        "target_source_length_ratio": round(ratio, 4),
        "length_outlier": not left.length or not right.length or not 0.25 <= ratio <= 4,
        "source_numbers": dict(left.numbers),
        "target_numbers": dict(right.numbers),
        "number_status": (
            "not_present"
            if not (left.numbers or right.numbers)
            else "match"
            if left.numbers == right.numbers
            else "mismatch"
        ),
    }


def match_cost(left, right):
    imbalance = abs(log((right.length + 1) / (left.length + 1)))
    return imbalance if left.numbers == right.numbers else imbalance + 0.9


def align(source, target):
    """Return matched indices with a bounded heuristic score and unmatched indices."""
    n, m = len(source), len(target)
    if max(n, m) > MAX_UNITS:
        raise ValueError(
            f"Alignment slice exceeds {MAX_UNITS} units; use smaller attested slices"
        )
    left, right = [profile(text) for text in source], [profile(text) for text in target]
    costs = [[0.0] * (m + 1) for _ in range(n + 1)]
    steps = [[""] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        costs[i][0], steps[i][0] = GAP_COST * i, "source"
    for j in range(1, m + 1):
        costs[0][j], steps[0][j] = GAP_COST * j, "target"
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            options = [
                (costs[i - 1][j] + GAP_COST, "source"),
                (costs[i][j - 1] + GAP_COST, "target"),
                (costs[i - 1][j - 1] + match_cost(left[i - 1], right[j - 1]), "match"),
            ]
            costs[i][j], steps[i][j] = min(options, key=lambda option: option[0])

    output = []
    i, j = n, m
    while i or j:
        step = steps[i][j]
        if step == "match":
            top, bottom = left[i - 1], right[j - 1]
            cost = match_cost(top, bottom)
            ambiguous = any(
                0 <= neighbor < m and match_cost(top, right[neighbor]) <= cost + 0.12
                for neighbor in (j - 2, j)
            ) or any(
                0 <= neighbor < n and match_cost(left[neighbor], bottom) <= cost + 0.12
                for neighbor in (i - 2, i)
            )
            confidence = max(0.0, 1 - cost / (2 * GAP_COST))
            output.append(
                (
                    i - 1,
                    j - 1,
                    round(confidence * (0.5 if ambiguous else 1), 4),
                    ambiguous,
                )
            )
            i, j = i - 1, j - 1
        elif step == "source":
            output.append((i - 1, None, None, False))
            i -= 1
        else:
            output.append((None, j - 1, None, False))
            j -= 1
    return list(reversed(output))


def canonical(text):
    return SPACE.sub(" ", ucd.normalize("NFC", text)).strip()


def contains_term(text, term):
    # Unicode word boundaries are approximated by non-word neighbors; no NER model is used.
    return (
        regex.search(
            r"(?<![\p{L}\p{M}\p{N}_])"
            + regex.escape(canonical(term).casefold())
            + r"(?![\p{L}\p{M}\p{N}_])",
            canonical(text).casefold(),
        )
        is not None
    )


def entity_checks(source, target, terms):
    checks = []
    for term in terms:
        left = contains_term(source, term["source_term"])
        right = contains_term(target, term["target_term"])
        if left or right:
            checks.append(
                {
                    "term_id": term["term_id"],
                    "status": "match" if left and right else "mismatch",
                }
            )
    return {
        "status": (
            "mismatch"
            if any(row["status"] == "mismatch" for row in checks)
            else "match"
            if checks
            else "not_evaluated"
        ),
        "entries": checks,
    }
