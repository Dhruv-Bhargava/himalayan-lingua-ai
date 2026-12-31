"""Corpus-level recognition, translation, and blinded listening metrics."""

import math
from collections import Counter
from statistics import mean

import regex
import unicodedata2

MAX_LABEL = 4096


def normalize(text):
    if not isinstance(text, str) or len(text) > MAX_LABEL:
        raise ValueError("Expected bounded Unicode text")
    return " ".join(unicodedata2.normalize("NFC", text).split())


def distance(reference, hypothesis):
    if len(reference) < len(hypothesis):
        reference, hypothesis = hypothesis, reference
    previous = list(range(len(hypothesis) + 1))
    for index, ref in enumerate(reference, 1):
        current = [index]
        for column, hyp in enumerate(hypothesis, 1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[column] + 1,
                    previous[column - 1] + (ref != hyp),
                )
            )
        previous = current
    return previous[-1]


class Recognition:
    def __init__(self):
        self.edits = Counter()
        self.units = Counter()

    def add(self, reference, hypothesis):
        reference, hypothesis = normalize(reference), normalize(hypothesis)
        if not reference:
            raise ValueError("Empty reference text")
        for unit, ref, hyp in (
            ("cer", reference, hypothesis),
            ("wer", reference.split(), hypothesis.split()),
            (
                "grapheme_error_rate",
                regex.findall(r"\X", reference),
                regex.findall(r"\X", hypothesis),
            ),
        ):
            self.units[unit] += len(ref)
            self.edits[unit] += distance(ref, hyp)

    def result(self):
        return {
            **{name: self.edits[name] / size for name, size in self.units.items()},
            "edit_counts": dict(self.edits),
            "reference_units": dict(self.units),
            "normalization": "Unicode NFC, collapsed whitespace, original case, punctuation and marks",
            "word_unit": "whitespace-delimited",
            "grapheme_unit": "extended Unicode grapheme cluster",
        }


def contains(content, term):
    phrase = regex.escape(normalize(term).casefold())
    if not phrase:
        return False
    # A hit within an unrelated longer token is not a terminology match.
    return bool(
        regex.search(
            r"(?<![\p{L}\p{M}\p{N}])" + phrase + r"(?![\p{L}\p{M}\p{N}])",
            normalize(content).casefold(),
        )
    )


class Translation:
    def __init__(self, target):
        self.target = target
        self.references = []
        self.hypotheses = []
        self.text_bytes = self.term_total = self.term_hits = 0

    def add(self, reference, hypothesis, source, terms):
        reference, hypothesis = normalize(reference), normalize(hypothesis)
        if not reference:
            raise ValueError("Empty reference translation")
        self.text_bytes += len(reference.encode("utf-8")) + len(
            hypothesis.encode("utf-8")
        )
        if self.text_bytes > 32 * 1024**2 or len(self.references) >= 50000:
            raise ValueError("Corpus exceeds exact MT metric limits")
        self.references.append(reference)
        self.hypotheses.append(hypothesis)
        for term in terms:
            if not contains(source, term.source):
                raise ValueError(
                    "Reviewed terminology does not occur in its source row"
                )
            self.term_total += 1
            self.term_hits += any(
                contains(hypothesis, option) for option in term.accepted_targets
            )

    def result(self):
        from sacrebleu.metrics import BLEU, CHRF

        bleu = BLEU(tokenize="13a" if self.target == "eng" else "intl")
        chrf = CHRF(word_order=2)
        return {
            "bleu": bleu.corpus_score(self.hypotheses, [self.references]).score,
            "chrf_plus_plus": chrf.corpus_score(
                self.hypotheses, [self.references]
            ).score,
            "bleu_signature": str(bleu.get_signature()),
            "chrf_signature": str(chrf.get_signature()),
            "terminology_accuracy": self.term_hits / self.term_total
            if self.term_total
            else None,
            "terminology_hits": self.term_hits,
            "terminology_items": self.term_total,
            "normalization": "Unicode NFC and collapsed whitespace",
        }


def listening(references, ratings, expected_clips):
    seen = set()
    by_clip = {clip: [] for clip in references}
    recognition = Recognition()
    for rating in ratings:
        # Pseudonyms are case-insensitive for the independence check.
        decision = (rating.clip_id, rating.reviewer.strip().casefold())
        if (
            decision in seen
            or rating.clip_id not in references
            or rating.audio_sha256 != expected_clips[rating.clip_id]
        ):
            raise ValueError(
                "Duplicate listener, unknown clip or incorrect clip checksum"
            )
        seen.add(decision)
        by_clip[rating.clip_id].append(rating.mos)
        recognition.add(references[rating.clip_id], rating.transcription)
    qualified = sum(len(scores) >= 2 for scores in by_clip.values())
    complete = bool(by_clip) and qualified == len(by_clip)
    mos = mean(mean(scores) for scores in by_clip.values()) if complete else None
    # Do not present an incomplete sample as the held-out benchmark.
    return {
        "mos": mos,
        "mos_scale": [1, 5],
        "clips": len(by_clip),
        "clips_with_two_raters": qualified,
        "judgments": len(seen),
        "independent_raters": len({reviewer for _, reviewer in seen}),
        "intelligibility": recognition.result() if complete else None,
        "complete": complete,
    }


def latency_summary(seconds):
    if not seconds:
        return None
    ordered = sorted(seconds)
    walls = sum(seconds)
    return {
        "p50_ms": ordered[math.ceil(0.50 * len(ordered)) - 1] * 1000,
        "p95_ms": ordered[math.ceil(0.95 * len(ordered)) - 1] * 1000,
        "mean_ms": mean(seconds) * 1000,
        "total_timed_seconds": walls,
        "examples_per_second": len(seconds) / walls if walls else None,
    }
