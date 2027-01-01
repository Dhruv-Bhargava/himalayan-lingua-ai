"""CTC decoding and opt-in reviewed lexicon suggestions."""

from itertools import groupby
from math import exp, log

import regex
from lingua_core import script_counts

from evaluation.baselines.metrics import distance, normalize
from training.cloud.data import file_hash, rows

from .data import LANGUAGES


def confidence(values):
    values = list(values)
    return (
        exp(sum(log(max(1e-12, value)) for value in values) / len(values))
        if values
        else None
    )


def ctc_decode(vocabulary, ids, probabilities):
    text, scores = [], []
    for index, group in groupby(
        zip(ids, probabilities, strict=True), key=lambda pair: pair[0]
    ):
        score = max(value for _, value in group)
        if index:
            text.append(vocabulary[index] if index > 1 else "\ufffd")
            scores.append(score)
    return "".join(text), confidence(scores)


class Lexicon:
    def __init__(self, path, expected, language):
        if not expected or file_hash(path) != expected:
            raise ValueError(
                "Reviewed lexicon requires its independently recorded SHA-256"
            )
        self.words = {}
        for index, entry in enumerate(rows(path)):
            if (
                index >= 20_000
                or entry.get("language") != language
                or entry.get("status") != "expert_validated"
                or not entry.get("review_reference")
                or not entry.get("licence_reference")
            ):
                raise ValueError(
                    "Lexicon must match the target language and have explicit expert and rights evidence"
                )
            word = normalize(entry["term"])
            units = tuple(regex.findall(r"\X", word))
            scripts = script_counts(word)
            if (
                not 3 <= len(units) <= 64
                or " " in word
                or not scripts.get(LANGUAGES[language])
                or set(scripts) - {LANGUAGES[language], "Zinh", "Zyyy"}
            ):
                raise ValueError("Expected a single bounded reviewed lexicon entry")
            self.words[word] = units

    def suggest(self, raw, score, threshold=0.75):
        if score is None or score >= threshold:
            return raw

        def replace(match):
            word = match.group()
            units = regex.findall(r"\X", word)
            if word in self.words or not 4 <= len(units) <= 64:
                return word
            candidates = []
            for choice, target in self.words.items():
                if abs(len(units) - len(target)) <= 1 and distance(units, target) == 1:
                    candidates.append(choice)
                    if len(candidates) == 2:
                        return word
            return candidates[0] if candidates else word

        # Only Unicode letter/mark runs of one token are eligible. Preserve
        # delimiters, punctuation and the raw result for later human review.
        return regex.sub(r"[\p{L}\p{M}\uFFFD]+", replace, raw)
