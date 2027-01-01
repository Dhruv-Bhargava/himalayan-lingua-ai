"""Rights-aware OCR inputs and reproducible diagnostic splits."""

from collections import defaultdict
from pathlib import PurePosixPath

from training.cloud.data import (
    hash_value,
    metadata,
    relative_file,
    rows,
    validate_record,
)

LANGUAGES = {"lep": "Lepc", "sip": "Tibt"}
SPLITS = (
    "synthetic_train",
    "synthetic_validation",
    "synthetic_test",
    "real_train",
    "real_validation",
    "real_test",
)
MAX_ROWS = 50_000


class Corpus:
    def __init__(self, root, lock, language, denylist=None):
        self.root, self.lock, self.language = root, lock, language
        self.files = lock["files"]
        self.counts = dict.fromkeys(SPLITS, 0)
        self.group_counts = dict.fromkeys(SPLITS, 0)
        self.excluded_pages = 0
        withdrawn = (
            {item["binding"] for item in rows(denylist) if item.get("withdrawn")}
            if denylist
            else set()
        )
        self.groups = {}
        keys, seen = {}, set()
        grouped = defaultdict(lambda: defaultdict(int))
        for name in sorted(self.files):
            parts = PurePosixPath(name).parts
            if (
                len(parts) != 3
                or parts[0] != language
                or parts[1] not in {"ocr_synthetic", "ocr_real"}
            ):
                continue
            if parts[2] not in {"train.jsonl", "validation.jsonl", "test.jsonl"}:
                continue
            modality, split = parts[1], parts[2].removesuffix(".jsonl")
            for row in rows(relative_file(root, name)):
                validate_record(row, split, modality, language, self.files)
                binding, group = row["binding"], row["group_id"]
                if binding in withdrawn or binding in seen or len(seen) >= MAX_ROWS:
                    raise ValueError(
                        "OCR manifest has a withdrawn or duplicate row, or exceeds the row limit"
                    )
                seen.add(binding)
                if (
                    row.get("script") != LANGUAGES[language]
                    or not row.get("language_evidence")
                    or not row.get("source_rights")
                ):
                    raise ValueError(
                        "OCR requires attested language, matching script and source proof"
                    )
                synthetic = modality == "ocr_synthetic"
                if synthetic:
                    if (
                        split != "train"
                        or row["origin"] != "synthetic"
                        or row.get("font_licence") != "OFL-1.1"
                    ):
                        raise ValueError(
                            "Synthetic input must be a reviewed Phase 09 training render with pinned font rights"
                        )
                elif row["origin"] != "authentic":
                    raise ValueError(
                        "Real OCR input requires authentic source material"
                    )
                for key in [
                    group,
                    *(
                        v
                        for family in row.get("group_keys", {}).values()
                        for v in family
                    ),
                ]:
                    if keys.setdefault(key, (split, group)) != (split, group):
                        raise ValueError(
                            "A source document or related record crosses frozen OCR groups or splits"
                        )
                if row.get("unit") == "page":
                    self.excluded_pages += 1
                    continue
                if row.get("unit") not in {"word", "line"} or (
                    not synthetic and not row.get("region")
                ):
                    raise ValueError(
                        "OCR recognizer expects labelled word/line regions"
                    )
                if not synthetic and row["unit"] != "line":
                    continue
                grouped["synthetic" if synthetic else f"real_{split}"][group] += 1
        # All synthetic rows come from the frozen Phase 09 train partition.
        # Reserve whole groups under a fixed, versioned hash order.
        synthetic_groups = sorted(
            grouped["synthetic"],
            key=lambda group: hash_value(["ocr12-split-v1", group]),
        )
        reserved = max(1, len(synthetic_groups) // 10)
        for index, group in enumerate(synthetic_groups):
            assignment = "synthetic_train"
            if len(synthetic_groups) >= 3 and index < reserved:
                assignment = "synthetic_test"
            elif len(synthetic_groups) >= 2 and index < reserved * (
                2 if len(synthetic_groups) >= 3 else 1
            ):
                assignment = "synthetic_validation"
            self.groups[group] = assignment
            self.counts[assignment] += grouped["synthetic"][group]
            self.group_counts[assignment] += 1
        for name in ("real_train", "real_validation", "real_test"):
            self.counts[name] = sum(grouped[name].values())
            self.group_counts[name] = len(grouped[name])
        # A real line from a related group cannot enter fine-tuning if its
        # synthetic counterpart belongs to an internal diagnostic holdout.
        self.blocked_finetune_groups = set(grouped["real_train"]) & {
            group for group, split in self.groups.items() if split != "synthetic_train"
        }
        self.finetune_rows = sum(
            count
            for group, count in grouped["real_train"].items()
            if group not in self.blocked_finetune_groups
        )
        self.split_sha256 = hash_value(self.groups)

    def select(self, split):
        if split not in SPLITS:
            raise ValueError("Unknown OCR partition")
        synthetic = split.startswith("synthetic_")
        modality, original = (
            ("ocr_synthetic", "train") if synthetic else ("ocr_real", split[5:])
        )
        name = f"{self.language}/{modality}/{original}.jsonl"
        if name not in self.files:
            return
        for row in rows(relative_file(self.root, name)):
            if synthetic:
                if self.groups.get(row["group_id"]) == split:
                    yield row
            elif row.get("unit") == "line" and (
                split != "real_train"
                or row["group_id"] not in self.blocked_finetune_groups
            ):
                yield row

    def status(self, stage):
        if stage == "synthetic":
            required = ("synthetic_train", "synthetic_validation")
            if any(not self.counts[split] for split in required):
                return (
                    "BLOCKED_DATA",
                    "Synthetic training and validation need at least two separate approved groups.",
                )
        elif not (self.finetune_rows and self.counts["real_validation"]):
            return (
                "BLOCKED_DATA",
                "Fine-tuning needs eligible real training and independent real validation lines.",
            )
        return (
            "READY_TO_RUN",
            "Approved training and validation partitions are available.",
        )


def local_corpora(release, community, denylist):
    from evaluation.baselines.dataset import check_local

    seal = check_local(release, community, denylist)
    root = release / "data" / "cloud"
    prefix = "data/cloud/"
    lock = {
        "release_sha256": seal["content_sha256"],
        "evaluation_sha256": metadata(root / "evaluation.lock.json")[
            "evaluation_sha256"
        ],
        "files": {
            name[len(prefix) :]: item
            for name, item in seal["files"].items()
            if name.startswith(prefix)
        },
    }
    return {language: Corpus(root, lock, language, denylist) for language in LANGUAGES}
