"""Machine-readable reports and lightweight per-run experiment receipts."""

import csv
import time

from training.cloud.data import dump
from training.cloud.engine import write_json


def outcome(candidate, benchmark, language, split, target=None, noncommercial=False):
    count, audio_ms, sources = benchmark.capture(
        candidate.task, language, split, target
    )
    support = candidate.support[language]
    overlap = sorted(
        item
        for item in candidate.known_training_sources
        if any(item.casefold() in evidence for evidence in sources)
    )
    missing = benchmark.identity["evaluation_sha256"] is None
    conditions = (
        (
            candidate.task_head != "trained",
            "NOT_TASK_TRAINED",
            "The selected weights lack a trained head for this task.",
        ),
        (
            support == "unsupported",
            "UNSUPPORTED",
            "The exact target language or script is outside the documented model support.",
        ),
        (
            support == "unverified",
            "UNVERIFIED_SUPPORT",
            "No checkpoint-specific target-language support was verified.",
        ),
        (
            candidate.licence_scope == "unverified",
            "BLOCKED_LICENCE",
            "Checkpoint reuse terms require resolution.",
        ),
        (
            candidate.licence_scope == "noncommercial" and not noncommercial,
            "BLOCKED_LICENCE",
            "This checkpoint requires explicit noncommercial scope.",
        ),
        (missing, "BLOCKED_DATA", "The frozen benchmark release is missing."),
        (
            count == 0,
            "BLOCKED_DATA",
            "The frozen, eligible benchmark has zero examples.",
        ),
        (
            bool(overlap),
            "BLOCKED_CONTAMINATION",
            "The holdout provenance intersects a known model training source.",
        ),
    )
    status, reason = next(
        ((code, message) for fails, code, message in conditions if fails),
        ("READY_TO_RUN", "Data and model metadata passed the preflight."),
    )
    return {
        "candidate": candidate.id,
        "checkpoint": candidate.checkpoint,
        "revision": candidate.revision,
        "task": candidate.task,
        "language": language,
        "target_language": target,
        "licence": candidate.licence,
        "licence_scope": candidate.licence_scope,
        "task_head": candidate.task_head,
        "model_support": support,
        "tokenizer_evidence": candidate.tokenizer_evidence,
        "evidence": candidate.evidence,
        "split": split,
        **benchmark.identity,
        "status": status,
        "reason": reason,
        "data_status": "blocked_missing"
        if missing
        else ("available" if count else "blocked_empty"),
        "available_examples": count,
        "reference_audio_seconds": audio_ms / 1000,
        "known_training_overlap": overlap,
        "evaluated_examples": 0,
        "metrics": None,
        "performance": None,
    }


def event(directory, action, **fields):
    with (directory / "events.jsonl").open(
        "a", encoding="utf-8", newline="\n"
    ) as stream:
        stream.write(
            dump({"event": action, "unix_seconds": time.time(), **fields}) + "\n"
        )


def text(value):
    return str(value).replace("|", "\\|").replace("\n", " ")


def export(directory, records):
    write_json(directory / "benchmark.json", {"schema_version": 1, "results": records})
    columns = (
        "candidate",
        "checkpoint",
        "revision",
        "task",
        "language",
        "target_language",
        "split",
        "scope",
        "model_support",
        "task_head",
        "licence_scope",
        "licence",
        "data_status",
        "status",
        "reason",
        "available_examples",
        "evaluated_examples",
        "evaluation_sha256",
        "cer",
        "wer",
        "grapheme_error_rate",
        "bleu",
        "chrf_plus_plus",
        "terminology_accuracy",
        "mos",
        "tts_intelligibility_wer",
        "p50_ms",
        "p95_ms",
        "examples_per_second",
        "rss_peak_bytes",
        "torch_peak_allocated_bytes",
        "metrics",
        "performance",
    )
    with (directory / "benchmark.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in records:
            metric = row["metrics"] or {}
            performance = row["performance"] or {}
            writer.writerow(
                {
                    **row,
                    **metric,
                    "tts_intelligibility_wer": (
                        metric.get("intelligibility") or {}
                    ).get("wer"),
                    **performance,
                    **(performance.get("gpu") or {}),
                    "metrics": dump(metric) if row["metrics"] is not None else None,
                    "performance": dump(performance)
                    if row["performance"] is not None
                    else None,
                }
            )
    header = [
        "# Existing-model benchmark",
        "",
        "A blank metric means unmeasured. Unsupported checkpoints and missing datasets retain separate statuses.",
        "",
        "| Checkpoint | Task | Language | Split | Eligible | Evaluated | Status |",
        "| --- | --- | --- | --- | ---: | ---: | --- |",
    ]
    for row in records:
        direction = row["language"] + (
            f" → {row['target_language']}" if row["target_language"] else ""
        )
        header.append(
            f"| {text(row['candidate'])} | {row['task']} | {direction} | {row['split']} | "
            f"{row['available_examples']} | {row['evaluated_examples']} | {row['status']} |"
        )
    header += ["", "## Evidence and results", ""]
    for row in records:
        header.extend(
            [
                f"### {row['candidate']} · {row['language']}"
                + (f" → {row['target_language']}" if row["target_language"] else ""),
                "",
                f"{row['reason']} Data status `{row['data_status']}`. Checkpoint licence {text(row['licence'])}.",
                "",
                row["tokenizer_evidence"],
                "",
                (
                    f"Frozen evaluation SHA-256 `{row['evaluation_sha256']}`."
                    if row["evaluation_sha256"]
                    else "No frozen evaluation fingerprint is available."
                ),
                "",
            ]
        )
        if row["metrics"] or row["performance"]:
            header.extend(
                [
                    "```json",
                    dump(
                        {"metrics": row["metrics"], "performance": row["performance"]}
                    ),
                    "```",
                    "",
                ]
            )
        header.extend(
            [
                " ".join(
                    f"[Evidence {i}]({url})" for i, url in enumerate(row["evidence"], 1)
                ),
                "",
            ]
        )
    (directory / "benchmark.md").write_text("\n".join(header), encoding="utf-8")
