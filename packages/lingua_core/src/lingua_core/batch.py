"""Bounded record reading and disk-backed grapheme counts."""

import sqlite3
import tempfile
from collections.abc import Iterable, Iterator
from contextlib import closing
from pathlib import Path
from typing import BinaryIO, Literal

from .text import TextRecord, vocabulary

DEFAULT_MAX_RECORD_BYTES = 256 * 1024


def read_records(
    stream: BinaryIO,
    *,
    format: Literal["text", "jsonl"],
    max_bytes: int = DEFAULT_MAX_RECORD_BYTES,
    language: str | None = None,
    source_id: str | None = None,
) -> Iterator[TextRecord]:
    if max_bytes < 1:
        raise ValueError("Record limit must be positive")
    line_number = 0
    while line := stream.readline(max_bytes + 3):
        line_number += 1
        framed = (
            line.removesuffix(b"\n").removesuffix(b"\r")
            if line.endswith(b"\n")
            else line
        )
        if len(framed) > max_bytes:
            raise ValueError(f"Record {line_number} exceeds {max_bytes} bytes")
        try:
            if format == "jsonl":
                yield TextRecord.model_validate_json(framed)
            else:
                yield TextRecord(
                    text=framed.decode("utf-8"), language=language, source_id=source_id
                )
        except ValueError as error:
            raise ValueError(
                f"Invalid UTF-8 or record schema at line {line_number}"
            ) from error


def corpus_vocabulary(
    records: Iterable[TextRecord], *, include_punctuation: bool = True
) -> Iterator[tuple[str, int]]:
    """Count exactly while keeping corpus-wide cardinality on disk."""
    with (
        tempfile.TemporaryDirectory(prefix="lingua-vocab-") as directory,
        closing(sqlite3.connect(Path(directory) / "vocab.sqlite")) as db,
    ):
        db.execute("PRAGMA cache_size=-4096")
        db.execute("PRAGMA temp_store=FILE")
        db.execute(
            "CREATE TABLE vocabulary (token TEXT PRIMARY KEY, frequency INTEGER NOT NULL)"
        )
        for number, record in enumerate(records, 1):
            counts = vocabulary([record.text], include_punctuation=include_punctuation)
            db.executemany(
                "INSERT INTO vocabulary VALUES (?, ?) "
                "ON CONFLICT(token) DO UPDATE SET frequency = frequency + excluded.frequency",
                counts.items(),
            )
            if number % 1000 == 0:
                db.commit()
        db.commit()
        yield from db.execute(
            "SELECT token, frequency FROM vocabulary ORDER BY frequency DESC, token ASC"
        )
