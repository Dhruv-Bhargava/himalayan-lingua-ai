"""Local translation memory, glossary, and append-only review history."""

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from .align import canonical

STATES = ("machine_aligned", "human_reviewed", "expert_validated", "rejected")
KINDS = {"pair": ("pairs", "pair_id"), "term": ("glossary", "term_id")}


def connect(path):
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    db.execute("PRAGMA cache_size=-8192")
    return db


def initialize(db):
    db.executescript("""
        CREATE TABLE pairs (
            pair_id TEXT PRIMARY KEY, language_pair TEXT NOT NULL,
            state TEXT NOT NULL DEFAULT 'machine_aligned'
                CHECK(state IN ('machine_aligned','human_reviewed','expert_validated','rejected')),
            source_key TEXT NOT NULL, payload TEXT NOT NULL
        );
        CREATE INDEX pairs_state ON pairs(language_pair, state, pair_id);
        CREATE INDEX pairs_lookup ON pairs(language_pair, source_key, state);
        CREATE TABLE glossary (
            term_id TEXT PRIMARY KEY, language_pair TEXT NOT NULL, kind TEXT NOT NULL
                CHECK(kind IN ('term','named_entity')), source_term TEXT NOT NULL, target_term TEXT NOT NULL,
            state TEXT NOT NULL DEFAULT 'machine_aligned'
                CHECK(state IN ('machine_aligned','human_reviewed','expert_validated','rejected')),
            payload TEXT NOT NULL
        );
        CREATE INDEX glossary_entities ON glossary(language_pair, kind, state);
        CREATE TABLE reviews (
            sequence INTEGER PRIMARY KEY, object_kind TEXT NOT NULL CHECK(object_kind IN ('pair','term')),
            object_id TEXT NOT NULL, reviewer TEXT NOT NULL, evidence TEXT NOT NULL,
            from_state TEXT NOT NULL, to_state TEXT NOT NULL,
            reviewed_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
        );
        CREATE INDEX review_object ON reviews(object_kind, object_id, sequence);
        CREATE TABLE issues (sequence INTEGER PRIMARY KEY, payload TEXT NOT NULL);
        CREATE TABLE metadata (name TEXT PRIMARY KEY, payload TEXT NOT NULL);
    """)


def issue(db, input_id, reason, **detail):
    db.execute(
        "INSERT INTO issues(payload) VALUES (?)",
        (
            json.dumps(
                {
                    "input_id": input_id,
                    "reason": reason,
                    **detail,
                },
                ensure_ascii=False,
            ),
        ),
    )


def stable_id(language_pair, source, target):
    key = json.dumps(
        [language_pair, canonical(source), canonical(target)], ensure_ascii=False
    )
    return hashlib.sha256(key.encode()).hexdigest()


def insert_pair(db, pair, payload):
    pair_id = stable_id(pair, payload["source_text"], payload["target_text"])
    cursor = db.execute(
        "INSERT INTO pairs(pair_id, language_pair, source_key, payload) VALUES (?, ?, ?, ?) "
        "ON CONFLICT(pair_id) DO NOTHING",
        (
            pair_id,
            pair,
            canonical(payload["source_text"]),
            json.dumps(payload, ensure_ascii=False),
        ),
    )
    return pair_id, cursor.rowcount == 1


def insert_term(db, pair, kind, payload):
    source, target = payload["source_term"], payload["target_term"]
    term_id = stable_id(pair, source, target)
    cursor = db.execute(
        "INSERT INTO glossary(term_id, language_pair, kind, source_term, target_term, payload) "
        "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(term_id) DO NOTHING",
        (term_id, pair, kind, source, target, json.dumps(payload, ensure_ascii=False)),
    )
    return term_id, cursor.rowcount == 1


def entities(db, pair):
    rows = db.execute(
        "SELECT term_id, source_term, target_term FROM glossary "
        "WHERE language_pair=? AND kind='named_entity' AND state!='rejected' "
        "ORDER BY term_id LIMIT 501",
        (pair,),
    ).fetchall()
    if len(rows) > 500:
        raise ValueError("Named-entity inventory exceeds 500 terms for this local run")
    return [dict(row) for row in rows]


def review(db, kind, object_id, approval):
    if kind not in KINDS:
        raise ValueError("Unknown review object")
    table, key = KINDS[kind]
    reviewer = approval.reviewer.strip()
    with db:
        db.execute("BEGIN IMMEDIATE")
        current = db.execute(
            f"SELECT state FROM {table} WHERE {key}=?", (object_id,)
        ).fetchone()
        if not current:
            raise ValueError("Review object not found")
        previous, decision = current["state"], approval.decision
        if previous == "rejected" or previous == decision:
            raise ValueError("Review transition is not permitted")
        if decision == "human_reviewed" and previous != "machine_aligned":
            raise ValueError("Human review must follow machine alignment")
        if decision == "expert_validated":
            if previous != "human_reviewed":
                raise ValueError("Expert validation requires prior human review")
            earlier = db.execute(
                "SELECT reviewer FROM reviews WHERE object_kind=? AND object_id=? "
                "AND to_state='human_reviewed' ORDER BY sequence DESC LIMIT 1",
                (kind, object_id),
            ).fetchone()
            if earlier is None or earlier["reviewer"].casefold() == reviewer.casefold():
                raise ValueError("Expert validation requires a different reviewer")
        db.execute(f"UPDATE {table} SET state=? WHERE {key}=?", (decision, object_id))
        db.execute(
            "INSERT INTO reviews(object_kind, object_id, reviewer, evidence, from_state, to_state) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (kind, object_id, reviewer, approval.evidence.strip(), previous, decision),
        )


def open_memory(path: Path):
    if not path.is_file():
        raise ValueError("Translation-memory database does not exist")
    return closing(connect(path))
