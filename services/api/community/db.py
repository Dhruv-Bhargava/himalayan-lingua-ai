"""Private SQLite storage and transaction boundaries."""

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS accounts (
 id TEXT PRIMARY KEY, username TEXT UNIQUE NOT NULL, password TEXT NOT NULL,
 role TEXT NOT NULL, languages TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
 token TEXT PRIMARY KEY, account TEXT REFERENCES accounts(id), expires INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS throttle (
 bucket TEXT PRIMARY KEY, count INTEGER NOT NULL, until INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS contributions (
 id TEXT PRIMARY KEY, owner TEXT NOT NULL REFERENCES accounts(id),
 status TEXT NOT NULL, version INTEGER NOT NULL, language TEXT NOT NULL,
 kind TEXT NOT NULL, created TEXT NOT NULL, updated TEXT NOT NULL,
 content TEXT, final TEXT, media TEXT, bytes INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS consents (
 contribution TEXT REFERENCES contributions(id), version INTEGER, id TEXT UNIQUE NOT NULL,
 policy TEXT NOT NULL, training INTEGER NOT NULL, accepted TEXT NOT NULL,
 PRIMARY KEY (contribution, version)
);
CREATE TABLE IF NOT EXISTS votes (
 contribution TEXT REFERENCES contributions(id), version INTEGER,
 reviewer TEXT REFERENCES accounts(id), decision TEXT NOT NULL,
 note TEXT NOT NULL, annotation TEXT NOT NULL, recorded TEXT NOT NULL,
 PRIMARY KEY (contribution, version, reviewer)
);
CREATE TABLE IF NOT EXISTS events (
 seq INTEGER PRIMARY KEY, contribution TEXT REFERENCES contributions(id),
 version INTEGER NOT NULL, actor TEXT NOT NULL, action TEXT NOT NULL,
 status TEXT NOT NULL, recorded TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS exports (
 id TEXT PRIMARY KEY, actor TEXT NOT NULL, created TEXT NOT NULL, revoked TEXT
);
CREATE TABLE IF NOT EXISTS export_items (
 export TEXT REFERENCES exports(id), contribution TEXT REFERENCES contributions(id),
 PRIMARY KEY (export, contribution)
);
CREATE INDEX IF NOT EXISTS export_by_contribution ON export_items(contribution);
CREATE INDEX IF NOT EXISTS contribution_by_owner ON contributions(owner, updated);
CREATE INDEX IF NOT EXISTS event_by_contribution ON events(contribution, seq);
CREATE TABLE IF NOT EXISTS purges (filename TEXT PRIMARY KEY);
"""


def now():
    return datetime.now(UTC).isoformat()


def encoded(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True)


class Store:
    def __init__(self, root):
        root = Path(root).resolve()
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.database = root / "community.sqlite3"
        self.media = root / "media"
        self.media.mkdir(mode=0o700, exist_ok=True)
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)
        self.sweep()

    @contextmanager
    def connect(self, write=False):
        db = sqlite3.connect(
            self.database, timeout=5, isolation_level=None, check_same_thread=False
        )
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("PRAGMA secure_delete=ON")
            if write:
                db.execute("BEGIN IMMEDIATE")
            yield db
            if write:
                db.commit()
        finally:
            db.close()

    def sweep(self):
        with self.connect(write=True) as db:
            for (filename,) in db.execute("SELECT filename FROM purges"):
                try:
                    (self.media / filename).unlink(missing_ok=True)
                except OSError:
                    continue
                db.execute("DELETE FROM purges WHERE filename=?", (filename,))


def community_root():
    return Path(os.environ.get("HLA_DATA_DIR", "local_data")) / "community"


def event(db, row, actor, action, status):
    db.execute(
        """INSERT INTO events(contribution,version,actor,action,status,recorded)
           VALUES(?,?,?,?,?,?)""",
        (row["id"], row["version"], actor, action, status, now()),
    )
