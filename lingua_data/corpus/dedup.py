"""Disk-backed exact and near deduplication for accepted corpus records."""

import hashlib

from lingua_core import graphemes

MIN_NEAR = 12
MAX_NEAR = 1024
NEAR_THRESHOLD = 0.8


class Dedup:
    def __init__(self, db):
        self.db = db
        db.executescript("""
            CREATE TABLE accepted (
                record_id TEXT PRIMARY KEY, language TEXT, exact TEXT, features INTEGER,
                UNIQUE (language, exact)
            );
            CREATE TABLE postings (
                language TEXT, gram TEXT, record_id TEXT,
                PRIMARY KEY (language, gram, record_id)
            ) WITHOUT ROWID;
            CREATE TEMP TABLE probe (gram TEXT PRIMARY KEY) WITHOUT ROWID;
        """)

    def find_or_add(self, language, record_id, nfc):
        canonical = " ".join(nfc.split())
        digest = hashlib.sha256(canonical.encode()).hexdigest()
        exact = self.db.execute(
            "SELECT record_id FROM accepted WHERE language=? AND exact=?",
            (language, digest),
        ).fetchone()
        if exact:
            return "exact_duplicate", exact[0]

        units = []
        for cluster in graphemes(canonical):
            units.append(cluster)
            if len(units) > MAX_NEAR:
                break
        grams = set()
        if MIN_NEAR <= len(units) <= MAX_NEAR:
            grams = {"".join(units[i : i + 3]) for i in range(len(units) - 2)}
        if grams:
            self.db.execute("DELETE FROM probe")
            self.db.executemany(
                "INSERT INTO probe VALUES (?)", ((gram,) for gram in grams)
            )
            near = self.db.execute(
                """
                SELECT p.record_id, COUNT(*) * 1.0 / (? + a.features - COUNT(*)) AS score
                FROM probe JOIN postings p ON probe.gram=p.gram AND p.language=?
                JOIN accepted a ON a.record_id=p.record_id
                GROUP BY p.record_id
                HAVING score >= ?
                ORDER BY score DESC, p.record_id LIMIT 1
            """,
                (len(grams), language, NEAR_THRESHOLD),
            ).fetchone()
            if near:
                return "near_duplicate", near[0]
        self.db.execute(
            "INSERT INTO accepted VALUES (?, ?, ?, ?)",
            (record_id, language, digest, len(grams)),
        )
        self.db.executemany(
            "INSERT INTO postings VALUES (?, ?, ?)",
            ((language, gram, record_id) for gram in grams),
        )
        return None
