"""Disk-backed transitive groups and deterministic split assignment."""

import re
from collections import Counter

from lingua_data.corpus.quality import normalize

from .model import SPLITS, digest

SCHEMA = """
CREATE TABLE nodes (id INTEGER PRIMARY KEY, parent INTEGER NOT NULL, weight INTEGER NOT NULL);
CREATE TABLE keys (key TEXT PRIMARY KEY, node INTEGER NOT NULL);
CREATE TABLE membership (node INTEGER, key TEXT, PRIMARY KEY(node,key));
CREATE TABLE text_values (id INTEGER PRIMARY KEY, node INTEGER NOT NULL, count INTEGER NOT NULL);
CREATE TABLE text_grams (id INTEGER, gram TEXT, PRIMARY KEY(gram,id));
CREATE TABLE signatures (id INTEGER PRIMARY KEY, node INTEGER, kind TEXT, value TEXT);
CREATE TABLE bands (kind TEXT, band INTEGER, value TEXT, id INTEGER,
                    PRIMARY KEY(kind,band,value,id));
CREATE TABLE anchors (node INTEGER PRIMARY KEY, split TEXT NOT NULL);
CREATE TABLE previous (key TEXT PRIMARY KEY, split TEXT NOT NULL);
CREATE TABLE previous_features (id TEXT PRIMARY KEY, payload TEXT NOT NULL);
CREATE INDEX text_grams_row ON text_grams(id);
"""


def init(db):
    db.executescript(SCHEMA)


def root(db, node):
    path = []
    while (
        parent := db.execute("SELECT parent FROM nodes WHERE id=?", (node,)).fetchone()[
            0
        ]
    ) != node:
        path.append(node)
        node = parent
    db.executemany(
        "UPDATE nodes SET parent=? WHERE id=?", ((node, member) for member in path)
    )
    return node


def join(db, first, second):
    first, second = root(db, first), root(db, second)
    if first == second:
        return False
    a = db.execute("SELECT weight FROM nodes WHERE id=?", (first,)).fetchone()[0]
    b = db.execute("SELECT weight FROM nodes WHERE id=?", (second,)).fetchone()[0]
    if (a, -first) < (b, -second):
        first, second = second, first
    db.execute("UPDATE nodes SET parent=? WHERE id=?", (first, second))
    db.execute("UPDATE nodes SET weight=? WHERE id=?", (a + b, first))
    return True


def connect_key(db, node, value):
    key = digest(value)
    db.execute("INSERT OR IGNORE INTO membership VALUES(?,?)", (node, key))
    previous = db.execute("SELECT node FROM keys WHERE key=?", (key,)).fetchone()
    if previous:
        join(db, node, previous[0])
    else:
        db.execute("INSERT INTO keys VALUES(?,?)", (key, node))


def dedup_text(text):
    return re.sub(r"\s+", " ", normalize(text).casefold()).strip()


def fingerprints(record, result):
    for text in distinct_text(record):
        grams = {digest(text[i : i + 3])[:16] for i in range(len(text) - 2)}
        if len(text) >= 8 and len(grams) >= 5:
            yield "near_text", sorted(grams)
    for kind in ("near_image", "near_audio"):
        value = result["features"].get(kind)
        if value and value not in {"0" * 64, "1" * 64}:
            yield kind, value


def similarity_text(db, node, grams, matches):
    if len(grams) < 5:
        return
    current = db.execute(
        "INSERT INTO text_values(node,count) VALUES(?,?)", (node, len(grams))
    ).lastrowid
    db.executemany(
        "INSERT INTO text_grams VALUES(?,?)",
        ((current, gram) for gram in grams),
    )
    # 0.80 Jaccard implies a shared trigram and a length ratio of at least 0.80.
    # Query every candidate meeting that bound without unbounded Python lists.
    nearby = db.execute(
        """SELECT t.node, count(*) AS overlap,t.count FROM text_grams a
           JOIN text_grams b USING(gram) JOIN text_values t ON b.id=t.id
           WHERE a.id=? AND b.id<? AND t.node!=? AND t.count*5>=? AND t.count*4<=?
           GROUP BY b.id HAVING overlap*5>=4*(?+t.count-overlap)""",
        (current, current, node, len(grams) * 4, len(grams) * 5, len(grams)),
    )
    for row in nearby:
        matches["near_text_edges"] += int(join(db, node, row[0]))


def similarity_media(db, node, kind, value, matches):
    if not value or value in {"0" * 64, "1" * 64}:
        return
    parts = [value[i : i + 13] for i in range(0, 64, 13)]
    for band, text in enumerate(parts):
        for previous, signature in db.execute(
            """SELECT s.node,s.value FROM bands b JOIN signatures s ON b.id=s.id
               WHERE b.kind=? AND b.band=? AND b.value=? AND s.node!=?""",
            (kind, band, text, node),
        ):
            if sum(a != b for a, b in zip(value, signature, strict=True)) <= 4:
                matches[f"{kind}_edges"] += int(join(db, node, previous))
    idx = db.execute(
        "INSERT INTO signatures(node,kind,value) VALUES(?,?,?)", (node, kind, value)
    ).lastrowid
    db.executemany(
        "INSERT INTO bands VALUES(?,?,?,?)",
        ((kind, i, part, idx) for i, part in enumerate(parts)),
    )


def distinct_text(record):
    return sorted(
        {
            dedup_text(s)
            for s in (
                record.text,
                record.original_text,
                record.translation,
                record.original_translation,
            )
        }
        - {""}
    )


def add(db, node, record, result, matches):
    db.execute("INSERT INTO nodes VALUES(?,?,1)", (node, node))
    connect_key(db, node, ["record", record.language, record.modality, record.id])
    for kind, values in result["groups"].items():
        for value in sorted(values):
            connect_key(db, node, [kind, value])
    for text in distinct_text(record):
        connect_key(db, node, ["text", text])
    features = result["features"]
    one_hash = record.pcm_sha256 or features.get("audio_pcm")
    if one_hash:
        connect_key(db, node, ["pcm", one_hash])
    if features.get("media_sha256"):
        connect_key(db, node, ["media", features["media_sha256"]])
    for kind, value in fingerprints(record, result):
        connect_feature(db, node, kind, value, matches)


def connect_feature(db, node, kind, value, matches):
    if kind == "near_text":
        similarity_text(db, node, value, matches)
    else:
        similarity_media(db, node, kind, value, matches)


def assign(db):
    db.executescript("""
        CREATE TABLE components (component INTEGER PRIMARY KEY, group_id TEXT, split TEXT, frozen INTEGER);
        CREATE INDEX membership_keys ON membership(key);
        CREATE INDEX candidates_component ON candidates(component);
        CREATE INDEX nodes_parent ON nodes(parent);
    """)
    for (node,) in db.execute("SELECT id FROM nodes ORDER BY id"):
        parent = root(db, node)
        db.execute("UPDATE candidates SET component=? WHERE seq=?", (parent, node))
    db.execute(
        """INSERT INTO components SELECT c.component,min(m.key),NULL,0
           FROM candidates c JOIN membership m ON c.seq=m.node GROUP BY c.component"""
    )


def assign_splits(db, seed):
    summary = Counter()
    for component, group_id in db.execute(
        "SELECT component,group_id FROM components ORDER BY group_id"
    ):
        existing = {
            name
            for (name,) in db.execute(
                """SELECT DISTINCT p.split FROM candidates c JOIN membership m ON c.seq=m.node
               JOIN previous p ON p.key=m.key WHERE c.component=?
               UNION SELECT a.split FROM anchors a JOIN nodes n ON a.node=n.id WHERE n.parent=?""",
                (component, component),
            )
        }
        evaluation = db.execute(
            "SELECT 1 FROM candidates WHERE component=? AND eval_ok LIMIT 1",
            (component,),
        ).fetchone()
        if len(existing) > 1:
            split = "quarantine"
        elif existing:
            split = next(iter(existing))
        elif evaluation:
            value = int(digest([seed, group_id])[:8], 16) % 100
            split = "test" if value >= 90 else "validation" if value >= 80 else "train"
        else:
            split = "train"
        db.execute(
            "UPDATE components SET split=?,frozen=? WHERE component=?",
            (split, bool(existing), component),
        )
        summary[split] += 1
    # Give small feasible pilots held-out splits when hashing leaves one empty.
    for language, modality in db.execute(
        "SELECT DISTINCT language,modality FROM candidates WHERE eval_ok ORDER BY 1,2"
    ):
        for split in SPLITS[1:]:
            status = db.execute(
                """SELECT count(DISTINCT components.component),count(DISTINCT CASE WHEN split=? THEN components.component END)
                   FROM candidates c JOIN components USING(component) WHERE c.language=? AND c.modality=?
                   AND eval_ok AND split IN ('train','validation','test')""",
                (split, language, modality),
            ).fetchone()
            if status[0] < 3 or status[1]:
                continue
            pick = db.execute(
                """SELECT components.component FROM candidates c JOIN components USING(component)
                   WHERE c.language=? AND c.modality=? AND eval_ok AND split='train' AND frozen=0
                   GROUP BY components.component ORDER BY group_id LIMIT 2""",
                (language, modality),
            ).fetchall()
            if len(pick) == 2:
                db.execute(
                    "UPDATE components SET split=?,frozen=1 WHERE component=?",
                    (split, pick[0][0]),
                )
                summary["train"] -= 1
                summary[split] += 1
    return dict(summary)
