"""Contribution visibility, review consensus, and purpose-scoped exports."""

import hashlib
import json
from uuid import uuid4

from fastapi import HTTPException

from lingua_data.corpus.quality import normalize

from .db import encoded, event, now
from .schema import SCRIPTS, native_text

REVIEWABLE = {"submitted", "in_review", "adjudication"}
OUTCOMES = {"approve": "approved", "correct": "needs_correction", "reject": "rejected"}


def permitted_language(actor, language):
    return language in json.loads(actor["languages"])


def selected(db, id_, actor, owner_only=False):
    row = db.execute("SELECT * FROM contributions WHERE id=?", (id_,)).fetchone()
    if not row or (
        row["owner"] != actor["id"]
        and (
            owner_only
            or actor["role"] == "contributor"
            or not permitted_language(actor, row["language"])
            or row["status"] == "draft"
        )
    ):
        raise HTTPException(404, "Contribution not found")
    return row


def check_version(row, version, states):
    if row["version"] != version or row["status"] not in states:
        raise HTTPException(409, "Contribution changed. Refresh and try again.")


def description(db, row, actor, details=False):
    result = {
        key: row[key]
        for key in ("id", "language", "kind", "version", "status", "created", "updated")
    }
    if not details:
        return result
    media = json.loads(row["media"] or "null")
    if media:
        media.pop("file")
    result.update(
        content=json.loads(row["content"] or "null"),
        attachment=media,
        annotation=json.loads(row["final"] or "null"),
    )
    if row["status"] == "withdrawn":
        result["history"] = [
            dict(entry)
            for entry in db.execute(
                """SELECT version,action,status,recorded FROM events
                   WHERE contribution=? ORDER BY seq DESC LIMIT 100""",
                (row["id"],),
            )
        ]
        return result
    result["consent"] = dict(
        db.execute(
            "SELECT policy,training,accepted FROM consents WHERE contribution=? AND version=?",
            (row["id"], row["version"]),
        ).fetchone()
    )
    if actor["role"] == "reviewer" and row["status"] in REVIEWABLE:
        predicate, params = "AND reviewer=?", (actor["id"],)
        event_predicate = "AND (actor=? OR action IN ('submitted','revised','created'))"
        event_params = params
    else:
        predicate, params, event_predicate, event_params = "", (), "", ()
    result["reviews"] = [
        dict(vote)
        for vote in db.execute(
            f"""SELECT version,reviewer,decision,note,recorded,annotation FROM votes
            WHERE contribution=? {predicate} ORDER BY recorded LIMIT 100""",
            (row["id"], *params),
        )
    ]
    result["history"] = [
        dict(entry)
        for entry in db.execute(
            f"""SELECT version,action,status,recorded FROM events
            WHERE contribution=? {event_predicate} ORDER BY seq DESC LIMIT 100""",
            (row["id"], *event_params),
        )
    ]
    if actor["role"] == "contributor":
        if row["status"] in REVIEWABLE:
            result["reviews"] = []
            result["history"] = [
                e
                for e in result["history"]
                if e["action"]
                in {
                    "created",
                    "submitted",
                    "revised",
                }
            ]
        else:
            for vote in result["reviews"]:
                vote.pop("reviewer")
    return result


def record_consent(db, id_, version, consent):
    db.execute(
        "INSERT INTO consents VALUES(?,?,?,?,?,?)",
        (id_, version, uuid4().hex, consent.version, consent.training, now()),
    )


def make_annotation(row, review):
    if review.decision != "approve":
        if review.text or review.translation or review.pages:
            raise HTTPException(
                422, "Use the review note to describe requested changes"
            )
        return {}
    if not review.language_confirmed:
        raise HTTPException(422, "Confirm the contribution language before approval")
    original = json.loads(row["content"])
    if row["kind"] == "document":
        if (
            review.text
            or review.translation
            or len(review.pages) != json.loads(row["media"])["pages"]
        ):
            raise HTTPException(
                422, "Supply one OCR transcription field per document page"
            )
        try:
            native_text(" ".join(review.pages), row["language"])
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        return {
            "pages": review.pages,
            "pages_nfc": [normalize(page) for page in review.pages],
            "language_confirmed": True,
        }
    if review.pages:
        raise HTTPException(422, "OCR page transcriptions apply only to documents")
    text = review.text or original["text"]
    translation = review.translation or original["translation"]
    if not text.strip():
        raise HTTPException(
            422, "Approval needs a native transcription, label or original text"
        )
    try:
        native_text(text, row["language"])
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    if row["kind"] == "translation":
        if not translation.strip():
            raise HTTPException(422, "Approval needs a verified translation")
    elif translation:
        raise HTTPException(
            422, "Translation applies only to translation contributions"
        )
    return {
        "text": text,
        "translation": translation,
        "text_nfc": normalize(text),
        "translation_nfc": normalize(translation),
        "language_confirmed": True,
    }


def review_item(db, row, actor, review):
    adjudicate = actor["role"] == "adjudicator"
    check_version(
        row,
        review.version,
        {"adjudication"} if adjudicate else {"submitted", "in_review"},
    )
    votes = db.execute(
        "SELECT * FROM votes WHERE contribution=? AND version=?",
        (row["id"], row["version"]),
    ).fetchall()
    if row["owner"] == actor["id"] or any(
        vote["reviewer"] == actor["id"] for vote in votes
    ):
        raise HTTPException(409, "An independent reviewer is required")
    annotation = make_annotation(row, review)
    db.execute(
        "INSERT INTO votes VALUES(?,?,?,?,?,?,?)",
        (
            row["id"],
            row["version"],
            actor["id"],
            review.decision,
            review.note,
            encoded(annotation),
            now(),
        ),
    )
    final = None
    if adjudicate:
        status = OUTCOMES[review.decision]
        final = annotation
    elif not votes:
        status = "in_review"
    else:
        first = votes[0]
        if first["decision"] == review.decision and all(
            json.loads(first["annotation"]).get(key) == annotation.get(key)
            for key in ("text_nfc", "translation_nfc", "pages_nfc")
        ):
            status = OUTCOMES[review.decision]
            # Select the earlier reviewed spelling if equivalent under NFC.
            final = json.loads(first["annotation"])
        else:
            status = "adjudication"
    db.execute(
        "UPDATE contributions SET status=?,final=?,updated=? WHERE id=?",
        (status, encoded(final) if final is not None else None, now(), row["id"]),
    )
    event(db, row, actor["id"], "adjudicated" if adjudicate else "reviewed", status)
    return status


def withdraw(db, row, actor):
    stamp = now()
    if row["media"]:
        db.execute(
            "INSERT OR IGNORE INTO purges VALUES(?)",
            (json.loads(row["media"])["file"],),
        )
    db.execute("DELETE FROM votes WHERE contribution=?", (row["id"],))
    db.execute(
        """UPDATE contributions SET status='withdrawn',content=NULL,final=NULL,media=NULL,bytes=0,updated=?
           WHERE id=?""",
        (stamp, row["id"]),
    )
    db.execute(
        """UPDATE exports SET revoked=?
           WHERE revoked IS NULL AND id IN (SELECT export FROM export_items WHERE contribution=?)""",
        (stamp, row["id"]),
    )
    event(db, row, actor["id"], "withdrawn", "withdrawn")


def manifest_row(row, votes):
    content = json.loads(row["content"])
    media = json.loads(row["media"] or "null")
    item = {
        "schema_version": 1,
        "source_id": "community",
        "source_locator": f"{row['id']}:{row['version']}",
        "origin": "authentic",
        "id": row["id"],
        "revision": row["version"],
        "kind": row["kind"],
        "language": row["language"],
        "script": SCRIPTS[row["language"]],
        "target_language": content["target_language"],
        "source_context": content["provenance"],
        "submitted_at": row["created"],
        "review_status": "approved",
        "tier": "silver",
        "licence": "project-private-contributor-consent",
        "consent_id": row["consent_id"],
        "consent_version": row["policy"],
        "consent_recorded": row["accepted"],
        "training_permission": "allowed",
        "redistribution": False,
        "voice_synthesis": False,
        "original_text": content["text"],
        "original_translation": content["translation"],
        "annotation": json.loads(row["final"]),
        "asset": {key: value for key, value in media.items() if key != "file"}
        if media
        else None,
        "input_sha256": media["sha256"]
        if media
        else hashlib.sha256(row["content"].encode()).hexdigest(),
        "group_id": f"community:{row['owner']}",
        "decisions": [dict(vote) for vote in votes],
    }
    if media:
        item["asset"]["path"] = f"media/{media['file']}"
    return item
