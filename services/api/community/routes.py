"""Local community API. The Next.js app proxies this router on the same origin."""

import asyncio
import json
import os
from uuid import UUID, uuid4

from fastapi import APIRouter, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from .auth import (
    COOKIE,
    SESSION_SECONDS,
    add_account,
    fingerprint,
    identity,
    login,
    throttle,
)
from .db import encoded, event, now
from .media import (
    MEDIA_KINDS,
    MEDIA_QUOTA,
    bounded_body,
    inspect_file,
    install_file,
    preview,
    spool,
)
from .schema import (
    CONSENT_NOTICE,
    CONSENT_VERSION,
    Credentials,
    Review,
    Revision,
    Submission,
    Version,
)
from .workflow import (
    check_version,
    description,
    manifest_row,
    record_consent,
    review_item,
    selected,
    withdraw,
)


async def parse(request, schema):
    if request.headers.get("content-type", "").split(";")[0] != "application/json":
        raise HTTPException(415, "Expected application/json")
    body = bytearray()
    async for chunk in bounded_body(request, 850_000):
        body.extend(chunk)
    try:
        return schema.model_validate_json(body)
    except ValidationError as error:
        # Never echo submitted text, passwords or other input in error responses.
        raise HTTPException(
            422, error.errors(include_input=False, include_context=False)[0]["msg"]
        ) from error


def create_router(store):
    router = APIRouter(prefix="/community/api")
    upload_slot = asyncio.Semaphore(1)

    @router.get("/policy")
    def policy():
        return {
            "version": CONSENT_VERSION,
            "notice": CONSENT_NOTICE,
            "open_signup": os.getenv("HLA_COMMUNITY_OPEN_SIGNUP", "0") == "1",
        }

    @router.post("/register", status_code=201)
    async def register(request: Request):
        if os.getenv("HLA_COMMUNITY_OPEN_SIGNUP", "0") != "1":
            raise HTTPException(
                403, "Ask the project operator for a contributor account"
            )
        credentials = await parse(request, Credentials)
        await run_in_threadpool(throttle, store, "registration", 12)
        await run_in_threadpool(add_account, store, credentials, "contributor", [])
        return {"created": True}

    @router.post("/login")
    async def sign_in(request: Request):
        credentials = await parse(request, Credentials)
        await run_in_threadpool(throttle, store, "login:all", 60)
        await run_in_threadpool(throttle, store, "login:" + credentials.username, 8)
        token = await run_in_threadpool(
            login, store, credentials, request.cookies.get(COOKIE, "")
        )
        response = JSONResponse({"signed_in": True})
        response.set_cookie(
            COOKIE,
            token,
            max_age=SESSION_SECONDS,
            httponly=True,
            samesite="strict",
            path="/community/api",
            secure=os.getenv("HLA_COMMUNITY_SECURE_COOKIE", "0") == "1",
        )
        return response

    @router.post("/logout")
    def sign_out(request: Request):
        token = request.cookies.get(COOKIE, "")
        with store.connect(write=True) as db:
            db.execute("DELETE FROM sessions WHERE token=?", (fingerprint(token),))
        response = Response(status_code=204)
        response.delete_cookie(COOKIE, path="/community/api")
        return response

    @router.get("/session")
    def session(request: Request):
        actor = identity(store, request)
        return {
            "id": actor["id"],
            "username": actor["username"],
            "role": actor["role"],
            "languages": json.loads(actor["languages"]),
        }

    @router.get("/items")
    def items(request: Request, offset: int = Query(0, ge=0, le=100_000)):
        actor = identity(store, request)
        with store.connect() as db:
            if actor["role"] == "contributor":
                query, params = "owner=?", (actor["id"],)
            else:
                languages = json.loads(actor["languages"])
                query = "status!='draft' AND language IN (?,?)"
                params = tuple((languages + ["", ""])[:2])
            rows = db.execute(
                f"""SELECT * FROM contributions WHERE {query}
                    ORDER BY updated DESC,id LIMIT 51 OFFSET ?""",
                (*params, offset),
            ).fetchall()
            return {
                "items": [description(db, row, actor) for row in rows[:50]],
                "next": offset + 50 if len(rows) > 50 else None,
            }

    @router.get("/items/{item_id}")
    def item(request: Request, item_id: UUID):
        actor = identity(store, request)
        with store.connect() as db:
            return description(
                db, selected(db, str(item_id), actor), actor, details=True
            )

    @router.post("/items", status_code=201)
    async def create(request: Request):
        actor = identity(store, request, "contributor")
        model = await parse(request, Submission)
        id_ = str(model.id)
        with store.connect(write=True) as db:
            row = db.execute(
                "SELECT * FROM contributions WHERE id=?", (id_,)
            ).fetchone()
            if row:
                if row["owner"] != actor["id"] or row["status"] == "withdrawn":
                    raise HTTPException(409, "This draft ID cannot be reused")
                if row["version"] != 1 or row["content"] != encoded(
                    model.content.model_dump()
                ):
                    raise HTTPException(
                        409, "This draft already exists with different content"
                    )
                consent = db.execute(
                    "SELECT policy,training FROM consents WHERE contribution=? AND version=1",
                    (id_,),
                ).fetchone()
                if (consent["policy"], bool(consent["training"])) != (
                    model.consent.version,
                    model.consent.training,
                ):
                    raise HTTPException(
                        409, "This draft already exists with different consent"
                    )
                return description(db, row, actor)
            if (
                db.execute(
                    "SELECT count(*) FROM contributions WHERE owner=? AND status='draft'",
                    (actor["id"],),
                ).fetchone()[0]
                >= 20
            ):
                raise HTTPException(429, "Finish or withdraw an existing draft")
            stamp = now()
            db.execute(
                """INSERT INTO contributions(id,owner,status,version,language,kind,created,updated,content)
                   VALUES(?,?,'draft',1,?,?,?,?,?)""",
                (
                    id_,
                    actor["id"],
                    model.content.language,
                    model.content.kind,
                    stamp,
                    stamp,
                    encoded(model.content.model_dump()),
                ),
            )
            record_consent(db, id_, 1, model.consent)
            row = selected(db, id_, actor)
            event(db, row, actor["id"], "created", "draft")
            return description(db, row, actor)

    @router.put("/items/{item_id}/attachment")
    async def upload(request: Request, item_id: UUID):
        actor = identity(store, request, "contributor")
        if request.headers.get("content-type") != "application/octet-stream":
            raise HTTPException(415, "Send raw file bytes")
        id_ = str(item_id)
        version = request.headers.get("x-draft-version", "")
        with store.connect() as db:
            row = selected(db, id_, actor, owner_only=True)
            if str(row["version"]) != version or row["status"] != "draft":
                raise HTTPException(409, "Select the current draft")
            if row["kind"] not in MEDIA_KINDS:
                raise HTTPException(422, "This contribution type does not accept files")
        if upload_slot.locked():
            raise HTTPException(
                503, "Another upload is being processed. Retry shortly."
            )
        async with upload_slot:
            path, media = await spool(request, store.media)
            installed = None
            try:
                media.update(await run_in_threadpool(inspect_file, path, row["kind"]))
                with store.connect(write=True) as db:
                    latest = selected(db, id_, actor, owner_only=True)
                    check_version(latest, row["version"], {"draft"})
                    existing = json.loads(latest["media"] or "null")
                    if existing and existing["sha256"] == media["sha256"]:
                        return {"verified": True}
                    used = db.execute(
                        "SELECT coalesce(sum(bytes),0) FROM contributions"
                    ).fetchone()[0]
                    if used - latest["bytes"] + media["bytes"] > MEDIA_QUOTA:
                        raise HTTPException(507, "Community storage quota reached")
                    name = uuid4().hex
                    install_file(store, path, name)
                    installed = store.media / name
                    media["file"] = name
                    if existing:
                        db.execute(
                            "INSERT OR IGNORE INTO purges VALUES(?)",
                            (existing["file"],),
                        )
                    db.execute(
                        "UPDATE contributions SET media=?,bytes=?,updated=? WHERE id=?",
                        (encoded(media), media["bytes"], now(), id_),
                    )
                    event(db, latest, actor["id"], "attachment_updated", "draft")
            except BaseException:
                if installed:
                    installed.unlink(missing_ok=True)
                raise
            finally:
                path.unlink(missing_ok=True)
            store.sweep()
        return {"verified": True}

    @router.post("/items/{item_id}/submit")
    async def submit(request: Request, item_id: UUID):
        actor = identity(store, request, "contributor")
        model = await parse(request, Version)
        with store.connect(write=True) as db:
            row = selected(db, str(item_id), actor, owner_only=True)
            if row["version"] == model.version and row["status"] in {
                "submitted",
                "in_review",
                "adjudication",
                "approved",
                "rejected",
                "needs_correction",
            }:
                return {"status": row["status"]}
            check_version(row, model.version, {"draft"})
            if row["kind"] in MEDIA_KINDS and not row["media"]:
                raise HTTPException(422, "Attach a validated file before submitting")
            db.execute(
                "UPDATE contributions SET status='submitted',updated=? WHERE id=?",
                (now(), row["id"]),
            )
            event(db, row, actor["id"], "submitted", "submitted")
        return {"status": "submitted"}

    @router.post("/items/{item_id}/revise")
    async def revise(request: Request, item_id: UUID):
        actor = identity(store, request, "contributor")
        model = await parse(request, Revision)
        with store.connect(write=True) as db:
            row = selected(db, str(item_id), actor, owner_only=True)
            check_version(row, model.version, {"needs_correction", "draft"})
            if (row["language"], row["kind"]) != (
                model.content.language,
                model.content.kind,
            ):
                raise HTTPException(
                    422, "Keep the original language and contribution type"
                )
            version = row["version"] + 1
            if version > 20:
                raise HTTPException(409, "Revision limit reached")
            record_consent(db, row["id"], version, model.consent)
            db.execute(
                """UPDATE contributions SET version=?,content=?,status='draft',final=NULL,updated=?
                   WHERE id=?""",
                (version, encoded(model.content.model_dump()), now(), row["id"]),
            )
            changed = selected(db, row["id"], actor)
            event(db, changed, actor["id"], "revised", "draft")
            return description(db, changed, actor)

    @router.post("/items/{item_id}/review")
    async def review(request: Request, item_id: UUID):
        actor = identity(store, request, "reviewer", "adjudicator")
        model = await parse(request, Review)
        with store.connect(write=True) as db:
            row = selected(db, str(item_id), actor)
            return {"status": review_item(db, row, actor, model)}

    @router.post("/items/{item_id}/withdraw")
    async def remove(request: Request, item_id: UUID):
        actor = identity(store, request, "contributor")
        model = await parse(request, Version)
        with store.connect(write=True) as db:
            row = selected(db, str(item_id), actor, owner_only=True)
            if row["status"] != "withdrawn":
                if row["version"] != model.version:
                    raise HTTPException(
                        409, "Contribution changed. Refresh and try again."
                    )
                withdraw(db, row, actor)
        store.sweep()
        return {"status": "withdrawn"}

    @router.get("/items/{item_id}/file")
    def attachment(request: Request, item_id: UUID, page: int = Query(1, ge=1, le=50)):
        actor = identity(store, request)
        with store.connect() as db:
            row = selected(db, str(item_id), actor)
            if not row["media"]:
                raise HTTPException(404, "Attachment not found")
            media = json.loads(row["media"])
        path = store.media / media["file"]
        if not path.is_file():
            raise HTTPException(404, "Attachment not found")
        if row["kind"] == "document":
            if page > media["pages"]:
                raise HTTPException(404, "Page not found")
            return Response(preview(path, media["mime"], page), media_type="image/png")
        return FileResponse(path, media_type=media["mime"])

    @router.post("/exports", status_code=201)
    def create_export(request: Request):
        actor = identity(store, request, "adjudicator")
        id_ = uuid4().hex
        with store.connect(write=True) as db:
            db.execute(
                "INSERT INTO exports VALUES(?,?,?,NULL)", (id_, actor["id"], now())
            )
            languages = json.loads(actor["languages"])
            count = db.execute(
                """INSERT INTO export_items
                   SELECT ?,c.id FROM contributions c JOIN consents s
                     ON c.id=s.contribution AND c.version=s.version
                   WHERE c.status='approved' AND s.training=1 AND c.language IN (?,?)""",
                (id_, *((languages + ["", ""])[:2])),
            ).rowcount
        return {"id": id_, "records": count}

    @router.get("/exports/{export_id}")
    def export(request: Request, export_id: UUID):
        actor = identity(store, request, "adjudicator")
        id_ = export_id.hex
        with store.connect() as db:
            row = db.execute(
                "SELECT * FROM exports WHERE id=? AND actor=?", (id_, actor["id"])
            ).fetchone()
            if not row:
                raise HTTPException(404, "Export not found")
            if row["revoked"]:
                raise HTTPException(
                    410, "Export revoked after a contribution was withdrawn"
                )

        def records():
            with store.connect() as db:
                cursor = db.execute(
                    """SELECT c.*,s.id AS consent_id,s.policy,s.accepted FROM export_items i
                       JOIN exports e ON i.export=e.id JOIN contributions c ON i.contribution=c.id
                       JOIN consents s ON c.id=s.contribution AND c.version=s.version
                       WHERE i.export=? AND e.revoked IS NULL AND c.status='approved' AND s.training=1
                       ORDER BY c.id""",
                    (id_,),
                )
                for item in cursor:
                    with store.connect() as live:
                        if live.execute(
                            "SELECT revoked FROM exports WHERE id=?", (id_,)
                        ).fetchone()[0]:
                            return
                    votes = db.execute(
                        """SELECT reviewer,decision,recorded FROM votes
                           WHERE contribution=? AND version=? ORDER BY recorded""",
                        (item["id"], item["version"]),
                    )
                    yield (
                        encoded({"export_id": id_, **manifest_row(item, votes)}) + "\n"
                    )

        return StreamingResponse(
            records(),
            media_type="application/x-ndjson",
            headers={
                "Content-Disposition": f'attachment; filename="community-{id_}.jsonl"',
            },
        )

    @router.get("/revocations")
    def revocations(request: Request, after: int = Query(0, ge=0)):
        actor = identity(store, request, "adjudicator")
        with store.connect() as db:
            rows = db.execute(
                """SELECT e.seq,e.contribution,e.recorded FROM events e
                   JOIN contributions c ON e.contribution=c.id
                   WHERE e.action='withdrawn' AND e.seq>? AND c.language IN (?,?)
                   ORDER BY e.seq LIMIT 101""",
                (after, *((json.loads(actor["languages"]) + ["", ""])[:2])),
            ).fetchall()
            results = []
            for row in rows[:100]:
                exports = [
                    match[0]
                    for match in db.execute(
                        """SELECT i.export FROM export_items i JOIN exports e ON i.export=e.id
                       WHERE i.contribution=? AND e.actor=?""",
                        (row["contribution"], actor["id"]),
                    )
                ]
                results.append({**dict(row), "exports": exports})
            return {
                "items": results,
                "next": rows[99]["seq"] if len(rows) > 100 else None,
            }

    return router
