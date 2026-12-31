"""Password authentication and revocable browser sessions."""

import hashlib
import secrets
import sqlite3
import time
from threading import Lock
from uuid import uuid4

from fastapi import HTTPException

from .db import encoded

COOKIE = "hla_community"
SESSION_SECONDS = 8 * 3600
KDF_LOCK = Lock()


def fingerprint(value):
    return hashlib.sha256(value.encode()).hexdigest()


def password_digest(password, salt):
    with KDF_LOCK:
        return hashlib.scrypt(
            password.encode(),
            salt=bytes.fromhex(salt),
            n=2**15,
            r=8,
            p=3,
            maxmem=64 * 1024 * 1024,
        ).hex()


def add_account(store, credentials, role, languages):
    salt = secrets.token_hex(16)
    digest = password_digest(credentials.password, salt)
    account = uuid4().hex
    with store.connect(write=True) as db:
        try:
            db.execute(
                "INSERT INTO accounts VALUES(?,?,?,?,?)",
                (
                    account,
                    credentials.username,
                    f"{salt}:{digest}",
                    role,
                    encoded(languages),
                ),
            )
        except sqlite3.IntegrityError as error:
            raise HTTPException(409, "Username is already in use") from error
    return account


def throttle(store, key, limit, period=300):
    instant = int(time.time())
    with store.connect(write=True) as db:
        db.execute("DELETE FROM throttle WHERE until<=?", (instant,))
        row = db.execute(
            """INSERT INTO throttle VALUES(?,1,?)
               ON CONFLICT(bucket) DO UPDATE SET count=count+1 RETURNING count""",
            (key, instant + period),
        ).fetchone()
        if row["count"] > limit:
            raise HTTPException(429, "Too many attempts. Try again later.")


def login(store, credentials, previous):
    with store.connect() as db:
        row = db.execute(
            "SELECT * FROM accounts WHERE username=?", (credentials.username,)
        ).fetchone()
    salt, digest = row["password"].split(":") if row else ("0" * 32, "0" * 128)
    if (
        not secrets.compare_digest(password_digest(credentials.password, salt), digest)
        or not row
    ):
        raise HTTPException(401, "Invalid username or password")
    token = secrets.token_urlsafe(32)
    instant = int(time.time())
    with store.connect(write=True) as db:
        db.execute(
            "DELETE FROM sessions WHERE expires<=? OR token=?",
            (instant, fingerprint(previous)),
        )
        db.execute(
            "INSERT INTO sessions VALUES(?,?,?)",
            (fingerprint(token), row["id"], instant + SESSION_SECONDS),
        )
    return token


def identity(store, request, *roles):
    token = request.cookies.get(COOKIE, "")
    if not token or len(token) > 64:
        raise HTTPException(401, "Sign in required")
    with store.connect() as db:
        row = db.execute(
            """SELECT a.id,a.username,a.role,a.languages FROM sessions s
               JOIN accounts a ON s.account=a.id WHERE s.token=? AND s.expires>?""",
            (fingerprint(token), int(time.time())),
        ).fetchone()
    if row is None:
        raise HTTPException(401, "Sign in required")
    if roles and row["role"] not in roles:
        raise HTTPException(403, "This account cannot perform that action")
    return row
