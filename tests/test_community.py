import hashlib
import io
import json
import shutil
import wave
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from services.api.community.auth import add_account
from services.api.community.db import Store
from services.api.community.schema import CONSENT_VERSION, Credentials
from services.api.main import create_app

API = "/community/api"
PASSWORD = "isolated-test-password"
HEADERS = {"X-Community-Request": "1", "Origin": "http://localhost:3000"}
FIXTURES = Path(__file__).parent / "fixtures" / "lingua_native.jsonl"
SCRIPT_FIXTURE, TIBETAN_FIXTURE, _ = [
    json.loads(line)["text"]
    for line in FIXTURES.read_text(encoding="utf-8").splitlines()
]


@pytest.fixture(scope="module")
def community(tmp_path_factory):
    root = tmp_path_factory.mktemp("community-integration")
    with pytest.MonkeyPatch.context() as override:
        override.setenv("HLA_DATA_DIR", str(root))
        override.setenv("HLA_COMMUNITY_ENABLED", "1")
        override.setenv("HLA_COMMUNITY_ORIGIN", HEADERS["Origin"])
        override.setenv("HLA_COMMUNITY_OPEN_SIGNUP", "0")
        override.setenv("HLA_COMMUNITY_SECURE_COOKIE", "0")
        store = Store(root / "community")
        staff = (
            ("author", "contributor", []),
            ("stranger", "contributor", []),
            ("reviewer-a", "reviewer", ["lep"]),
            ("reviewer-b", "reviewer", ["lep"]),
            ("bhutia-reviewer", "reviewer", ["sip"]),
            ("adjudicator", "adjudicator", ["lep"]),
        )
        app = create_app()
        clients = {}
        for username, role, langs in staff:
            credentials = Credentials(username=username, password=PASSWORD)
            add_account(store, credentials, role, langs)
            client = TestClient(app, headers=HEADERS)
            response = client.post(API + "/login", json=credentials.model_dump())
            assert response.status_code == 200
            assert "HttpOnly" in response.headers["set-cookie"]
            assert "SameSite=strict" in response.headers["set-cookie"]
            clients[username] = client
        yield app, store, clients
        for client in clients.values():
            client.close()


def create(author, kind="text", training=True, **values):
    identifier = str(uuid4())
    body = {
        "id": identifier,
        "content": {
            "language": "lep",
            "kind": kind,
            "text": SCRIPT_FIXTURE,
            "provenance": "Isolated engineering fixture",
            **values,
        },
        "consent": {"version": CONSENT_VERSION, "accepted": True, "training": training},
    }
    response = author.post(API + "/items", json=body)
    assert response.status_code == 201, response.text
    assert author.post(API + "/items", json=body).json()["id"] == identifier
    return f"{API}/items/{identifier}", body


def submit(author, path, version=1):
    response = author.post(path + "/submit", json={"version": version})
    assert response.status_code == 200, response.text
    return response.json()["status"]


def vote(client, path, decision="approve", version=1, **fields):
    payload = {
        "version": version,
        "decision": decision,
        "note": "Isolated test decision",
        **fields,
    }
    if decision == "approve":
        payload["language_confirmed"] = True
    return client.post(path + "/review", json=payload)


def put(author, path, content, version=1):
    return author.put(
        path + "/attachment",
        content=content,
        headers={
            "Content-Type": "application/octet-stream",
            "X-Draft-Version": str(version),
        },
    )


def test_auth_roles_and_csrf(community):
    app, _, users = community
    guest = TestClient(app)
    assert guest.get(API + "/items").status_code == 401
    assert guest.post(API + "/login", json={}).status_code == 403
    assert (
        guest.post(
            API + "/login",
            headers={**HEADERS, "Origin": "https://other.example"},
            json={},
        ).status_code
        == 403
    )
    assert (
        guest.post(
            API + "/register",
            headers=HEADERS,
            json={"username": "random", "password": PASSWORD},
        ).status_code
        == 403
    )
    assert users["author"].post(API + "/exports").status_code == 403
    response = guest.post(
        API + "/login",
        headers=HEADERS,
        json={"username": "no-such-user", "password": PASSWORD},
    )
    assert response.status_code == 401
    assert PASSWORD not in response.text
    with pytest.MonkeyPatch.context() as override:
        override.setenv("HLA_COMMUNITY_OPEN_SIGNUP", "1")
        creds = {"username": "optional-self-signup", "password": PASSWORD}
        assert (
            guest.post(
                API + "/register", headers=HEADERS, json={**creds, "role": "reviewer"}
            ).status_code
            == 422
        )
        assert (
            guest.post(API + "/register", headers=HEADERS, json=creds).status_code
            == 201
        )
        assert (
            guest.post(API + "/login", headers=HEADERS, json=creds).status_code == 200
        )
        assert guest.get(API + "/session").json()["role"] == "contributor"
        assert guest.post(API + "/logout", headers=HEADERS).status_code == 204
        assert guest.get(API + "/session").status_code == 401
    guest.close()


def test_independence_adjudication_export_and_withdrawal(community):
    _, _, users = community
    author, one, two, adjudicator = (
        users[key] for key in ("author", "reviewer-a", "reviewer-b", "adjudicator")
    )
    path, body = create(
        author, "translation", translation="Engineering only", target_language="eng"
    )
    id_ = body["id"]
    assert users["stranger"].get(path).status_code == 404
    assert one.get(path).status_code == 404
    assert submit(author, path) == "submitted"
    assert users["bhutia-reviewer"].get(path).status_code == 404
    assert (
        adjudicator.post(
            path + "/review",
            json={
                "version": 1,
                "decision": "reject",
                "note": "Premature",
            },
        ).status_code
        == 409
    )
    assert (
        one.post(
            path + "/review",
            json={
                "version": 1,
                "decision": "approve",
                "note": "No language attestation",
            },
        ).status_code
        == 422
    )
    assert vote(one, path).json()["status"] == "in_review"
    assert not two.get(path).json()["reviews"]
    assert not author.get(path).json()["reviews"]
    assert vote(one, path).status_code == 409
    assert (
        vote(two, path, translation="Different engineering annotation").json()["status"]
        == "adjudication"
    )
    assert len(adjudicator.get(path).json()["reviews"]) == 2
    assert vote(adjudicator, path).json()["status"] == "approved"
    withheld, _ = create(author, training=False)
    submit(author, withheld)
    vote(one, withheld)
    assert vote(two, withheld).json()["status"] == "approved"
    export = adjudicator.post(API + "/exports").json()
    assert export["records"] >= 1
    url = f"{API}/exports/{export['id']}"
    response = adjudicator.get(url)
    matches = [
        json.loads(line)
        for line in response.text.splitlines()
        if f'"id": "{id_}"' in line
    ]
    assert len(matches) == 1
    (manifest,) = matches
    assert (
        manifest["original_text"] == SCRIPT_FIXTURE
        and manifest["target_language"] == "eng"
    )
    assert (
        manifest["training_permission"] == "allowed" and not manifest["voice_synthesis"]
    )
    assert len(manifest["decisions"]) == 3
    assert withheld.rsplit("/", 1)[-1] not in response.text
    assert (
        users["stranger"].post(path + "/withdraw", json={"version": 1}).status_code
        == 404
    )
    assert (
        author.post(path + "/withdraw", json={"version": 1}).json()["status"]
        == "withdrawn"
    )
    assert author.get(path).json()["content"] is None
    assert adjudicator.get(url).status_code == 410
    next_records = adjudicator.get(API + "/revocations").json()["items"]
    assert any(
        item["contribution"] == id_ and export["id"] in item["exports"]
        for item in next_records
    )
    export = adjudicator.post(API + "/exports").json()
    assert id_ not in adjudicator.get(f"{API}/exports/{export['id']}").text


def test_correction_reopens_with_fresh_consent_and_reviewer_votes(community):
    _, _, users = community
    author, one, two = (users[key] for key in ("author", "reviewer-a", "reviewer-b"))
    path, body = create(author)
    submit(author, path)
    assert vote(one, path, decision="correct").json()["status"] == "in_review"
    assert vote(two, path, decision="correct").json()["status"] == "needs_correction"
    body["content"]["provenance"] = "Corrected engineering metadata"
    revised = author.post(
        path + "/revise",
        json={
            "version": 1,
            "content": body["content"],
            "consent": body["consent"],
        },
    )
    assert (revised.status_code, revised.json()["version"]) == (200, 2)
    assert submit(author, path, 2) == "submitted"
    assert vote(one, path).status_code == 409
    assert vote(one, path, version=2).json()["status"] == "in_review"
    assert vote(two, path, version=2).json()["status"] == "approved"


def test_pdf_ocr_validation_and_media_purge(community):
    _, store, users = community
    author, one, two = (users[key] for key in ("author", "reviewer-a", "reviewer-b"))
    path, _ = create(author, "document", text="")
    assert author.post(path + "/submit", json={"version": 1}).status_code == 422
    assert (
        put(author, path, b"<!doctype html><p>Invalid document</p>").status_code == 415
    )
    assert put(author, path, b"a" * (12 * 1024 * 1024 + 1)).status_code == 413
    file = io.BytesIO()
    page = Image.new("RGB", (80, 120), "white")
    page.save(file, "PDF", save_all=True, append_images=[page])
    assert put(author, path, file.getvalue()).status_code == 200
    files = list(store.media.iterdir())
    assert all(not entry.name.startswith(".incoming-") for entry in files)
    asset = next(entry for entry in files if entry.read_bytes() == file.getvalue())
    assert (
        author.get(path).json()["attachment"]["sha256"]
        == hashlib.sha256(file.getvalue()).hexdigest()
    )
    assert submit(author, path) == "submitted"
    preview = one.get(path + "/file?page=2")
    assert preview.status_code == 200 and preview.headers["Content-Type"] == "image/png"
    assert one.get(path + "/file?page=3").status_code == 404
    assert vote(one, path, pages=[SCRIPT_FIXTURE]).status_code == 422
    assert vote(one, path, pages=[SCRIPT_FIXTURE, ""]).status_code == 200
    assert vote(two, path, pages=[SCRIPT_FIXTURE, ""]).json()["status"] == "approved"
    assert author.get(path).json()["annotation"]["pages"] == [SCRIPT_FIXTURE, ""]
    assert author.post(path + "/withdraw", json={"version": 1}).status_code == 200
    assert not asset.exists()
    assert one.get(path + "/file").status_code == 404


@pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
    reason="FFmpeg and FFprobe required",
)
@pytest.mark.parametrize("kind", ["audio", "pronunciation"])
def test_speech_and_pronunciation_upload_and_authenticated_playback(community, kind):
    _, store, users = community
    author, one, two = (users[key] for key in ("author", "reviewer-a", "reviewer-b"))
    path, _ = create(author, kind)
    output = io.BytesIO()
    with wave.open(output, "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        audio.writeframes(bytes(16000))
    binary = output.getvalue()
    response = put(author, path, binary)
    assert response.status_code == 200, response.text
    submit(author, path)
    assert (
        one.get(path).json()["attachment"]["sha256"]
        == hashlib.sha256(binary).hexdigest()
    )
    assert users["stranger"].get(path + "/file").status_code == 404
    response = one.get(path + "/file", headers={"Range": "bytes=0-15"})
    assert response.status_code == 206 and response.content == binary[:16]
    assert vote(one, path).status_code == 200
    assert vote(two, path).json()["status"] == "approved"
    assert author.post(path + "/withdraw", json={"version": 1}).status_code == 200
    assert not any(entry.read_bytes() == binary for entry in store.media.iterdir())
