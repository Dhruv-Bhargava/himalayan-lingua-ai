# Phase 08 community collection

The local community workspace collects consented Lepcha (`lep`) and Bhutia/Drenjongke (`sip`) contributions for private review. Contributors can record or upload speech and pronunciations, enter native text and translations into English or Hindi, upload documents, follow review status, revise a contribution, and withdraw it. Reviewers can play recordings, validate pronunciation and translations, transcribe speech, and correct OCR page by page.

## Run locally

Install Python 3.12, uv, Node.js 24, pnpm 12, and FFmpeg with FFprobe on PATH. Run from the repository root. The API is opt-in and the community interface uses a same-origin proxy to it.

```powershell
uv sync --locked --python 3.12 --group community
pnpm --dir apps/community install --frozen-lockfile
uv run --locked python scripts/fetch_lingua_qa.py
New-Item -ItemType Directory -Force 'apps/community/public/fonts' | Out-Null
Copy-Item 'local_data/phase03/fonts/lepcha/NotoSansLepcha-Regular.ttf' 'apps/community/public/fonts/'
Copy-Item 'local_data/phase03/fonts/lepcha/OFL.txt' 'apps/community/public/fonts/OFL-Lepcha.txt'
Copy-Item 'local_data/phase03/fonts/tibetan/NotoSerifTibetan.ttf' 'apps/community/public/fonts/'
Copy-Item 'local_data/phase03/fonts/tibetan/OFL.txt' 'apps/community/public/fonts/OFL-Tibetan.txt'
```

The font helper verifies the pinned local QA assets or downloads the missing ones. The copied fonts and separate OFL notices are Git-ignored. The text inputs preserve original code points and the export also provides NFC review annotations. Script checks catch missing native letters. A reviewer must verify language identity against the source and content, including the distinction between Tibetan and Bhutia.

Provision accounts from the API terminal. Choose pseudonymous usernames and unique passwords. The CLI prompts for the passwords without echoing them or putting them in command history.

```powershell
$env:HLA_COMMUNITY_ENABLED = '1'
$env:HLA_COMMUNITY_ORIGIN = 'http://localhost:3000'
uv run --locked --group community python -m services.api.community account contributor-one --role contributor
uv run --locked --group community python -m services.api.community account reviewer-one --role reviewer --language lep --language sip
uv run --locked --group community python -m services.api.community account reviewer-two --role reviewer --language lep --language sip
uv run --locked --group community python -m services.api.community account adjudicator-one --role adjudicator --language lep --language sip
uv run --locked --group community uvicorn services.api.main:create_app --factory --host 127.0.0.1 --port 8000 --workers 1
```

Assign reviewer languages according to demonstrated expertise. Staff roles are provisioned by the operator. Set `HLA_COMMUNITY_OPEN_SIGNUP=1` before starting the API if contributor self-registration is needed. Private invitations via operator-created accounts are the default. One person must use only their assigned account for independent review.

In a second terminal, start Next.js and open [the local workspace](http://localhost:3000).

```powershell
pnpm --dir apps/community dev --hostname localhost --port 3000
```

For the production build, run `pnpm --dir apps/community build` followed by `pnpm --dir apps/community start --hostname localhost --port 3000`. For another port or HTTPS origin, update `HLA_COMMUNITY_ORIGIN` to match the full browser origin. If the backend location changes, set `HLA_COMMUNITY_API` before building Next.js. Keep FastAPI on loopback or the private application network. A shared installation needs an authorized HTTPS endpoint, `HLA_COMMUNITY_SECURE_COOKIE=1`, restricted storage permissions and a project operator who can handle contributor requests. Microphone permission is requested only when a contributor starts recording. [Browser recording requirements](https://developer.mozilla.org/en-US/docs/Web/API/MediaDevices/getUserMedia)

## Contributor workflow

1. Sign in and choose a language and contribution type. Describe the material and its provenance. Use original material or confirm the rights needed for submission.
2. Read and accept the versioned consent before recording or uploading. Private model training is optional and independent of permission for review. The form does not grant redistribution or voice synthesis rights.
3. Submit the material and check **My contributions** for its status. Audio can be recorded in the browser or uploaded. Pronunciation includes the word or phrase spoken. For a correction request, review the decision in **Audit history**, update the draft, reconfirm consent, and resubmit. A revision starts a fresh review round.
4. Choose **Withdraw contribution** from the contribution detail to remove the project-held content and invalidate the manifests that contained it.

**Device drafts** can save up to five initial submissions, including a recording or document, in browser IndexedDB. Open the workspace and sign in while connected. If connectivity drops with the form open, record or enter the contribution and use **Save on this device**. When connected again, sign in as the same account in the same browser and send the draft from **Device drafts**. Sending is explicit. There is no background sync, offline sign-in or offline review queue. Device drafts are unencrypted browser storage. Clear them from the UI before leaving a shared device and be aware that browser cleanup can delete unsent drafts.

## Review, storage, and withdrawal

Two language-scoped reviewers independently approve, reject, or request correction. The first decision and annotation are blind to the second reviewer during review. Matching approval requires equivalent NFC annotations. Conflicting decisions or labels go to a separate adjudicator who can inspect both decisions and record a final decision. Approval of an OCR document requires an entry for each page, with empty text permitted for genuinely blank pages. The protected preview renders PDF pages as PNG and supports authenticated audio playback with byte ranges. The review record captures the decision, rationale, version, timestamp, and pseudonymous actor identifier for staff audit.

Uploads stream to temporary files and receive server-generated names and SHA-256 hashes. The API checks file signatures, media formats, audio decoding and duration, and document limits. Defaults are one upload at a time, 12 MiB per file, 180 seconds per audio recording, 50 pages per PDF, 12 megapixels per still image, and a 1 GiB active attachment quota. SQLite and original media live under `local_data/community/` or `HLA_DATA_DIR/community/`. Keep that directory private and use an ignored location outside any static web root. [File upload guidance](https://cheatsheetseries.owasp.org/cheatsheets/File_Upload_Cheat_Sheet.html)

Adjudicators can create a JSONL manifest for approved contributions with private training consent in their assigned languages. The manifest includes the export ID, record and revision IDs, source description, language, original and reviewed text, audit summary, licence and consent reference, attachment checksum and a path relative to the private community data directory. Group IDs are pseudonymous and link records from the same account. These records are provisional human-reviewed data, with no automatic promotion to gold or inclusion in a frozen evaluation split.

Withdrawal clears contribution text and annotations, queues the original file for deletion and revokes every manifest containing the record. The system retains a minimal review-event and consent trail without contribution text, media or decision notes. An interrupted file deletion is retried on startup or with `uv run --locked --group community python -m services.api.community sweep`. Check **Withdrawals** before each use of an exported manifest, then remove revoked copies and dependent artifacts according to [data governance](DATA_GOVERNANCE.md). The operator must apply withdrawals to external copies, retained backups, and models trained from an export. A local app cannot retract a file that another system has already copied.

## Verification

```powershell
uv run --locked --group community pytest -q tests/test_community.py
uv run --locked ruff check .
uv run --locked ruff format --check .
pnpm --dir apps/community check
pnpm --dir apps/community build
```

Integration tests use a temporary database and existing script QA fixtures plus programmatically generated blank media. They exercise permission boundaries, independent review and adjudication, revision-specific consent, authenticated playback, PDF page previews, manifest filtering, withdrawal and export revocation. A local Next.js and FastAPI smoke test verified same-origin sign-in, a WAV upload, ranged playback and withdrawal. A narrow browser viewport verified labelled native-script fields, that the form fit the viewport, and that a device draft could be saved and deleted. No real community contributions are included.
