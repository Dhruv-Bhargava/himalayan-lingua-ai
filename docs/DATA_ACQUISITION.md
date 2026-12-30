# Phase 02 dataset acquisition

The engine uses the [discovery registry](../research/DATASET_REGISTRY.json) for source identity and access class, and the [acquisition catalogue](../configs/acquisition.json) for per-file download decisions. Approval is scoped to one exact locator, revision, language set, and licence. Training and redistribution permissions are separate from file access. The CLI requires a documented grant for gated, permission-required, or restricted sources, and recording consent evidence for authentic speech. Unverified and unavailable sources need an updated discovery record before acquisition.

## Run the CLI

From the repository root in PowerShell:

```powershell
$env:UV_CACHE_DIR = Join-Path $PWD '.uv-cache'
uv sync --locked --python 3.12
uv run --locked python -m lingua_data.acquisition list --language lep
uv run --locked python -m lingua_data.acquisition preview asjp-lepcha-wordlist
uv run --locked python -m lingua_data.acquisition download asjp-lepcha-wordlist
uv run --locked python -m lingua_data.acquisition resume asjp-lepcha-wordlist
uv run --locked python -m lingua_data.acquisition check asjp-lepcha-wordlist
```

`preview` is offline and lists blockers even when it exits successfully. `download` returns the existing verified manifest if the asset was already acquired. `resume` uses a strong ETag with Range/If-Range or an expected SHA-256 to combine bytes safely. If the server sends a full response or the old partial cannot be validated, the engine starts from byte zero. `check` rereads the raw object and checks its byte length and checksum against the receipt. Altered objects fail integrity verification. Use a new asset ID for a changed locator or version.

The default is one active download or extraction worker per dataset root, 128 KiB download chunks, 16 MiB per file, 2 MiB/s, 512 MiB free disk reserve, and up to three retries for transient failures. Set global options before the command. The engine checks declared length and enforces the size cap during streaming. For an approved larger file, set `--max-mib` just above the published size. The other controls are `--rate-kib`, `--reserve-mib`, and `--retries`. Use `--root` only with a dedicated, Git-ignored filesystem location.

Supported payloads are HTTP(S) and revision-pinned Hugging Face files in PDF, common audio, CSV/TSV, TXT, JSON/JSONL, XML, Parquet, ZIP and TAR formats. Acquisition stores the original payload without parsing PDF, audio or structured files. ZIP and plain, gzip, and bzip2 TAR extraction is explicit. ZIP64, encrypted ZIPs, unsupported ZIP compression, links, and special files are excluded. Expanded byte and entry limits, case-collision and traversal checks apply. Extracted files go to a separate derived directory. The default expanded budget is 128 MiB.

```powershell
uv run --locked python -m lingua_data.acquisition extract bhartiocr-lep-pilot --max-expanded-mib 128
```

Partial files and their identity stay in `datasets/acquisition-staging/`. Verified originals are marked read-only and stored by asset ID and SHA-256 under `datasets/raw/`. The engine refuses to overwrite raw objects or completed receipts. Receipts are in `datasets/manifests/acquisition/` and derived extraction is in `datasets/processed/acquisition/`. These paths are ignored by Git. A local SHA-256 supports repeatable integrity checks. When the publisher supplies an expected checksum, the engine compares it before publishing. Internet Archive's legacy MD5 is recorded as a publisher checksum alongside local SHA-256.

## Actual local acquisitions

All three downloads were checked by the CLI and independently rehashed with PowerShell `Get-FileHash`. They are local files, with permission decisions recorded in their ignored receipts.

| File | Bytes | SHA-256 | Content status |
| --- | ---: | --- | --- |
| `LEPCHA.txt` | 799 | `29279823af53ec52ccdb1d9543780da7f3200e14a07f38dffad6ddb21b3d785f` | ASJP comparative wordlist, Lepcha header verified. Unreviewed phonetic notation. |
| `SIKKIMESE.txt` | 683 | `4be937fd0351cfef3dbe3a2ca0d18ea123dbdeaaf06c88aed0b0c3fe27c38ac7` | ASJP comparative wordlist, Sikkimese header verified. Unreviewed phonetic notation. |
| `cu31924023194198_djvu.txt` | 2,295,592 | `d76705fda1c4d7ee365763696cfba92de2cd9b47adec25f4a3a3c1a6a2561800` | Machine-derived historical dictionary text, matched publisher MD5 `47f72d15c82cf2fbb6e1e5782e210487`. The 72,854 lines contain zero characters in the Lepcha Unicode block. Use for historical reference only pending review. |

[ASJP Lepcha](https://asjp.clld.org/languages/LEPCHA) · [ASJP Sikkimese](https://asjp.clld.org/languages/SIKKIMESE) · [Internet Archive metadata](https://archive.org/metadata/cu31924023194198)

## BhartiOCR and Tibetan transfer

The pinned BhartiOCR tree contains 50 TAR files under `data/lepcha/`, totalling 2,067,875,840 bytes. The card describes paired WebP images and JSON labels. Its smallest individual shard at the checked revision is `lep_train_00005.tar` (40,499,200 bytes). The gate concealed a usable publisher SHA-256 in the public metadata. The catalogue and CLI restrict BhartiOCR acquisition to this exact synthetic `lep` pilot. No approved credential or item-level rights grant was available. [Dataset and access form](https://huggingface.co/datasets/broadintelligencelabs/BhartiOCR) · [Pinned Lepcha file metadata](https://huggingface.co/api/datasets/broadintelligencelabs/BhartiOCR/tree/d2d83c6657179b8a957c723d151c6c8dfbc0b642/data/lepcha?limit=100)

1. Sign in to Hugging Face and select **Request access** on the dataset page. Ask the maintainer to authorize just `data/lepcha/lep_train_00005.tar` at revision `d2d83c6657179b8a957c723d151c6c8dfbc0b642`. Request the publisher SHA-256 and written permission for the intended input text, fonts, images, labels, model training, and redistribution or weights release if applicable. [Gated dataset documentation](https://huggingface.co/docs/hub/en/datasets-gated)
2. After approval, create a scoped read token and expose it locally as `HF_TOKEN`. Copy `configs/acquisition.json` to the Git-ignored `local_data/acquisition.json`. For the pilot only, record the licence and permission references in `rights_evidence` and `access_evidence`, enter the publisher checksum if supplied, and set `approved` to true. Set training and redistribution decisions based on the grant.
3. Preview the exact asset. Once it shows no blockers, approve the 40 MiB transfer and download it. Verify the receipt before separately extracting it. Use the same local catalogue for all commands.

```powershell
uv run --locked python -m lingua_data.acquisition --catalogue local_data/acquisition.json --max-mib 40 preview bhartiocr-lep-pilot
uv run --locked python -m lingua_data.acquisition --catalogue local_data/acquisition.json --max-mib 40 download bhartiocr-lep-pilot
uv run --locked python -m lingua_data.acquisition --catalogue local_data/acquisition.json check bhartiocr-lep-pilot
uv run --locked python -m lingua_data.acquisition --catalogue local_data/acquisition.json extract bhartiocr-lep-pilot
```

OpenPecha Stok is a Tibetan (`bod`, `Tibt`) handwritten OCR transfer candidate. Its card marks the images and transcriptions CC0 and its pinned Parquet is 265,161,796 bytes. It has a blocked catalogue entry pending a transfer experiment and bulk approval. OpenPecha's Google Books corpus has a database licence and separate rights questions for source scans. Evaluate any transfer on independently annotated Bhutia (`sip`, `Tibt`) pages and retain the authentic language codes in every manifest. [Stok dataset](https://huggingface.co/datasets/openpecha/stok) · [Google Books corpus](https://huggingface.co/datasets/openpecha/OCR-Google_Books)

## Request restricted academic speech

1. Open the [ICU Language DB Audio Request Form](https://forms.gle/FZvb6hd5Nw3KfCH88). Request ICULD-0002 (Drenjongke words) and ICULD-0003 (Drenjongke words in frame sentences). For a phonetic-only experiment, request ICULD-0005 or 0009 separately because their deposit notices specify research use. [PhoPhoNO index](https://phophono.aa-ken.jp/drenjongke.php) · [ICULD-0005 access notice](https://icu.repo.nii.ac.jp/record/4959/files/5_ICULD0005.pdf)
2. Use the project or institutional email address. If the form cannot be opened, contact `icu.langdb@gmail.com`. Name Himalayan Lingua AI and request a small audio sample with UTF-8 prompt text, alignment or recording IDs, de-identified speaker/session grouping, file sizes and SHA-256. Ask whether the consent permits local ASR evaluation and training. Ask separately about cloud processing, hackathon demonstration, distribution of transcript or audio extracts, release of model weights, and required retention, citation or deletion. Request a written response covering each purpose. Voice synthesis requires a separate explicit grant.
3. Store permission details privately, add an exact file entry in the local acquisition catalogue, and record the access and consent references. Leave any unapproved use excluded from the purpose-specific decisions. Apply for a similarly scoped release of the Lepcha recordings through [Rong Digital Archive](https://www.rongarchive.org/).

The Meta Sikkimese pilot is public but 316,342,932 bytes. It remains pending recording-scope review and explicit large-transfer approval. The ICU POS file remains pending clarification of third-party phrase-book and translated material in the corpus. [Meta file tree](https://huggingface.co/api/datasets/facebook/omnilingual-asr-corpus/tree/8648ba8946377697b427ae952076e49fc0e5e44d/data/sip_Tibt) · [ICU corpus](https://github.com/ICULingLab/drenjongke)
