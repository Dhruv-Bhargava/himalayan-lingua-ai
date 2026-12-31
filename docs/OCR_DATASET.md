# Phase 07 native-script OCR datasets

Phase 07 prepares OCR image-label candidates and authentic document annotations for Lepcha (`lep`, `Lepc`) and Bhutia (`sip`, `Tibt`). Language comes from verified source metadata and the review record. Tibetan (`bod`) and Dzongkha (`dzo`) retain their identities and use the `script_transfer` role.

## Measured pilot

The local engineering run generated 120 images with zero generator issues and zero training-eligible rows. It included 60 Lepcha-script and 60 Tibetan-script images, evenly divided between line and word-sized crops. The images consumed 505,488 encoded bytes. The first 24 images were inspected in the contact sheet for visible marks, punctuation, clipping and legibility. The strings come from the existing Phase 03 shaping fixtures and have no assigned language. Native-speaker verification remains necessary for orthography, mark placement, transcription, real word boundaries, and Bhutia language identity.

No approved BhartiOCR shard or Stok receipt was present in the workspace. No approved native-script text or authentic OCR evaluation document was available. The Phase 07 acceptance counts are therefore zero acquired BhartiOCR pairs inspected, zero eligible target-language training images, and zero approved real evaluation pages.

## Generate a pilot

From the repository root, install the OCR dependencies and verify or fetch the project's pinned QA assets. The helper includes the fonts, their licence files, and other Phase 03 QA assets.

```powershell
uv sync --locked --python 3.12 --group ocr
uv run --locked --group ocr python scripts/fetch_lingua_qa.py
uv run --locked --group ocr python -m lingua_data.ocr generate --mode fixture --count 120 --variants 30 --seed 7187 --output local_data/ocr-pilot
```

Open `contact.png` and inspect representative clean and degraded images. Each output contains `manifest.jsonl`, `report.json`, and an `images/` directory. The manifest includes the original span and NFC label, image hash and dimensions, source locator and hash, seed, geometric and photometric settings, and pinned font and licence evidence. HarfBuzz shapes the text and FreeType rasterizes it. The renderer checks font coverage and missing shaped glyphs and rejects geometry that clips the ink. The pilot uses Noto Sans Lepcha and Noto Serif Tibetan with SIL OFL 1.1 notices, varies point sizes for both, and varies the Tibetan font's weight axis. Degraded samples combine procedural paper texture, lighting, blur, noise, rotation, perspective and JPEG compression. Reproducible image bytes require the same dependency and native library builds.

The generator uses one CPU worker, one raster sample at a time, and a disk-backed SQLite index for review selections. `--max-pixels` caps each raster, including augmentation padding, and defaults to 1,000,000. `--max-mib` caps published output and defaults to 32 MiB. A 128 MiB disk reserve is checked before starting. Choose a fresh output directory on every run.

### Approved native-language text

Use an acquired authentic text asset with item-specific training permission and a verified Phase 02 receipt. Have a reviewer identify real word or single-line spans from the source extractor. Prepare a UTF-8 JSONL inventory with one object per selection containing these fields.

| Field | Meaning |
| --- | --- |
| `locator` | Exact extractor locator, such as `row:1` for JSONL or `page:1/paragraph:1` for PDF. |
| `kind` | `word` or `line`. |
| `start`, `end` | Optional zero-based Python string offsets in the original extracted piece. The end is exclusive and both offsets must be grapheme boundaries. Omit both for the full piece. |
| `original_sha256` | SHA-256 of the selected original UTF-8 bytes, before trimming or NFC. |
| `review_reference` | Reference to the human decision authenticating the language and span. |

```powershell
uv run --locked --group ocr python -m lingua_data.ocr --catalogue local_data/acquisition.json generate --mode approved --asset YOUR_ASSET_ID --language lep --reviews local_data/lep-spans.jsonl --count 120 --variants 3 --output local_data/lep-ocr-pilot
```

Run separately with `--language sip` for a verified Bhutia source. Check the generated count, errors, and sample images before approving the rendering. Use enough distinct spans to reach the requested count and cover the marks, punctuation and source styles under review. All generated rows are pending render review. Keep variants of each source span and related documents grouped when defining splits.

## BhartiOCR audit

Follow the [acquisition guide](DATA_ACQUISITION.md#bhartiocr-and-tibetan-transfer) to obtain gated access and item-specific rights, then download and verify only the pinned `data/lepcha/lep_train_00005.tar` pilot. The gate and the intended inspection, model-training and redistribution rights are separate. Ask the maintainer for the publisher checksum, upstream text provenance, fonts, and permission applicable to the pilot. The repository licence label alone cannot resolve all components. [BhartiOCR dataset card](https://huggingface.co/datasets/broadintelligencelabs/BhartiOCR)

```powershell
uv run --locked --group ocr python -m lingua_data.ocr --catalogue local_data/acquisition.json inspect-bharti --output local_data/bharti-audit
```

The audit streams paired WebP and JSON members from the TAR with no extraction. It checks pairing, format, legibility proxies, language metadata, native script, label structure, logical bounding boxes and canvas dimensions, and writes a contact sheet plus sample and summary reports. Bounding boxes in publisher metadata describe logical layout and can be offset by image augmentation. The publisher reports invalid mark sequences in 38 of 88 distinct Lepcha lines in its own audit. Use a native reader to inspect the acquired samples against their labels and resolve licence eligibility before promotion. [BhartiOCR dataset card](https://huggingface.co/datasets/broadintelligencelabs/BhartiOCR)

OpenPecha Stok is an authentic Tibetan handwriting candidate for script transfer. Its language remains `bod`. Evaluate any transfer separately on real, independently reviewed Bhutia documents. [OpenPecha Stok](https://huggingface.co/datasets/openpecha/stok)

## Annotate real documents

Use an approved authentic PDF or PNG/JPEG/WebP image with a verified receipt and item-specific permission for evaluation. Keep evaluation pages and their annotations in a separate directory from the synthetic outputs.

```powershell
uv run --locked --group ocr python -m lingua_data.ocr --catalogue local_data/acquisition.json prepare-real --asset YOUR_AUTHENTIC_ASSET_ID --language sip --page 1 --evaluation-rights-reference YOUR_RIGHTS_REFERENCE --output local_data/sip-page-1
```

Open `local_data/sip-page-1/annotate.html` in a browser. Draw a box around a word or line, enter its transcription in the native script, click **Add region**, then click **Save annotations**. Save the JSON into the annotation project directory and validate it.

```powershell
uv run --locked --group ocr python -m lingua_data.ocr validate-real --project local_data/sip-page-1 --annotations local_data/sip-page-1/annotations.json --review-reference YOUR_REVIEW_REFERENCE --output local_data/sip-page-1-reviewed
```

The export bundles the page image and checks the image hash, box coordinates, language script, and the original and NFC transcription. It stages the record as `real_test_review` for independent expert review before inclusion in a frozen evaluation split.

## Run on a CPU cloud VM after pilot approval

Use an authorized Linux CPU VM with Python 3.12, uv, and enough disk for the configured output cap and source files. Copy the same checkout, the approved acquisition catalogue, immutable raw file and matching receipt, reviewed span inventory, and successful approved pilot report to private storage. Use the same paths relative to the repository or select a separate dataset root with `--datasets`. Record authorization for processing on the provider and keep tokens, private assets, and reports out of Git.

```bash
uv sync --locked --python 3.12 --no-dev --group ocr
uv run --locked --no-dev --group ocr python scripts/fetch_lingua_qa.py
uv run --locked --no-dev --group ocr python -m lingua_data.ocr \
  --catalogue local_data/acquisition.json generate --mode approved \
  --asset YOUR_ASSET_ID --language lep --reviews local_data/lep-spans.jsonl \
  --count 2000 --variants 10 --seed 7187 --max-mib 512 \
  --pilot-report local_data/lep-ocr-pilot/report.json \
  --visual-review-reference YOUR_RENDERING_APPROVAL_REFERENCE \
  --output local_data/lep-ocr-cloud
```

Above 500 samples, the CLI requires a matching approved-text pilot containing 100–500 generated images and an explicit visual review reference. It verifies the source, review inventory, font pins, pixel cap, seed, and renderer profile against the pilot report. Check a 100–500 sample pilot on the VM first if the native rendering libraries differ.
