# Phase 12 · Lepcha and Bhutia OCR

## Observed results

| Language | Approved synthetic training lines | Real fine-tuning lines | Frozen real test lines | Target-model status |
| --- | ---: | ---: | ---: | --- |
| Lepcha (`lep`) | 0 | 0 | 0 | `BLOCKED_DATA` |
| Bhutia (`sip`) | 0 | 0 | 0 | `BLOCKED_DATA` |

The verified Phase 09 evaluation SHA-256 is `a7bd2bb7edb3f1ca4f12f78c7b5dfcc5060f1643020c421bdf3d99e4ee94b7bf`. The audit writes separate synthetic and real report rows for both languages. All quality metrics are empty because there are zero eligible references. The Phase 07 BhartiOCR pilot report still says the asset or source is unapproved. The 120 engineering images and the pending L17 page are outside the training set. No target-language checkpoint was trained or exported, and no hosted GPU job was launched.

Separate from target training, the CPU CTC engineering check fit one generated geometric image labelled with the digit `1` in 41 optimizer steps. A second isolated fixture exercised an interrupted optimizer run, recovery, checkpoint export and report generation. These checks establish that the CPU training paths execute. They provide no OCR accuracy estimate for either language.

## Data and split protocol

- Generate eligible synthetic words and lines with native-speaker-reviewed text, source rights, a pinned OFL font and render review. Phase 12 accepts the Phase 09 cloud training partition and reserves entire groups for internal synthetic validation and test. It requires at least two independent groups for training and validation, and at least three to reserve a synthetic test group. This allocation has its own fingerprint.
- Real fine-tuning starts with a completed synthetic checkpoint for the same language and architecture. Supply authentic training-licensed line crops and an independent real validation partition. Phase 09 owns the document and related-content grouping. Phase 12 compares the new holdout with the earlier checkpoint's recorded lineage before any fine-tuning. Whole pages without line regions are counted separately. Keep source documents used for evaluation out of training and synthetic generation.
- Real test scores use frozen, expert-validated line regions from authentic documents and explicit evaluation permission. The OCR metrics use Phase 11's Unicode NFC, collapsed whitespace and original case, marks and punctuation. Reported CER and grapheme error rate are corpus totals. The report also includes coverage, WER and runtime measurements. Both architectures use the same recognition scope and reference policy. Detector quality and reading order require separate page-level ground truth.
- Bhutia requires language attestation because Tibetan script alone covers multiple languages. Phase 12 trains a separate vocabulary or model per target. Related-language transfer material is outside this training recipe.

The fastest next step for Lepcha evaluation is to open `local_data/lepcha-l17/right-page/annotate.html`, draw line boxes, enter the visible Lepcha Unicode and save `annotations.json`. Ask a fluent Lepcha reader to verify every evaluated label against the image. Retain the source and crop credit, register the original receipt and evaluation rights, and complete the independent expert review and release workflow. Keep L17 evaluation-only. For the initial model runs, supply rights-cleared text from independent source groups for both languages. [OCR annotation and synthetic generation](OCR_DATASET.md) · [Phase 09 release procedures](DATASET_READINESS.md) · [L17 source and copyright credit](https://writingsystems.info/articlelib/l/lepcha-manuscript/)

## Audit and prepare a private bundle

```powershell
uv run --locked python -m training.ocr audit --release local_data/phase09-verified --output local_data/phase12-audit
uv run --locked python -m training.cloud pack-cloud local_data/YOUR_READY_RELEASE `
  --provider colab --authorization-reference YOUR_PRIVATE_PROVIDER_APPROVAL `
  --reviews local_data/current-withdrawals.jsonl --output local_data/ocr12-colab.zip
```

Use `kaggle` and a separate archive for Kaggle. Keep the archive and bundle SHA-256 receipts outside the ZIP. For a verified release with no withdrawals, pass a current empty JSONL ledger. Rebuild and withdraw obsolete copies if rights or consent change. This phase does not download corpora, detector or recognizer weights automatically.

## Run in Kaggle or Colab

1. Follow the Phase 10 private setup to mount the repository, training ZIP and withdrawal ledger. Import `notebooks/ocr_training.ipynb`. Choose a provider CUDA runtime that you are authorized to use. No GPU type or quota is assumed. [Provider setup](CLOUD_TRAINING_GUIDE.md) · [OCR notebook](../notebooks/ocr_training.ipynb)
2. Use Python 3.11 or 3.12 and the provider's CUDA-enabled PyTorch 2.6 or later. From the notebook checkout, install the project packages and the pinned artifact writer.

   ```python
   %cd {project}
   !uv export --locked --no-default-groups --group benchmark --group community --no-hashes --output-file /tmp/hla-ocr12.txt
   %pip install -r /tmp/hla-ocr12.txt safetensors==0.6.2
   ```

3. Set source, path, ledger and digest variables before enabling `prepare`. The supplied configs select small CTC capacity for Lepcha or Bhutia. The trainer evaluates validation CER for early stopping, limits per-step memory with micro-batches and gradient accumulation, and probes mixed precision. CTC recurrence and log-loss computation use FP32. FP16 uses gradient scaling. Run `run_overfit` to verify that a fresh model can repeat up to two approved synthetic lines. This produces only an engineering receipt. If the GPU runs out of memory, start a new run with a smaller micro-batch or a smaller model.
4. Set `run_training = True` for the synthetic stage. Save the private run output. To recover, keep `run.json`, `latest.json`, the checkpoint and best weights it names, and the events file. Remount the same approved bundle, restore the files to writable storage, keep the configuration and runtime compatible, and enable `resume`. The checkpoint verifies configuration, source hashes, code and software identity before loading optimizer and random state. The run records the seed and environment. CUDA CTC kernels can still introduce numerical differences.
5. For fine-tuning, copy the config, set `stage` to `real`, and set `optional_args = ["--parent", "/private/synthetic-run", "--parent-sha256", "MODEL_JSON_SHA256"]`. Use a fresh output directory and the synthetic run's independently stored model receipt. The trainer will check permissions, splits and parent lineage again. It adds CTC symbols from the real training labels only. Train and evaluate each language separately.
6. After completion, retrieve the private safetensors, `model.json` and its digest, `lineage.json`, `MODEL_CARD.md`, and the benchmark JSON, CSV and Markdown. Training status is written after checkpoint selection and reporting. Use `evaluate` to score a completed synthetic or fine-tuned model against a newly approved independent test bundle without training. It accepts the scoped Phase 11 evaluation bundle or the Phase 10 training bundle. Run `python -m training.ocr evaluate --help` for arguments.

## TrOCR challenger

Phase 11 verified exact byte-level round trips for the published TrOCR tokenizer on engineering fixtures. The candidate conversion's checkpoint licence is still unverified. Before running the challenger, record explicit adaptation rights for the exact snapshot and stage local safetensors and processor files. Use a separate runtime with the documented Transformers 4.x TrOCR API and enough compute. The code checks actual train and validation label round trips and the sequence length budget. It freezes the visual encoder and adapts the decoder with the same Phase 12 data and metrics. A tokenizer round trip is an encoding check. The challenger remains unmeasured. [Phase 11 model registry](MODEL_REGISTRY.md) · [TrOCR model API](https://huggingface.co/docs/transformers/model_doc/trocr)

Set `architecture` to `trocr` in a copy of the config and pass `--snapshot`, `--approval` and `--approval-sha256` via `optional_args`. The independently hashed JSON approval must include `purpose` (`trocr-adaptation`), `model`, `revision`, `licence`, `rights_reference` and `files`. Every file entry declares `path` relative to the snapshot, `bytes` and `sha256`. Keep the declaration outside the snapshot. The loader verifies all bytes, requires safetensors and uses local files only.

## Inference and page layout

```powershell
python -m training.ocr infer --model-dir local_data/approved-ctc-run --model-sha256 MODEL_JSON_SHA256 --image local_data/one-line.png
python -m training.ocr infer --model-dir local_data/approved-ctc-run --model-sha256 MODEL_JSON_SHA256 --image local_data/page.png --page --detector local_data/private-paddle-detector --detector-approval local_data/detector-approval.json --detector-sha256 DETECTOR_APPROVAL_SHA256
```

Run these commands with PyTorch and safetensors available. Page mode optionally takes a 1-based `--page-number` for PDFs. It deskews via horizontal ink projection and recognizes PaddleOCR-compatible quadrilateral crops. Use `--columns` for ordered horizontal column boundaries in deskewed pixels and `--right-to-left` only when the document layout requires it. The default is top-to-bottom within a single column and left-to-right for items on the same row. Complex layouts and detector box joins need review. PaddleOCR 3.x can supply polygons from an approved local detection snapshot with the same receipt schema and purpose `paddle-text-detection`. Alternatively pass `--detections` with `dt_polys` and `dt_scores` measured on the same deskewed image. [PaddleOCR text detection API](https://www.paddleocr.ai/v3.6.0/en/version3.x/module_usage/text_detection.html)

Inference returns the raw text and an uncalibrated confidence estimate from model token scores. Optionally supply a private `--lexicon` with an independently recorded `--lexicon-sha256`. Each JSONL entry needs a single `term`, target `language`, `status` set to `expert_validated`, `review_reference` and `licence_reference`. At low confidence the adapter suggests a unique one-grapheme edit from that lexicon. It keeps punctuation, ambiguity and the raw result available for review. Published recognition scores use the raw output.
