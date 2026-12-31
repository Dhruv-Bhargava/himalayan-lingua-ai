# Phase 11 · Existing model benchmarks

## Observed result

Phase 11 verified the Phase 09 release and audited 22 checkpoint, language and direction combinations. Its frozen test split had zero eligible examples for every task. No project quality, latency, memory or throughput value was measured. Engineering tests exercise the scoring and reporting code with isolated fixtures. They do not contribute benchmark results.

| Task | Lepcha | Bhutia |
| --- | --- | --- |
| ASR | 0 recordings, 0 transcribed seconds | 0 recordings, 0 transcribed seconds |
| MT | 0 Lepcha–English and 0 Lepcha–Hindi pairs | 0 Bhutia–English and 0 Bhutia–Hindi pairs |
| TTS | 0 eligible prompts, 0 synthesis-consented seconds | 0 eligible prompts, 0 synthesis-consented seconds |
| OCR | 0 reviewed real examples | 0 reviewed real examples |

The verified local evaluation SHA-256 is `a7bd2bb7edb3f1ca4f12f78c7b5dfcc5060f1643020c421bdf3d99e4ee94b7bf`. The cloud packaging check found zero eligible validation or test rows and wrote no archive. The Lepcha L17 right-hand page is locally staged under `local_data/lepcha-l17/right-page` and awaiting transcription verification by a Lepcha reader. It currently has zero verified annotations. [Manuscript source and photo credit](https://writingsystems.info/articlelib/l/lepcha-manuscript/)

For the first Lepcha OCR holdout, open the staged `annotate.html`, transcribe each legible line in Lepcha Unicode, and save `annotations.json` beside the image. Have a fluent Lepcha reader verify the line boxes, spelling and marks. Preserve the photograph's attribution and recorded crop, register the source and acquisition proof for Phase 09, and obtain the required independent expert review and evaluation attestation before freezing the document as evaluation-only. [OCR annotation guide](OCR_DATASET.md) · [Release review and rights](DATASET_READINESS.md)

The inventory separates `data_status` from checkpoint disposition. It found 13 `UNSUPPORTED`, 6 `NOT_TASK_TRAINED`, 2 `UNVERIFIED_SUPPORT` and 1 `BLOCKED_DATA` configuration. Every listed configuration has `data_status: blocked_empty`. `MEASURED` is reserved for complete evaluation. `INCOMPLETE` preserves timing and failures without publishing partial quality scores.

The one verified target-language checkpoint is Meta's Omnilingual ASR LLM 7B for Bhutia (`sip_Tibt`). The actual preflight exited with `BLOCKED_DATA` before loading weights or initializing CUDA. The Meta Sikkimese source already appears in the model's published data. The runner rejects that source by registry ID and URI marker for the independent benchmark. Use speech from independently documented sources with reviewer-confirmed Bhutia transcripts and rights for evaluation. Source checks cover published, recognized provenance and cannot establish absence from undisclosed training data. [Model](https://huggingface.co/facebook/omniASR-LLM-7B/tree/4b0bada258b398cb7e6c5b3a6ed5448fb914385b) · [Exact publisher results inventory](https://github.com/facebookresearch/omnilingual-asr/blob/81f51e224ce9e74b02cc2a3eaf21b2d91d743455/per_language_results_table_7B_llm_asr.csv)

## Protocol

- Only frozen `validation` and `test` splits are accepted. The default is `test`. Phase 09 binds authentic Gold references, language, source rights, consent and split groups. The runner verifies manifest and media bytes and checks withdrawals. For cloud use, maintain a fresh authoritative withdrawal ledger, even if it is an empty file. Stop using a bundle if consent changes and rebuild a new release instead.
- ASR and OCR report corpus-level CER, whitespace-token WER and extended Unicode grapheme error rate. Metrics preserve meaningful marks, punctuation and case, apply NFC, and collapse whitespace. CER and grapheme counts include normalized spaces. WER uses whitespace boundaries and may be coarse for scripts using non-space delimiters. Recognition-only OCR adapters require a labelled line or word region.
- MT reports SacreBLEU chrF++ and BLEU with the metric signatures. Use a separately frozen `--terms` JSONL with its independently recorded `--terms-sha256`. Each row needs the evaluation `binding`, the `source` phrase, an `accepted_targets` list and a `review_reference`. Missing terminology annotations yield a null accuracy.
- TTS requires synthesis authorization and a blinded listening study. Share only the private `listening/` files and queue with authorized, independent fluent listeners. Hide reference text and model identity. Obtain at least two listeners per clip. Each rating JSONL row contains `clip_id`, `audio_sha256`, a distinct pseudonymous `reviewer`, integer `mos` (1 bad, 2 poor, 3 fair, 4 good, 5 excellent), the listener's `transcription`, and `blinded` set to true. MOS is averaged per clip and then across clips. Intelligibility uses CER, WER and grapheme error rate on listening transcripts. Save results with the command below.
- Inference runs with batch size one. Timing includes per-example media preprocessing and model inference through decoded output, excludes scoring and report writes, and synchronizes CUDA when applicable. Optional `--warmup` performs one untimed pass using a row already in the holdout. Reports include p50/p95, examples per second, ASR or TTS real-time factor where available, sampled process-tree RSS (25 ms interval) and PyTorch allocator peaks on CUDA. RSS sampling can miss brief spikes. Compare runs with the same release, device, task scope and warm-up mode.

## Run locally from PowerShell

```powershell
uv sync --locked --group benchmark
uv run --locked --group benchmark python -m evaluation.baselines audit --release local_data/phase09-verified --output local_data/phase11-audit
uv run --locked --group benchmark python -m evaluation.baselines run --model omnilingual-llm-7b --language sip --device cuda --output local_data/phase11-preflight
```

Every output directory must be fresh. Each run writes `benchmark.json`, `benchmark.csv`, `benchmark.md` and `events.jsonl`. A preview has no inference side effects. For a small, documented target-language checkpoint with eligible data, stage only its SHA-256-pinned files, select `--device cpu`, and add `--weights` and `--execute`. MT also requires `--target eng` or `--target hin`. The current registry has no CPU-eligible target checkpoint. `--noncommercial` must be supplied explicitly for a checkpoint whose publisher requires that scope. Checkpoint-specific permissions are recorded in the registry.

```powershell
uv run --locked --group benchmark python -m evaluation.baselines score-tts --release local_data/phase09-verified --run local_data/tts-run --ratings local_data/blinded-judgments.jsonl --output local_data/tts-scored
```

## Run in Kaggle or Colab

1. Rebuild and verify a Phase 09 release after receiving and reviewing eligible data. Maintain the same independent holdout across comparable runs. Record the authorization for the selected private cloud provider and prepare the latest withdrawal ledger.
2. Package the evaluation-only files and keep the digest receipt outside the archive. Use `kaggle` in place of `colab` for a Kaggle run. Private-use permission must be present on every included record.

   ```powershell
   uv run --locked --group benchmark python -m evaluation.baselines pack-cloud --release local_data/phase09-verified --provider colab --authorization-reference MY-APPROVAL-REFERENCE --denylist local_data/current-withdrawals.jsonl --output local_data/approved-benchmark.zip
   ```

3. Upload the checkout and files to a private Kaggle Dataset or mount approved private storage in Colab. Follow the Phase 10 instructions for cloning and storage. Keep the bundle, ledger and weights out of the source tree. Open the Phase 11 notebook and set `project`, `source`, the printed digests, `denylist`, and `weights` to the mounted paths. [Kaggle and Colab setup](CLOUD_TRAINING_GUIDE.md) · [Benchmark notebook](../notebooks/benchmarks.ipynb)
4. Set the kernel's working directory to the project checkout with `%cd {project}`. Export dependencies using `!uv export --locked --no-default-groups --group benchmark --group community --no-hashes --output-file /tmp/hla-benchmark-requirements.txt`, then use `%pip install -r /tmp/hla-benchmark-requirements.txt`. Keep the provider's PyTorch and CUDA stack. Install FFmpeg for ASR. For Omnilingual, use the pinned upstream source revision `81f51e224ce9e74b02cc2a3eaf21b2d91d743455` and its matching fairseq2, Torch and TorchAudio builds. Verify compatibility before installing, and check that one GPU has native BF16 and at least 18 GiB free. The model snapshot requires roughly 31.2 GB of private storage. For future Transformers adapters, use a compatible Transformers 4.x runtime with safetensors. For Paddle use its isolated PaddleOCR 3.x runtime. [Meta installation instructions](https://github.com/facebookresearch/omnilingual-asr/tree/81f51e224ce9e74b02cc2a3eaf21b2d91d743455#installation) · [fairseq2 installation matrix](https://facebookresearch.github.io/fairseq2/stable/getting_started/index.html)
5. Set `prepare = True` to mount and audit. Read the audit before enabling `run_inference`. Enable it only after approving the compute and staging the exact snapshot from the registry. Neither the notebook nor the CLI fetches model weights. Download the private report and event files through the provider file browser. Retain TTS listening material only within the approved review workflow.

The Phase 11 notebook and adapter were implemented against the published APIs. Cloud inference remains unverified on hardware because the current release cannot supply an eligible bundle.
