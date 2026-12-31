# Phase 10 cloud GPU training

The HP 15s is the local machine for data preparation and CPU smoke tests. Full runs require a verified CUDA device in an authorized Kaggle or Colab notebook. Both providers change accelerator availability and runtime limits. Check the actual allocation and stop if available resources do not meet the experiment budget. The workflow does not provision a GPU, purchase capacity, or upload data on your behalf. [Colab resource limits](https://research.google.com/colaboratory/faq.html?hl=en) · [Kaggle GPU guidance](https://www.kaggle.com/docs/efficient-gpu-usage)

## Select a notebook and configuration

| Task | Notebook | Example config | Compact reference baseline |
| --- | --- | --- | --- |
| OCR | [OCR](../notebooks/ocr.ipynb) | [ocr.json](../infrastructure/cloud/ocr.json) | Image columns and recurrent CTC. Evaluate on authentic OCR pages or regions. |
| ASR | [ASR](../notebooks/asr.ipynb) | [asr.json](../infrastructure/cloud/asr.json) | Log-spectral features and recurrent CTC. |
| MT | [MT](../notebooks/mt.ipynb) | [mt.json](../infrastructure/cloud/mt.json) | Byte-level encoder and decoder. Pick English or Hindi. |
| TTS | [TTS](../notebooks/tts.ipynb) | [tts.json](../infrastructure/cloud/tts.json) | Text-conditioned acoustic features and duration. No waveform output or vocoder. |

Each notebook works in both providers. All training, evaluation, and export switches default to false. The Python modules under [training/cloud](../training/cloud/) implement the run. Configurations can set the language, translation direction, seed, model profile, precision, effective batch, optimizer limits, checkpoint cadence, and input caps. Edit a copy of the example configuration or point `CONFIG` to a separate file. Print the shared JSON Schema with `uv run --locked python -m training.cloud schema`.

These baselines start from random weights and exercise the infrastructure. The proposed XLS-R, ByT5, VITS, and OCR adaptation candidates are tracked separately in the [model registry](MODEL_REGISTRY.md).

## Prepare the cloud dataset on your laptop

1. Complete the [Phase 09 readiness workflow](DATASET_READINESS.md) and obtain written clearance for the specific private destination. Confirm that the release includes real training data and frozen validation and test rows for your task. Confirm source rights, recording consent, and explicit synthesis consent if using TTS.
2. From the project root, create an archive for only the approved provider. Substitute the actual source release, destination and consent or licence reference. If applicable, supply the current `--reviews` and `--community` paths. The command verifies live community consent and withdrawals against the release.

   ```powershell
   uv run --locked --group ocr python -m training.cloud pack-cloud local_data/YOUR_READY_RELEASE `
     --provider kaggle `
     --authorization-reference YOUR_PRIVATE_PROVIDER_APPROVAL `
     --output local_data/approved-cloud.zip
   ```

3. Keep the printed `archive_sha256` and `bundle_sha256` for the notebook settings. Repeat with `--provider colab` and a new destination ZIP if Colab is separately approved. Only the Phase 09 cloud subset is packaged. The notebook checks the provider binding, all file checksums, the frozen evaluation seal, group separation, and the selected task's readiness. If consent changes, rebuild the release and bundle and remove withdrawn copies. A current withdrawal ledger can also be attached as `DENYLIST`.

**Current blocker:** The verified Phase 09 release has zero cloud training rows. The pack command rejected it and produced no archive. The L17 manuscript is pending evaluation annotation and is outside train.

## Kaggle setup

1. Create a **private** notebook from [Kaggle Code](https://www.kaggle.com/code). Use **File → Import Notebook** to import the task's `.ipynb` file from your checkout. Keep the three execution switches off while setting up.
2. In the notebook's **Settings**, choose a GPU under **Accelerator** if one is available within your budget. The later `hardware` command checks the actual GPU, current free memory, driver visibility, PyTorch CUDA build, and a forward and backward CUDA computation. [Kaggle notebook guide](https://www.kaggle.com/docs/notebooks)
3. If Internet is available and permitted, clone the repository in a first code cell. Add the exact revision containing Phase 10. If that revision is still local or Internet is disabled, use the source-only upload instructions below.

   ```python
   import subprocess

   source = "/kaggle/working/himalayan-lingua-ai"
   subprocess.run(
       [
           "git",
           "clone",
           "https://github.com/Dhruv-Bhargava/himalayan-lingua-ai.git",
           source,
       ],
       check=True,
   )
   subprocess.run(
       ["git", "-C", source, "checkout", "--detach", "YOUR_PHASE_10_COMMIT"], check=True
   )
   ```

4. Upload `approved-cloud.zip` as a **private Dataset**. In the notebook use **Add Input** to attach it and copy its exact ZIP path from the input pane into `DATASET_SOURCE`. Enter both hashes and keep `RUN_DIR` under `/kaggle/working`. The input mount is read-only. [Kaggle dataset privacy and uploads](https://www.kaggle.com/docs/datasets)
5. Run setup and data verification. Confirm the reported profile and batch fit the assigned GPU. Only when approved, enable `RUN_TRAINING` and run the execution cell. You can run validation and export separately by enabling their respective switches.
6. Download the model ZIP from the session output files. For recovery, archive the run directory while training is stopped and download that ZIP too. Alternatively, retain the outputs of an authorized private notebook version and download them from its Output page or with `kaggle kernels output OWNER/NOTEBOOK -p OUTPUT_DIR`. A saved run-all version can execute cells again. Check your execution switches before saving. [Kaggle output command](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md)

## Colab setup

1. Open [Colab](https://colab.research.google.com/) and select **File → Upload notebook**. Choose a task notebook. Keep its sharing restricted.
2. Select **Runtime → Change runtime type** and choose a GPU only when one is available within your approved budget. When a GPU is unavailable, use the notebook to inspect setup or run the local fixture commands. [Colab FAQ](https://research.google.com/colaboratory/faq.html?hl=en)
3. Clone using the same code as Kaggle with `source = "/content/himalayan-lingua-ai"`, or upload the source-only ZIP using the instructions below.
4. Upload the approved Colab ZIP using the Files panel, or put it in a private Drive directory authorized for the dataset. For Drive, set `MOUNT_GOOGLE_DRIVE = True`, approve the mount, and set `DATASET_SOURCE` to the exact file path under `/content/drive/MyDrive/`. Paste both hashes. Run setup and verification before enabling the execution switches.
5. For a short run, use a local `RUN_DIR` under `/content` and make a verified checkpoint copy to your approved private Drive or download it at intervals. The runtime filesystem is temporary. Alternatively use a dedicated private Drive path for `RUN_DIR` after checking its write limits.
6. Download the ZIP from the Files panel after export or use `from google.colab import files; files.download(str(ARTIFACT))` in the notebook. Keep checkpoint backups private. [Colab Drive and storage guidance](https://research.google.com/colaboratory/faq.html?hl=en)

### Upload the source without Git cloning

From the checkout on Windows, make a source-only archive. The allowlist below excludes local datasets, consent files, checkpoints and secrets. Use a new archive filename if the destination exists.

```powershell
New-Item -ItemType Directory -Force local_data | Out-Null
Compress-Archive -Path training,lingua_data,infrastructure,notebooks -DestinationPath local_data/hla-cloud-source.zip
```

Upload the source ZIP through Colab's Files panel or as a separate Kaggle input. In a notebook cell before setup extract **your own source archive** to the provider's working directory and use that destination as `PROJECT`.

```python
from pathlib import Path
from shutil import unpack_archive

working = (
    Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path("/content")
)
project = working / "himalayan-lingua-ai"
project.mkdir()
unpack_archive("YOUR_MOUNTED_SOURCE_ZIP_PATH", project)
```

The setup script uses an existing provider CUDA-enabled PyTorch (2.6 or newer) on Python 3.11 or 3.12. It installs pinned small add-ons inside the hosted runtime and leaves the provider's torch installation in place. ASR and TTS require FFmpeg. If Internet is disabled, attach an authorized wheelhouse for that Linux runtime and set `WHEELHOUSE`. The run records resolved package versions and hashes its training code for recovery checks. [PyTorch installation selector](https://pytorch.org/get-started/locally/)

## Optional private download

If the authorized bundle is hosted on an HTTPS service requiring a bearer token, create `HLA_DATA_TOKEN` in Kaggle **Add-ons → Secrets** or the Colab **Secrets** sidebar and grant access in that notebook. Use the repository helper after setup. Keep the token out of notebook source, command arguments, configuration, and output. The helper requires an explicit host and SHA-256 and refuses redirects.

```python
from training.cloud.notebook import download_private

download_private(
    PROVIDER,
    "https://YOUR_APPROVED_HOST/path/approved-cloud.zip",
    "YOUR_APPROVED_HOST",
    Path(DATASET_SOURCE),
    ARCHIVE_SHA256,
    256,
)
```

[Kaggle Secrets](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md) · [Colab Secrets setup](https://guides.library.stanford.edu/api_auth/colab)

## Run, recover, and evaluate

The `auto` model profile chooses tiny, small or base using currently free GPU memory. The runtime probes BF16 where supported, then FP16 or FP32. FP16 uses a gradient scaler. Gradients are normalized over the whole effective batch, including a short final batch. An out-of-memory error during accumulation retries the group with a smaller micro-batch. An error during the optimizer step stops the run so it can resume from a verified checkpoint. If even one example fails, try a smaller model or build a separately verified subset within the configured input bounds. [PyTorch mixed precision](https://docs.pytorch.org/docs/stable/amp.html)

`run.json` binds the configuration, selected profile and precision, dependencies, source code, and bundle and evaluation fingerprints. `events.jsonl` records run progress, loss, micro-batches, time and peak GPU memory. Checkpoints contain model, optimizer, scheduler, scaler, RNG state and progress, with an atomic `latest.json` pointer and a SHA-256. For a portable backup, first stop the run and archive the directory containing `run.json`, `latest.json`, the referenced checkpoint and logs.

```python
from shutil import make_archive

checkpoint_zip = make_archive(str(WORK / "checkpoint-backup"), "zip", root_dir=RUN_DIR)
```

Restore a backup you trust to a writable directory and set `RUN_DIR` to it. Verify the same dataset bundle. Use the same configuration, task, code, precision and dependency versions, set `RUN_TRAINING = True` and `RESUME = True`, then run the execution cell. When resuming under a different GPU, the saved profile must fit and the selected precision must still be supported. Never load checkpoints from an untrusted source. [PyTorch checkpoint loading](https://docs.pytorch.org/docs/stable/generated/torch.load.html)

Evaluate on **validation** while developing. Select **test** once the experiment configuration is fixed. OCR and ASR output CER, WER and grapheme error counts and denominators. MT outputs chrF++ and character-tokenized BLEU with signatures. The TTS reference outputs acoustic and duration errors. MOS and intelligibility require separate human evaluation. Export creates a private ZIP containing SafeTensors weights, model metadata, a model card, checksums, and metrics for the matching checkpoint when available. Keep the checkpoint backup separately to resume training.

## CPU smoke tests on the HP 15s

```powershell
uv sync --locked --python 3.12
uv run --locked python -m training.cloud hardware
foreach ($task in @('ocr', 'asr', 'mt', 'tts')) {
    uv run --locked python -m training.cloud smoke --task $task --output "local_data/phase10-check/$task"
}
uv run --locked pytest -q tests/test_cloud_training.py
```

The four executed local smokes each processed 11 numerical fixture examples in three updates, recovered after the first checkpoint, evaluated four fixture cases, and exported a small fixture model. They verified the shared runtime lifecycle using a standard-library CPU backend. There are no target-language scores, trained target-language models, or measured GPU results from Phase 10.
