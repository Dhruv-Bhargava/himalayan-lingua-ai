# Data acquisition plan

Phase 01 ends with public metadata, a source registry and a discovery CLI. The workspace still starts with zero local datasets. The steps below describe what is available to queue after approval.

## First acquisition queue

| Order | Source | Required action |
| --- | --- | --- |
| 1 | Meta `sip_Tibt` ASR subset | No account required. Approve a bounded pilot. Use the viewer or agree to the smallest complete Parquet, `train-00001-of-00002.parquet` (316,342,932 bytes), only if needed. Keep upstream dev/test untouched during training and ask a Bhutia reviewer to check speech, transcript and dialect. Use a fresh project holdout to measure the released model fairly. [Pinned manifest](https://huggingface.co/api/datasets/facebook/omnilingual-asr-corpus/tree/8648ba8946377697b427ae952076e49fc0e5e44d/data/sip_Tibt) |
| 2 | ICU Drenjongke corpus | No account required. Approve the two files (154,505 bytes total). Before training or redistribution, ask the maintainers whether the repository GPL-3.0 licence covers all embedded phrase-book and other third-party text and whether the proposed model release is within scope. [Pinned release](https://github.com/ICULingLab/drenjongke/tree/6e722f2f7c673bee48aa980540b1c151ddfe5727) |
| 3 | Lepcha dictionary and comparative lexicons | No account required. Confirm applicable rights for the exact 1898 scan, then approve a small selection of pages and the ASJP single-language export. Ask a Lepcha reviewer to check forms, readings and scan transcription. ASJP also has a Sikkimese export. [Dictionary](https://archive.org/details/cu31924023194198) · [Lepcha wordlist](https://asjp.clld.org/languages/LEPCHA) · [Sikkimese wordlist](https://asjp.clld.org/languages/SIKKIMESE) |
| 4 | BhartiOCR Lepcha | Sign in to your Hugging Face account, request access from the dataset page, and ask the maintainer to confirm Lepcha text, font, image and label rights, including derivative weights. Request one authorized shard or smaller sample. Keep the read token in your local credential store. [Access page](https://huggingface.co/datasets/broadintelligencelabs/BhartiOCR) |
| 5 | PhoPhoNO, IPR and education sources | Submit the archive form for ICULD-0002 and 0003, requesting a small original-audio and prompt sample, grouping metadata, and written ML rights. Contact Sikkim IPR for exact matching English, Lepcha and Bhutia issues and permission to use selected pages. Ask the Department of Education or SCERT for authorized lesson masters and scripts. [ICU form](https://forms.gle/FZvb6hd5Nw3KfCH88) · [IPR](https://ipr.sikkim.gov.in/) · [Education Department](https://www.education.sikkim.gov.in/) |
| 6 | Lepcha speech and BHASHINI | Ask Rong Digital Archive for consented spoken clips and transcripts. Ask the hackathon organizers for team-accessible data, exact licence terms and authorized provider access. Use ULCA registration only when you need authenticated pipeline discovery. [Rong Digital Archive](https://www.rongarchive.org/) · [Hackathon](https://bhashini.gov.in/sahyogi/hackathon/lepcha-bhutia-ai-innovation-programme) · [ULCA onboarding](https://bhashini-developer-portal.bhashini.co.in/docs/api/pre-requisites-and-onboarding) |

For written approvals, name the files and intended purposes separately, including local processing, cloud storage, benchmark publication, training, derivative weights, redistribution, and voice synthesis if relevant. Request any usage constraints, expiry, required attribution, speaker-consent scope and withdrawal contact. Store the written evidence privately.

For translation, contact the corresponding authors of the Mythbusters database for an authorized Lepcha, Drenjongke and English export with shared prompt IDs. Ask for translation-specific terms and any implications of the underlying noncommercial licence. The published database host did not resolve during discovery. [Paper and author information](https://aclanthology.org/2022.lrec-1.326/)

Use one download at a time once approved. Record the immutable revision or item ID, exact file, rights evidence, retrieval date, approved byte budget, and local SHA-256. Keep source files out of Git. Preserve upstream splits and group by speaker, session, document, and sentence family. Keep synthetic OCR separate from the real benchmark and review historically different orthographies with speakers. Lower-priority transfer data benefits from a target-only baseline first.

## Refresh discovery

From the repository root on Windows PowerShell:

```powershell
$env:UV_CACHE_DIR = Join-Path $PWD '.uv-cache'
uv sync --locked --python 3.12
uv run --locked python -m lingua_data.discovery check
uv run --locked python -m lingua_data.discovery list --language sip
uv run --locked python -m lingua_data.discovery search --provider github --query Drenjongke --limit 5
uv run --locked python -m lingua_data.discovery search --provider hf-datasets --query omnilingual-asr-corpus --limit 3
uv run --locked python -m lingua_data.discovery export
```

`check`, `list`, and `export` work offline. `search` queries public Hugging Face and GitHub JSON metadata, marks results as unverified leads, and reports per-query failures. Keyword matches need human review before entry in the registry. Direct internet access worked for these public API providers. Where a managed network blocks them, ask its administrator to allow outbound HTTPS to `huggingface.co` and `api.github.com`, or run the same search on a local network where access is authorized. Treat OLAC and ELAR access errors separately and use their normal browser or support channels.
