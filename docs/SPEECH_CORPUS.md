# Phase 06 speech corpus engineering

The speech builder starts from checksum-verified acquisitions. It validates source approval, declared language, existing acquisition consent evidence, and the current per-recording consent. The default plan contains source leads and no recordings because the local receipts cover text only. It performs no network acquisition and leaves original payloads untouched.

## Run and review locally

```powershell
$env:UV_CACHE_DIR = Join-Path $PWD '.uv-cache'
uv sync --locked --python 3.12 --group speech
uv run --locked --group speech python -m lingua_data.speech build --output local_data/phase06-new
```

Use FFmpeg and FFprobe on PATH. The implementation ran on Windows with FFmpeg/FFprobe 9.1, one processing worker, and no model weights. Tests include actual command-line decoding and encoding, the real WebRTC silence detector, and a deterministic voiced-mask fixture to exercise the review and manifest gates. The fixtures contain engineering signals and no authentic speech. [FFprobe](https://ffmpeg.org/ffprobe.html) · [FFmpeg filters](https://www.ffmpeg.org/ffmpeg-filters.html) · [WebRTC VAD Python interface](https://pypi.org/project/webrtcvad-wheels/)

Copy [the input plan](../configs/speech_inputs.json) to ignored local storage. Add a recording only once its item-level catalogue approval and acquisition receipt are available. Name the exact asset, use opaque recording, speaker and session keys, declare `lep` or `sip` with language evidence, and choose `isolated_word`, `read_speech`, `spontaneous_speech` or `song`. Record consent with purpose flags, a restricted reference, and research and withdrawal status. Record the setting, device class, noise, single-speaker status and a manual quality reference, using unknown values when evidence is unavailable. Do not put names or contact details in plan keys or references.

The builder reads direct WAV, FLAC, OGG, OPUS, MP3, M4A or AAC files. A Parquet entry names a zero-based `parquet_row`, a language column, and an audio column with embedded bytes. An optional transcript column represents the full recording. The builder verifies the Parquet row language and records the row index and an embedded-audio SHA-256. It ignores external audio paths. For direct and Parquet assets, originals stay in the existing acquisition store. Temporary extracted bytes are discarded after processing.

Use `transcripts` with explicit millisecond `start_ms`, `end_ms`, text and evidence for time-aligned data. If a publisher provides an utterance-level row transcript, the candidate spans the complete decoded utterance. The engine validates bounds and speech overlap. It does not generate text or perform linguistic forced alignment. Reviewers should listen at the exact interval, check speaker identity, language, segmentation, content and spelling, and record a review reference.

```powershell
uv run --locked --group speech python -m lingua_data.speech review --queue local_data/phase06-new/review.jsonl --segment-id <id> --reviewer <opaque-id> --evidence <review-reference> --decision approved
uv run --locked --group speech python -m lingua_data.speech build --plan local_data/speech-inputs.json --output local_data/phase06-reviewed
```

Use `--text` for a human correction or `--decision rejected` to reject the transcription. The ledger records review time and keeps earlier decisions. It defaults to ignored `local_data/speech/reviews.jsonl`. Approval binds to the source revision bytes, recording, exact interval, and original proposed text. The queue gives the audio asset and interval for listening, and eligible unlabelled runs also have an audio file for the interval. A stable local key supplies source-scoped speaker and session pseudonyms. Keep the key and the mapping private. A withdrawal blocks subsequent builds. Revoke access to affected earlier exports and handle their removal under the original retention terms.

## Audio and eligibility policy

- FFprobe records codec, sample rate, channels, bit depth and duration. Recordings must be 0.2 seconds to 20 minutes, with up to 8 channels. Parquet reads at most a 64 MiB selected-column row group and accepts up to 32 MiB embedded audio per row. FFmpeg applies a runtime limit and the pipeline checks free disk space before generating derivatives.
- ASR derivatives are 16 kHz mono signed 16-bit PCM WAV. WebRTC VAD uses 30 ms frames, mode 2, merges gaps up to 300 ms, pads 120 ms, and splits unlabelled spans at 15 seconds. VAD is a signal, and needs calibration on actual target-language speech, quiet words, field noise and pauses.
- The quality gate checks near-full-scale original peaks and derived clipping, decoded duration and frame counts, RMS silence and the VAD voiced fraction. Clips above 0.1% near-full-scale samples or 65% low-RMS time, below 25% voiced time, or outside the 0.2–15 second interval are queued. An identical signed PCM clip is detected across recordings by SHA-256. Keep the first eligible clip and audit duplicate provenance. The check does not detect all recompressed or resegmented copies.
- ASR rows require training rights and an approved native-script transcript for that time interval. Unlabelled rows require their own consent, contain no transcript text, and include eligible unreviewed audio and uncovered VAD spans. A long transcript can be queued for resegmentation while its authorized VAD cuts remain unlabelled. Unlabelled processing permission does not grant training rights. Clip duration is media time including allowed silence.
- TTS rows require **explicit synthesis consent** and TTS training permission, a reviewed transcript, and quality-reviewed single-speaker read speech in a quiet setting. Input must be lossless mono at 22.05 kHz or above and at least 16-bit. The derivative uses 24-bit PCM WAV at the original sample rate, without upsampling or applying gain. A 24-bit container does not improve the original signal.
- Isolated words, read and spontaneous speech retain explicit genre labels. Songs are excluded from the speech manifests. Research-only data retain that restriction. Other data are marked `not_cleared` for deployment. No public release or deployment happens in Phase 06.

## Actual outputs

The verified local run at `local_data/phase06-verified` contains `asr.jsonl`, `unlabelled.jsonl`, `tts.jsonl`, `review.jsonl` and `report.json`. For both languages, every manifest contains **0 recordings, 0 usable hours, and 0 speakers**. There are **0 reviewed transcripts**. These metrics exclude publisher-reported inventory, engineering fixtures and unapproved material. The report counts overlapping ASR/TTS media once in the combined unique-audio rollup.

| Source | Missing authorization or material |
| --- | --- |
| Meta Omnilingual ASR, `sip_Tibt` | The public metadata shows transcribed Sikkimese speech. The configured train pilot shard is 316,342,932 bytes. No local audio receipt exists. Confirm that the available consent covers the intended processing and ASR use, then obtain approval for the bulk transfer. Request only the pinned target-language subset. [Dataset card](https://huggingface.co/datasets/facebook/omnilingual-asr-corpus) |
| PhoPhoNO ICULD-0002, 0003, 0007 | Submit the [Audio Request Form](https://forms.gle/FZvb6hd5Nw3KfCH88). Ask for a bounded pilot per collection, exact files, prompt IDs or timestamps, opaque speaker/session grouping and written research and training terms. Keep spoken readings and sung materials apart. Request any further purpose separately. [Archive catalogue](https://phophono.aa-ken.jp/drenjongke.php) |
| Rong Digital Archive | Contact the archive through its partnership route for an authorized per-item Lepcha pronunciation and oral-history export. Request participant-set permissions, native-script transcripts, timing and stable item IDs. The archive describes separate contributor permissions for recordings. [Archive policy](https://www.rongarchive.org/about) |
| Lepcha Oral Epics and SiDHELA | Follow up on item-level Lepcha and Bhutia deposits. Request exact recording IDs, language metadata, community consent, permitted uses, and provenance links. No eligible payload was verified for this run. [Lepcha Oral Epics](https://parthapray.github.io/lepcha-oral-epics-sikkim/) · [SiDHELA](https://www.dspace.cus.ac.in/jspui/handle/1/6541) |
| TTS recruitment | Seek separate synthesis permission from each speaker and documented low-noise, single-speaker read sessions with native-reviewed text. No source provided an authorized TTS-ready recording. |
