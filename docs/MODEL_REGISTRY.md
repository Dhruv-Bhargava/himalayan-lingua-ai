# Model registry

Phase 00 records research candidates. Every candidate is unevaluated on lep and sip and unavailable in the API. Weights remain unacquired.

| Task | Candidate | Licence and promotion requirements |
| --- | --- | --- |
| ASR | XLS-R 300M | The reviewed checkpoint is labelled Apache-2.0. Add native-script CTC vocabularies and verify on held-out speech. [Pinned checkpoint card](https://huggingface.co/facebook/wav2vec2-xls-r-300m/tree/13c621bf60edceade45b15915ef17bfbe73e4979) |
| ASR challengers | MMS, Whisper | Select exact artifacts only after verifying terms, compatibility and meaningful target-language evaluation. [MMS](https://huggingface.co/facebook/mms-1b-all), [Whisper](https://github.com/openai/whisper) |
| MT | ByT5-small, later ByT5-base if justified | Byte-level adaptation candidate. Confirm revision and checkpoint terms before locking and use approved parallel datasets. [ByT5-small](https://huggingface.co/google/byt5-small) |
| TTS | VITS | Verify implementation and checkpoint licences separately and use recordings with explicit voice-synthesis consent. [VITS](https://github.com/jaywalnut310/vits) |
| OCR | PaddleOCR-compatible detection with lightweight CTC or TrOCR | Verify selected assets and font permissions, and measure on frozen real documents. [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR), [TrOCR](https://huggingface.co/microsoft/trocr-base-printed) |

For each selected artifact register task, language and script, version and immutable revision, checksum, weight and code licences, dataset lineage, evaluation manifests, metrics, runtime, limitations and promotion decision.
