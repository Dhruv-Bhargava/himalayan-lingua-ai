# Project specification

Himalayan Lingua AI targets Lepcha (lep, Lepc) and Bhutia/Sikkimese/Drenjongke (sip, Tibt). English and later Hindi support translation and access. Tibetan, Dzongkha and Nepali are transfer candidates subject to evidence and explicit labelling.

| Module | Planned deliverable |
| --- | --- |
| A LinguaData Engine | Discover Hub, archive, government, academic, dictionary and community sources. Register rights and revisions, acquire eligible files incrementally, verify checksums, extract PDFs and structured data, normalize, deduplicate, validate, annotate and export versioned data with provenance. |
| B Linguistic processing | Reusable Unicode normalization, grapheme segmentation, script identification, statistics, vocabulary and lexicon tooling, transliteration interface and expert-reviewed configurable rules. |
| C ASR | XLS-R 300M with native-script CTC vocabulary, feasible and verified MMS/Whisper comparisons, train-only augmentation, optional LM decoding and confidence calibration. |
| D Translation | ByT5-small first, with a larger model contingent on evidence and GPU budget. Train on validated pairs and assess translation memory and expert glossary integration. Begin with English and expand to target-to-target and Hindi as eligible parallel data permits. |
| E TTS | VITS candidate using explicitly consented audio, reviewed pronunciation and validated grapheme or phoneme inputs. |
| F OCR | PaddleOCR-compatible detection and lightweight CTC or adapted TrOCR recognition. Render eligible native-script text with verified font shaping, and evaluate on real held-out documents. |
| G Community | Audio, transcription, translation, OCR correction and pronunciation tasks, with consent, review, audit and withdrawal. |
| H Active learning | Rank uncertain results using calibrated confidence, approve corrections before promotion, and tie regression reports to dataset and model versions. |
| I API gateway | Standard ASR, MT, TTS and OCR contracts with optional local and remote adapters and explicit unavailable states. |
| J Himalayan Sahayak | Mobile-responsive voice and text translation, speech recognition and playback, OCR, dictionary learning, contributions and measured benchmark displays. |
| K BHASHINI | Server-side adapter from official specifications, enabled only after credential and task/language capability checks. |

Export separate monolingual corpora by language, parallel pairs, ASR pairs, unlabelled speech, consented TTS speech, OCR pairs, pronunciation lexicons and frozen benchmarks. Record the data type and quality tier independently. The starting corpus is empty. Investigate online leads first and use governed community collection for evidenced gaps.

The initial research URL audit and its access evidence are recorded in [Phase 01 source verification](../research/SOURCE_VERIFICATION.md#initial-url-audit).

## Evaluation contract

Freeze test datasets before training. Group correlated records by speaker, session, document and sentence family, including linked synthetic and augmented derivatives. Run baselines and adapted models on identical frozen examples and publish settings, split identifiers, coverage, metric denominators and observed failures. Tune on training and validation splits.

| Task | Metrics |
| --- | --- |
| ASR | CER, WER, grapheme error rate |
| MT | chrF++, BLEU, terminology accuracy, human adequacy and fluency |
| TTS | MOS, pronunciation accuracy, intelligibility and latency |
| OCR | CER, WER, grapheme error rate and real-document accuracy |

Include latency, throughput, memory and failure rates with hardware and batch conditions. Record Unicode normalization and tokenization, and use human assessment with native speakers and language experts. Report scores only after actual evaluation.
