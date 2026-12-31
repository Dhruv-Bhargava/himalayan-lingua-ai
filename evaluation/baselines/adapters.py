"""Local-first inference adapters. Models are loaded only after eligibility checks."""

import os
import shutil
import subprocess
import wave
from dataclasses import dataclass

from training.cloud.data import file_hash, relative_file
from training.cloud.features import load_image


@dataclass
class GeneratedAudio:
    pcm16: bytes
    sample_rate: int

    def save(self, output):
        if (
            not self.pcm16
            or len(self.pcm16) % 2
            or not 8000 <= self.sample_rate <= 96000
        ):
            raise ValueError("Invalid synthesis output")
        with wave.open(str(output), "wb") as stream:
            stream.setparams((1, 2, self.sample_rate, 0, "NONE", "not compressed"))
            stream.writeframes(self.pcm16)
        return len(self.pcm16) / (2 * self.sample_rate)


def verify_weights(candidate, snapshot):
    if not snapshot or not snapshot.is_dir() or not candidate.weights:
        raise ValueError("No locally staged, checksum-pinned checkpoint")
    for name, pin in candidate.weights.items():
        path = relative_file(snapshot, name)
        if path.stat().st_size != pin.bytes or file_hash(path) != pin.sha256:
            raise ValueError(
                "A staged checkpoint file failed the publisher's hash or byte count"
            )
    # Native Transformers/Paddle loaders may consume additional files implicitly.
    if candidate.engine != "omnilingual":
        actual = {
            file.relative_to(snapshot).as_posix()
            for file in snapshot.rglob("*")
            if file.is_file()
        }
        if actual != set(candidate.weights):
            raise ValueError("The local snapshot contains unpinned files")


def audio16(path, maximum):
    decoder = shutil.which("ffmpeg")
    if not decoder:
        raise ValueError("FFmpeg is required")
    command = [
        decoder,
        "-v",
        "error",
        "-nostdin",
        "-xerror",
        "-threads",
        "1",
        "-protocol_whitelist",
        "file,pipe",
        "-i",
        str(path),
        "-map",
        "0:a:0",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-t",
        str(maximum + 0.05),
        "-f",
        "s16le",
        "pipe:1",
    ]
    try:
        result = subprocess.run(command, capture_output=True, check=True, timeout=35)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        raise ValueError("Audio decoding failed") from error
    if not 0 < len(result.stdout) <= maximum * 32000:
        raise ValueError("Audio is empty or exceeds model context")
    return result.stdout


class TorchRuntime:
    def __init__(self, device, seed):
        import torch

        self.torch, self.device = torch, device
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        if device == "cuda":
            if not torch.cuda.is_available():
                raise ValueError("CUDA is unavailable")
            capability = torch.cuda.get_device_properties(0)
            self.hardware = {
                "device": device,
                "name": capability.name,
                "cuda": torch.version.cuda,
                "torch": str(torch.__version__),
                "total_vram_bytes": capability.total_memory,
            }
            torch.cuda.reset_peak_memory_stats()
        else:
            self.hardware = {"device": device, "torch": str(torch.__version__)}

    def sync(self):
        if self.device == "cuda":
            self.torch.cuda.synchronize()

    def gpu_memory(self):
        if self.device == "cuda":
            return {
                "torch_peak_allocated_bytes": self.torch.cuda.max_memory_allocated(),
                "torch_peak_reserved_bytes": self.torch.cuda.max_memory_reserved(),
            }
        return None


class HFInference(TorchRuntime):
    def __init__(self, candidate, snapshot, language, target, device, seed):
        import transformers as hf

        super().__init__(device, seed)
        self.candidate, self.language, self.target = candidate, language, target
        engine = candidate.engine
        table = {
            "ctc": ("AutoModelForCTC", "AutoProcessor"),
            "mms": ("Wav2Vec2ForCTC", "AutoProcessor"),
            "whisper": ("WhisperForConditionalGeneration", "AutoProcessor"),
            "seq2seq": ("AutoModelForSeq2SeqLM", "AutoTokenizer"),
            "nllb": ("AutoModelForSeq2SeqLM", "AutoTokenizer"),
            "vits": ("VitsModel", "AutoTokenizer"),
            "trocr": ("VisionEncoderDecoderModel", "TrOCRProcessor"),
        }
        model_name, processor_name = table[engine]
        self.processor = getattr(hf, processor_name).from_pretrained(
            snapshot,
            local_files_only=True,
            trust_remote_code=False,
        )
        self.model, loading = getattr(hf, model_name).from_pretrained(
            snapshot,
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            output_loading_info=True,
        )
        if (
            loading.get("missing_keys")
            or loading.get("mismatched_keys")
            or loading.get("error_msgs")
        ):
            raise ValueError(
                "The pinned weights did not initialize every requested model parameter"
            )
        code = candidate.language_codes.get(language, language)
        if engine == "mms":
            self.processor.tokenizer.set_target_lang(code)
            self.model.load_adapter(code, local_files_only=True, use_safetensors=True)
        self.model.eval().to(device)

    def infer(self, row, root):
        with self.torch.inference_mode():
            return self.predict(row, root)

    def predict(self, row, root):
        engine = self.candidate.engine
        if self.candidate.task == "asr":
            limit = 30 if engine == "whisper" else 40
            signal = audio16(relative_file(root, row["media"]["path"]), limit)
            waveform = (
                self.torch.frombuffer(bytearray(signal), dtype=self.torch.int16)
                .float()
                .numpy()
                / 32768
            )
            inputs = self.processor(
                waveform, sampling_rate=16000, return_tensors="pt"
            ).to(self.device)
            if engine == "whisper":
                code = self.candidate.language_codes.get(self.language, self.language)
                predicted = self.model.generate(
                    **inputs, language=code, task="transcribe", do_sample=False
                )
            else:
                predicted = self.model(**inputs).logits.argmax(-1)
            return self.processor.batch_decode(predicted, skip_special_tokens=True)[0]
        if engine == "trocr":
            if not row.get("region") and row.get("unit") not in {"word", "line"}:
                raise ValueError(
                    "TrOCR recognition requires a labelled line or word region"
                )
            image = load_image(relative_file(root, row["media"]["path"]), row).convert(
                "RGB"
            )
            inputs = self.processor(images=image, return_tensors="pt").to(self.device)
            return self.processor.batch_decode(
                self.model.generate(**inputs, max_new_tokens=256, do_sample=False),
                skip_special_tokens=True,
            )[0]
        filtered = row["text"]
        options = {}
        if engine == "nllb":
            source = self.candidate.language_codes[self.language]
            target = self.candidate.target_codes[self.target]
            vocabulary = self.processor.get_vocab()
            if source not in vocabulary or target not in vocabulary:
                raise ValueError(
                    "Exact language tags were not found in the checkpoint tokenizer"
                )
            self.processor.src_lang = source
            options["forced_bos_token_id"] = vocabulary[target]
        inputs = self.processor(filtered, return_tensors="pt", truncation=False).to(
            self.device
        )
        if inputs["input_ids"].shape[-1] > 1024:
            raise ValueError("Text exceeds the benchmark's bounded token budget")
        if engine == "vits":
            waveform = self.model(**inputs).waveform.float().reshape(-1).cpu()
            rate = int(self.model.config.sampling_rate)
            if (
                not self.torch.isfinite(waveform).all().item()
                or waveform.numel() > rate * 120
            ):
                raise ValueError("Invalid or unbounded synthesized clip")
            pcm = (waveform.clamp(-1, 1) * 32767).to(self.torch.int16).numpy().tobytes()
            return GeneratedAudio(pcm, rate)
        result = self.model.generate(
            **inputs, max_new_tokens=256, do_sample=False, **options
        )
        return self.processor.batch_decode(result, skip_special_tokens=True)[0]


class PaddleRecognition:
    hardware = None

    def __init__(self, candidate, snapshot, device):
        from paddleocr import TextRecognition

        self.model = TextRecognition(
            model_name=candidate.checkpoint.split("/")[-1],
            model_dir=str(snapshot),
            device=device,
        )
        self.hardware = {"device": device, "backend": "PaddleOCR"}

    def infer(self, row, root):
        import numpy as np

        if not row.get("region") and row.get("unit") not in {"word", "line"}:
            raise ValueError(
                "Paddle recognition requires a labelled line or word region"
            )
        image = load_image(relative_file(root, row["media"]["path"]), row)
        result = next(
            iter(
                self.model.predict(
                    np.asarray(image.convert("RGB"))[:, :, ::-1].copy(), batch_size=1
                )
            )
        )
        return result["rec_text"]

    def sync(self):
        # The recognition API returns decoded host results.
        return None

    def gpu_memory(self):
        # Do not attribute PyTorch allocator stats to a different framework.
        return None


class Omnilingual(TorchRuntime):
    def __init__(self, candidate, snapshot, language, device, seed, work):
        super().__init__(device, seed)
        torch = self.torch
        if device != "cuda" or not torch.cuda.is_bf16_supported(
            including_emulation=False
        ):
            raise ValueError(
                "The pinned 7B runner requires CUDA with native BF16 support"
            )
        free, _ = torch.cuda.mem_get_info()
        if free < 18 * 1024**3:
            raise ValueError(
                "The pinned BF16 7B runner requires at least 18 GiB currently free on one GPU"
            )
        # Use unique local cards derived from Meta's v1 package cards. No first-run
        # upstream weight fetching and no reuse of a shared mutable asset cache.
        weights = relative_file(snapshot, "omniASR-LLM-7B.pt").resolve().as_uri()
        tokenizer_file = relative_file(snapshot, "omniASR_tokenizer_v7.model")
        tokenizer = tokenizer_file.resolve().as_uri()
        card = (
            "name: hla_eval_omni_tokenizer\n"
            "tokenizer_family: char_tokenizer\n"
            f'tokenizer: "{tokenizer}"\n'
            "---\nname: hla_eval_omni_7b\n"
            "model_family: wav2vec2_llama\nmodel_arch: 7b_v1_variant7\n"
            f'checkpoint: "{weights}"\n'
            "tokenizer_ref: hla_eval_omni_tokenizer\n"
        )
        assets = work / "fairseq-assets"
        assets.mkdir()
        (assets / "benchmark.yaml").write_text(card, encoding="utf-8")
        previous = os.environ.get("FAIRSEQ2_USER_ASSET_DIR")
        os.environ["FAIRSEQ2_USER_ASSET_DIR"] = str(assets.resolve())
        try:
            from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline
            from omnilingual_asr.models.wav2vec2_llama.lang_ids import supported_langs
            from sentencepiece import SentencePieceProcessor

            self.language = candidate.language_codes[language]
            if self.language not in supported_langs:
                raise ValueError(
                    "Exact language conditioning is unavailable in the installed runtime"
                )
            self.inventory = SentencePieceProcessor(model_file=str(tokenizer_file))
            self.pipeline = ASRInferencePipeline(
                model_card="hla_eval_omni_7b", device=device, dtype=torch.bfloat16
            )
        finally:
            if previous is None:
                os.environ.pop("FAIRSEQ2_USER_ASSET_DIR", None)
            else:
                os.environ["FAIRSEQ2_USER_ASSET_DIR"] = previous
        self.hardware["precision"] = "bf16"

    def characters(self, text):
        values = [char for char in text if not char.isspace()]
        return len(values), sum(
            self.inventory.piece_to_id(char) == self.inventory.unk_id()
            for char in values
        )

    def infer(self, row, root):
        import numpy as np

        signal = audio16(relative_file(root, row["media"]["path"]), 39)
        duration = row.get("duration_ms")
        if duration and abs(len(signal) / 32 - duration) > 60:
            raise ValueError(
                "Decoded recording length differs from the frozen reference"
            )
        audio = np.frombuffer(signal, dtype="<i2").astype(np.float32) / 32768
        return self.pipeline.transcribe(
            [{"waveform": audio, "sample_rate": 16000}],
            lang=[self.language],
            batch_size=1,
        )[0]


def create_adapter(candidate, snapshot, language, target, device, seed, work):
    if candidate.engine == "omnilingual":
        return Omnilingual(candidate, snapshot, language, device, seed, work)
    if candidate.engine == "paddle":
        return PaddleRecognition(candidate, snapshot, device)
    return HFInference(candidate, snapshot, language, target, device, seed)
