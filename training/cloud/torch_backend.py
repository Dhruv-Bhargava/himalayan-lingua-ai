"""PyTorch training, evaluation, portable export, and trusted checkpoint state."""

import itertools
import math
import random

import regex
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from .data import relative_file
from .engine import BatchTooLarge
from .features import (
    BOS,
    EOS,
    acoustic_target,
    decode_bytes,
    image_features,
    tokens,
    waveform_features,
)
from .hardware import MIB
from .models import build_model


def edit_distance(reference, hypothesis):
    previous = list(range(len(hypothesis) + 1))
    for index, item in enumerate(reference, 1):
        current = [index]
        for column, observed in enumerate(hypothesis, 1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[column] + 1,
                    previous[column - 1] + (item != observed),
                )
            )
        previous = current
    return previous[-1]


class TorchBackend:
    suffix = ".pt"

    def __init__(self, config, dataset, name, profile, vocabulary, hardware, precision):
        self.config = config
        self.root, self.device = dataset.root, hardware.device
        self.hardware = hardware.report()
        self.name = name
        self.vocabulary = vocabulary
        self.index = (
            {char: idx for idx, char in enumerate(vocabulary)} if vocabulary else None
        )
        random.seed(config.seed)
        torch.manual_seed(config.seed)
        torch.cuda.manual_seed_all(config.seed)
        torch.set_num_threads(1)
        self.model = build_model(config.task, profile, len(vocabulary or ())).to(
            self.device
        )
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=config.learning_rate)
        self.schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.opt,
            T_max=config.max_updates,
            eta_min=config.learning_rate * 0.1,
        )
        self.set_precision(precision)

    def set_precision(self, precision):
        self.precision = precision
        self.scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")

    def rng_state(self):
        return {
            "python": random.getstate(),
            "cpu": torch.get_rng_state(),
            "gpu": torch.cuda.get_rng_state(self.device),
        }

    def set_rng_state(self, state):
        random.setstate(state["python"])
        torch.set_rng_state(state["cpu"])
        torch.cuda.set_rng_state(state["gpu"], self.device)

    def reset_gradient(self):
        self.model.train()
        self.opt.zero_grad(set_to_none=True)

    def release_memory(self):
        torch.cuda.empty_cache()

    def peak_memory(self):
        return round(torch.cuda.max_memory_allocated(self.device) / MIB, 2)

    def precision_context(self):
        dtypes = {"fp16": torch.float16, "bf16": torch.bfloat16}
        return torch.autocast(
            "cuda", dtype=dtypes.get(self.precision), enabled=self.precision != "fp32"
        )

    def encode(self, value):
        return tokens(value, self.index, self.config.max_text_bytes)

    def tensor_tokens(self, value):
        return torch.tensor(value, dtype=torch.long)

    def load_example(self, row):
        task = self.config.task
        source = self.encode(row["text"])
        if task == "mt":
            return self.tensor_tokens([*source, EOS]), self.tensor_tokens(
                [*self.encode(row["translation"]), EOS]
            )
        if task == "ocr":
            signal = image_features(torch, self.root, row, self.config.max_image_width)
        else:
            signal = waveform_features(
                torch,
                relative_file(self.root, row["media"]["path"]),
                row["duration_ms"],
                self.config.max_audio_seconds,
            )
        if task == "tts":
            return self.tensor_tokens(source), acoustic_target(torch, signal)
        if task == "asr":
            signal = signal[::2]
        required = len(source) + sum(a == b for a, b in itertools.pairwise(source))
        if required > signal.shape[0]:
            raise ValueError(
                "A transcript cannot fit the available CTC frames. Review the label bounds."
            )
        return signal, self.tensor_tokens(source)

    def x_batch(self, values):
        frames = [item.shape[0] for item in values]
        return pad_sequence(values, batch_first=True).to(self.device), frames

    def loss(self, examples):
        task = self.config.task
        source, target = zip(*examples, strict=True)
        source, source_lengths = self.x_batch(source)
        with self.precision_context():
            if task == "mt":
                labels = pad_sequence(target, batch_first=True).to(self.device)
                bos = torch.full_like(labels[:, :1], BOS)
                scores = self.model(
                    source, source_lengths, torch.cat((bos, labels[:, :-1]), dim=1)
                )
            elif task == "tts":
                scores, duration = self.model(source, source_lengths)
            else:
                scores = self.model(source, source_lengths)
        if task == "mt":
            losses = F.cross_entropy(
                scores.float().transpose(1, 2), labels, ignore_index=0, reduction="none"
            )
            return (losses.sum(1) / (labels != 0).sum(1)).sum()
        if task == "tts":
            bands, times = zip(*target, strict=True)
            spectra = torch.stack(bands).to(self.device)
            times = torch.tensor(times, device=self.device)
            spectral = (scores.float() - spectra).abs().mean(dim=(1, 2))
            return (spectral + 0.1 * (duration.float() - times).abs()).sum()
        labels = torch.cat(target).to(self.device)
        sizes = [len(item) for item in target]
        losses = F.ctc_loss(
            scores.float().log_softmax(-1).transpose(0, 1),
            labels,
            source_lengths,
            sizes,
            reduction="none",
        )
        return (losses / torch.tensor(sizes, device=self.device)).sum()

    def accumulate(self, micro, denominator):
        try:
            value = self.loss([self.load_example(row) for row in micro])
            self.scaler.scale(value / denominator).backward()
            return value.detach().item()
        except torch.cuda.OutOfMemoryError as error:
            raise BatchTooLarge() from error

    def apply_gradient(self):
        self.scaler.unscale_(self.opt)
        norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), self.config.grad_clip
        )
        if not self.scaler.is_enabled() and not torch.isfinite(norm).item():
            raise ValueError("Gradients are non-finite")
        before = self.scaler.get_scale()
        self.scaler.step(self.opt)
        self.scaler.update()
        stepped = self.scaler.get_scale() >= before
        if stepped:
            self.schedule.step()
        return stepped

    def checkpoint_reserve(self):
        return 4 * sum(
            param.numel() * param.element_size() for param in self.model.parameters()
        )

    def export(self, path):
        from safetensors.torch import save_file

        save_file(
            {
                name: tensor.detach().cpu().contiguous()
                for name, tensor in self.model.state_dict().items()
            },
            path,
        )

    def save(self, path):
        torch.save(
            {
                "model": self.model.state_dict(),
                "optimizer": self.opt.state_dict(),
                "scheduler": self.schedule.state_dict(),
                "scaler": self.scaler.state_dict(),
                "rng": self.rng_state(),
            },
            path,
        )

    def load(self, path):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(checkpoint["model"])
        self.opt.load_state_dict(checkpoint["optimizer"])
        self.schedule.load_state_dict(checkpoint["scheduler"])
        self.scaler.load_state_dict(checkpoint["scaler"])
        self.set_rng_state(checkpoint["rng"])

    def evaluate(self, stream):
        self.model.eval()
        task = self.config.task
        denominators = dict.fromkeys(("characters", "words", "graphemes"), 0)
        edits = denominators.copy()
        refs, hyps = [], []
        text_bytes = examples = 0
        unknown = 0
        spectral_error = duration_error = 0.0
        with torch.inference_mode():
            for row in stream:
                examples += 1
                source, target = self.load_example(row)
                x, sizes = self.x_batch([source])
                if task == "mt":
                    reference = row["translation"]
                    hypothesis = decode_bytes(
                        self.model.generate(x, sizes, self.config.max_text_bytes + 1)
                    )
                    text_bytes += len(reference.encode("utf-8")) + len(
                        hypothesis.encode("utf-8")
                    )
                    if text_bytes > 32 * MIB or examples > 50000:
                        raise ValueError(
                            "MT benchmark exceeds the exact-metric limits. Use a smaller frozen evaluation subset."
                        )
                    refs.append(reference)
                    hyps.append(hypothesis)
                elif task == "tts":
                    scores, duration = self.model(x, sizes)
                    true, log_frames = target
                    spectral_error += (
                        (scores[0].float().cpu() - true).abs().mean().item()
                    )
                    predicted = math.exp(
                        min(
                            math.log(self.config.max_audio_seconds * 100),
                            duration.item(),
                        )
                    )
                    duration_error += abs(predicted - math.exp(log_frames)) * 10
                    unknown += sum(char not in self.index for char in row["text"])
                else:
                    logits = self.model(x, sizes)[0, : sizes[0]]
                    prediction = logits.argmax(-1).tolist()
                    hypothesis = "".join(
                        self.vocabulary[idx] if idx > 1 else "\ufffd"
                        for idx, _ in itertools.groupby(prediction)
                        if idx
                    )
                    reference = row["text"]
                    unknown += sum(char not in self.index for char in reference)
                    for unit, ref, hyp in (
                        ("characters", reference, hypothesis),
                        ("words", reference.split(), hypothesis.split()),
                        (
                            "graphemes",
                            regex.findall(r"\X", reference),
                            regex.findall(r"\X", hypothesis),
                        ),
                    ):
                        denominators[unit] += len(ref)
                        edits[unit] += edit_distance(ref, hyp)
        if not examples:
            raise ValueError("Selected frozen evaluation split is empty")
        result = {"examples": examples, "unknown_label_characters": unknown}
        if task == "mt":
            from sacrebleu.metrics import BLEU, CHRF

            bleu, chrf = BLEU(tokenize="char", effective_order=True), CHRF(word_order=2)
            return {
                **result,
                "bleu": bleu.corpus_score(hyps, [refs]).score,
                "chrf_plus_plus": chrf.corpus_score(hyps, [refs]).score,
                "bleu_signature": str(bleu.get_signature()),
                "chrf_signature": str(chrf.get_signature()),
            }
        if task == "tts":
            return {
                **result,
                "log_spectrum_mae": spectral_error / examples,
                "duration_mae_ms": duration_error / examples,
            }
        return {
            **result,
            "denominators": denominators,
            "edit_counts": edits,
            **{
                key: edits[unit] / denominators[unit]
                for key, unit in (
                    ("cer", "characters"),
                    ("wer", "words"),
                    ("grapheme_error_rate", "graphemes"),
                )
                if denominators[unit]
            },
        }
