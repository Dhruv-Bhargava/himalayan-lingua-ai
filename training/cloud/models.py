"""Compact reference models for exercising the infrastructure on approved data."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from .features import ACOUSTIC_STEPS, AUDIO_BINS, OCR_HEIGHT


def encode(gru, x, lengths):
    packed = pack_padded_sequence(
        x.float(), lengths, batch_first=True, enforce_sorted=False
    )
    result, state = gru(packed)
    return pad_packed_sequence(result, batch_first=True)[0], state


class Recognition(nn.Module):
    def __init__(self, channels, classes, width, layers):
        super().__init__()
        self.features = nn.Linear(channels, width)
        self.recurrent = nn.GRU(
            width, width, layers, batch_first=True, bidirectional=True
        )
        self.output = nn.Linear(2 * width, classes)

    def forward(self, x, lengths):
        features = F.gelu(self.features(x))
        frames, _ = encode(self.recurrent, features, lengths)
        return self.output(frames)


class Translation(nn.Module):
    def __init__(self, width, layers):
        super().__init__()
        self.embedding = nn.Embedding(259, width, padding_idx=0)
        self.encoder = nn.GRU(width, width, layers, batch_first=True)
        self.decoder = nn.GRU(width, width, layers, batch_first=True)
        self.output = nn.Linear(width, 259)

    def source(self, x, lengths):
        _, state = encode(self.encoder, self.embedding(x), lengths)
        return state

    def forward(self, x, lengths, shifted):
        state = self.source(x, lengths)
        decoded, _ = self.decoder(self.embedding(shifted), state)
        return self.output(decoded)

    def generate(self, x, lengths, cap):
        state = self.source(x, lengths)
        previous = torch.ones((1, 1), dtype=torch.long, device=x.device)
        output = []
        for _ in range(cap):
            step, state = self.decoder(self.embedding(previous), state)
            previous = self.output(step).argmax(-1)
            value = previous.item()
            if value == 2:
                break
            output.append(value)
        return output


class Acoustics(nn.Module):
    """Predict log spectra and duration. Vocoding is outside this baseline."""

    def __init__(self, classes, width, layers):
        super().__init__()
        self.embedding = nn.Embedding(classes, width, padding_idx=0)
        self.encoder = nn.GRU(
            width, width, layers, batch_first=True, bidirectional=True
        )
        self.frames = nn.Linear(2 * width, AUDIO_BINS)
        self.duration = nn.Linear(2 * width, 1)

    def forward(self, x, lengths):
        encoded, _ = encode(self.encoder, self.embedding(x), lengths)
        resampled = torch.stack(
            [
                F.interpolate(
                    encoded[index, :length].transpose(0, 1)[None],
                    size=ACOUSTIC_STEPS,
                    mode="linear",
                    align_corners=False,
                )[0].transpose(0, 1)
                for index, length in enumerate(lengths)
            ]
        )
        return self.frames(resampled), self.duration(resampled.mean(dim=1)).squeeze(-1)


def build_model(task, profile, classes):
    if task == "mt":
        return Translation(profile.width, profile.layers)
    if task == "tts":
        return Acoustics(classes, profile.width, profile.layers)
    channels = OCR_HEIGHT if task == "ocr" else AUDIO_BINS
    return Recognition(channels, classes, profile.width, profile.layers)
