"""Bounded preprocessing for the four reference training tasks."""

import math
import shutil
import subprocess
from contextlib import closing

from .data import relative_file

OCR_HEIGHT = 40
AUDIO_BINS = 40
ACOUSTIC_STEPS = 64
RATE = 16000
PAD, BOS, EOS = 0, 1, 2


def text_vocabulary(stream):
    letters = set()
    for row in stream:
        letters.update(row["text"])
        if len(letters) > 4096:
            raise ValueError(
                "Target character inventory exceeds the reference model limit"
            )
    if not letters:
        raise ValueError("Training split has no native-script labels")
    return ["<blank>", "<unk>", *sorted(letters)]


def tokens(text, vocabulary, max_bytes):
    raw = text.encode("utf-8")
    if not 0 < len(raw) <= max_bytes:
        raise ValueError("Text exceeds the configured UTF-8 input limit")
    if vocabulary is None:
        return [value + 3 for value in raw]
    return [vocabulary.get(char, 1) for char in text]


def decode_bytes(values):
    return bytes(value - 3 for value in values if value > EOS).decode(
        "utf-8", errors="replace"
    )


def waveform_features(torch, path, duration, max_seconds):
    if not 0 < duration <= max_seconds * 1000:
        raise ValueError(
            "Audio exceeds the configured duration limit. Use a reviewed aligned subset or raise the cap."
        )
    executable = shutil.which("ffmpeg")
    if not executable:
        raise ValueError("FFmpeg is required for the speech tasks")
    try:
        result = subprocess.run(
            [
                executable,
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
                "-t",
                str(max_seconds + 0.1),
                "-ac",
                "1",
                "-ar",
                str(RATE),
                "-f",
                "s16le",
                "pipe:1",
            ],
            capture_output=True,
            timeout=30,
            check=True,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise ValueError("Audio preprocessing failed") from error
    if (
        abs(len(result.stdout) / (RATE * 2) * 1000 - duration) > 60
        or len(result.stdout) < 400 * 2
    ):
        raise ValueError("Audio duration differs from the verified manifest")
    mono = torch.frombuffer(bytearray(result.stdout), dtype=torch.int16).float() / 32768
    spectrum = (
        torch.stft(
            mono,
            n_fft=400,
            hop_length=160,
            window=torch.hann_window(400),
            center=False,
            return_complex=True,
        )
        .abs()
        .transpose(0, 1)
    )
    return torch.log1p(
        torch.nn.functional.adaptive_avg_pool1d(spectrum[:, None], AUDIO_BINS)[:, 0]
    )


def load_image(path, row):
    from PIL import Image

    if path.suffix.lower() == ".pdf":
        import pypdfium2 as pdfium

        with pdfium.PdfDocument(path) as document:
            number = row.get("page") or 0
            if not 1 <= number <= len(document) <= 50:
                raise ValueError("PDF page reference is outside the bounded document")
            with closing(document[number - 1]) as page:
                width, height = page.get_size()
                if not all(
                    math.isfinite(value) and value > 0 for value in (width, height)
                ):
                    raise ValueError("Invalid PDF page size")
                with closing(
                    page.render(scale=min(2, 1500 / max(width, height)))
                ) as bitmap:
                    return bitmap.to_pil().convert("L")
    with Image.open(path) as image:
        if (
            image.width * image.height > 12_000_000
            or getattr(image, "n_frames", 1) != 1
        ):
            raise ValueError("OCR source exceeds the image decoder limits")
        if row.get("region"):
            x0, y0, x1, y1 = row["region"]
            if not (0 <= x0 < x1 <= image.width and 0 <= y0 < y1 <= image.height):
                raise ValueError("Invalid OCR region")
            image = image.crop((x0, y0, x1, y1))
        return image.convert("L")


def image_features(torch, root, row, max_width):
    from PIL import Image

    image = load_image(relative_file(root, row["media"]["path"]), row)
    width = max(4, min(max_width, round(OCR_HEIGHT * image.width / image.height)))
    image = image.resize((width, OCR_HEIGHT), Image.Resampling.BILINEAR)
    raw = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
    return (
        1.0 - raw.float().reshape(OCR_HEIGHT, width).transpose(0, 1) / 255
    ).contiguous()


def acoustic_target(torch, frames):
    sequence = torch.nn.functional.interpolate(
        frames.transpose(0, 1)[None, :, :],
        size=ACOUSTIC_STEPS,
        mode="linear",
        align_corners=False,
    )[0].transpose(0, 1)
    return sequence, math.log(frames.shape[0])
