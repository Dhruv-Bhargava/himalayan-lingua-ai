"""CPU-only analysis and derivative creation with FFmpeg and WebRTC VAD."""

import array
import hashlib
import json
import math
import re
import subprocess
import sys
import wave
from contextlib import contextmanager
from dataclasses import dataclass

import webrtcvad

ASR_RATE = 16_000
FRAME_MS = 30
FRAME_SAMPLES = ASR_RATE * FRAME_MS // 1000
MAX_RECORDING_MS = 1_200_000
MAX_CLIP_MS = 15_000
SILENCE_THRESHOLD = 104  # About -50 dBFS RMS in signed 16-bit PCM.
PEAK = re.compile(r"Peak level dB:\s+(-?inf|-?\d+(?:\.\d+)?)")


class AudioError(Exception):
    pass


@dataclass(frozen=True)
class Metadata:
    duration_ms: int
    sample_rate: int
    channels: int
    codec: str
    bit_depth: int | None


def invoke(command, args):
    try:
        result = subprocess.run(
            [command, *args], capture_output=True, check=False, timeout=180
        )
    except (OSError, subprocess.TimeoutExpired):
        raise AudioError(f"{command} unavailable or timed out") from None
    if result.returncode:
        raise AudioError(f"{command} failed while processing local media")
    return result


def probe(path):
    result = invoke(
        "ffprobe",
        [
            "-v",
            "error",
            "-protocol_whitelist",
            "file,pipe",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=codec_name,sample_rate,channels,duration,bits_per_sample,bits_per_raw_sample:format=duration",
            "-of",
            "json",
            str(path),
        ],
    )
    try:
        data = json.loads(result.stdout)
        streams = data["streams"]
        if len(streams) != 1:
            raise AudioError("Exactly one audio stream is required")
        stream = streams[0]
        duration = stream.get("duration") or data.get("format", {}).get("duration")
        seconds = (
            float(duration) if duration != "N/A" else float(data["format"]["duration"])
        )
        duration_ms = round(seconds * 1000)
        rate, channels = int(stream["sample_rate"]), int(stream["channels"])
        depths = (
            stream.get(name) for name in ("bits_per_raw_sample", "bits_per_sample")
        )
        bit_depth = next(
            (int(value) for value in depths if str(value).isdigit() and int(value)), 0
        )
        if (
            not 200 <= duration_ms <= MAX_RECORDING_MS
            or not 8000 <= rate <= 192000
            or not 1 <= channels <= 8
        ):
            raise AudioError(
                "Duration, sample rate or channel count outside the processing envelope"
            )
        return Metadata(
            duration_ms, rate, channels, stream["codec_name"], bit_depth or None
        )
    except (KeyError, ValueError, TypeError, OverflowError):
        raise AudioError("Missing or invalid FFprobe audio metadata") from None


def ffmpeg(path, arguments):
    return invoke(
        "ffmpeg",
        [
            "-hide_banner",
            "-nostdin",
            "-nostats",
            "-n",
            "-threads",
            "1",
            "-filter_threads",
            "1",
            "-protocol_whitelist",
            "file,pipe",
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-vn",
            "-sn",
            "-dn",
            "-map_metadata",
            "-1",
            "-map_chapters",
            "-1",
            *arguments,
        ],
    )


def original_peak(path):
    result = ffmpeg(
        path,
        [
            "-v",
            "info",
            "-t",
            str(MAX_RECORDING_MS / 1000 + 1),
            "-af",
            "astats=reset=0:measure_perchannel=none:measure_overall=Peak_level",
            "-f",
            "null",
            "-",
        ],
    )
    match = PEAK.search(result.stderr.decode("utf-8", errors="replace"))
    if not match:
        raise AudioError("FFmpeg did not report an original-stream peak")
    value = float(match.group(1))
    return round(value, 4) if math.isfinite(value) else None


def asr_audio(path, output):
    ffmpeg(
        path,
        [
            "-v",
            "error",
            "-t",
            str(MAX_RECORDING_MS / 1000 + 1),
            "-ac",
            "1",
            "-ar",
            str(ASR_RATE),
            "-c:a",
            "pcm_s16le",
            str(output),
        ],
    )


def tts_audio(path, output, metadata, start, end):
    ffmpeg(
        path,
        [
            "-v",
            "error",
            "-ss",
            f"{start / 1000:.3f}",
            "-t",
            f"{(end - start) / 1000:.3f}",
            "-ac",
            "1",
            "-ar",
            str(metadata.sample_rate),
            "-c:a",
            "pcm_s24le",
            str(output),
        ],
    )
    rendered = probe(output)
    if (
        abs(rendered.duration_ms - (end - start)) > 20
        or rendered.sample_rate != metadata.sample_rate
        or rendered.channels != 1
        or rendered.codec != "pcm_s24le"
    ):
        raise AudioError("TTS derivative failed duration or format verification")


@contextmanager
def open_asr(path):
    with wave.open(str(path), "rb") as stream:
        if (stream.getframerate(), stream.getnchannels(), stream.getsampwidth()) != (
            ASR_RATE,
            1,
            2,
        ):
            raise AudioError("Expected 16 kHz mono signed 16-bit PCM")
        yield stream


def pcm_values(data):
    values = array.array("h")
    values.frombytes(data)
    if sys.byteorder != "little":
        values.byteswap()
    return values


def speech_frames(path):
    vad = webrtcvad.Vad(2)
    frames = bytearray()
    with open_asr(path) as stream:
        duration = stream.getnframes() * 1000 // ASR_RATE
        while data := stream.readframes(FRAME_SAMPLES):
            padded = data.ljust(2 * FRAME_SAMPLES, b"\0")
            frames.append(vad.is_speech(padded, ASR_RATE))
    return duration, frames


def spans(duration, flags):
    # Merge gaps of at most 300 ms, then pad without borrowing a neighbor's samples.
    runs = []
    for index, active in enumerate(flags):
        if not active:
            continue
        start, end = index * FRAME_MS, min(duration, (index + 1) * FRAME_MS)
        if runs and start - runs[-1][1] <= 300:
            runs[-1][1] = end
        else:
            runs.append([start, end])
    for start, end in runs:
        left, right = max(0, start - 120), min(duration, end + 120)
        while right - left > MAX_CLIP_MS:
            yield left, left + MAX_CLIP_MS
            left += MAX_CLIP_MS
        if right - left >= 200:
            yield left, right


def measure_clip(path, start, end, flags, output):
    digest = hashlib.sha256()
    silence_ms = clipped = count = 0
    with open_asr(path) as source, wave.open(str(output), "wb") as target:
        target.setparams((1, 2, ASR_RATE, 0, "NONE", "not compressed"))
        source.setpos(start * ASR_RATE // 1000)
        remaining = (end - start) * ASR_RATE // 1000
        while remaining:
            data = source.readframes(min(FRAME_SAMPLES, remaining))
            if not data:
                raise AudioError("Decoded clip ended before the verified boundary")
            values = pcm_values(data)
            count += len(values)
            remaining -= len(values)
            clipped += sum(abs(value) >= 32760 for value in values)
            if (
                sum(value * value for value in values)
                <= len(values) * SILENCE_THRESHOLD**2
            ):
                silence_ms += len(values) * 1000 / ASR_RATE
            digest.update(data)
            target.writeframesraw(data)

    voiced_ms = sum(
        max(0, min(end, (index + 1) * FRAME_MS) - max(start, index * FRAME_MS))
        for index in range(start // FRAME_MS, (end + FRAME_MS - 1) // FRAME_MS)
        if index < len(flags) and flags[index]
    )
    return {
        "frames": count,
        "pcm_sha256": digest.hexdigest(),
        "clipped_sample_fraction": clipped / count,
        "silence_fraction": silence_ms / (end - start),
        "vad_voiced_fraction": voiced_ms / (end - start),
    }
