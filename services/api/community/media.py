"""Bounded file upload, inspection, and safe browser previews."""

import hashlib
import io
import json
import math
import os
import shutil
import subprocess
from contextlib import closing
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock

from fastapi import HTTPException

MAX_UPLOAD = 12 * 1024 * 1024
MAX_DOCUMENT_PIXELS = 12_000_000
MAX_AUDIO_SECONDS = 180
AUDIO_KINDS = {"audio", "pronunciation"}
MEDIA_KINDS = AUDIO_KINDS | {"document"}
MEDIA_QUOTA = 1024 * 1024 * 1024
PDF_LOCK = Lock()


async def bounded_body(request, limit):
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > limit:
            raise HTTPException(413, "Request exceeds the size limit")
        yield chunk


async def spool(request, directory):
    if shutil.disk_usage(directory).free < 128 * 1024 * 1024 + MAX_UPLOAD:
        raise HTTPException(507, "Storage reserve reached")
    digest = hashlib.sha256()
    size = 0
    with NamedTemporaryFile(dir=directory, prefix=".incoming-", delete=False) as stream:
        path = Path(stream.name)
        try:
            async for chunk in bounded_body(request, MAX_UPLOAD):
                stream.write(chunk)
                size += len(chunk)
                digest.update(chunk)
            if not size:
                raise HTTPException(422, "The file is empty")
        except BaseException:
            stream.close()
            path.unlink(missing_ok=True)
            raise
    return path, {"sha256": digest.hexdigest(), "bytes": size}


def run_decoder(command):
    try:
        return subprocess.run(
            command,
            capture_output=True,
            timeout=15,
            check=True,
        ).stdout
    except FileNotFoundError as error:
        raise HTTPException(
            503, "Install FFmpeg and FFprobe for audio uploads"
        ) from error
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        raise HTTPException(
            422, "Audio could not be decoded within local limits"
        ) from error


def audio_info(path, header):
    if header[:4] == b"RIFF" and header[8:12] == b"WAVE":
        fmt, mime = "wav", "audio/wav"
    elif header.startswith(b"OggS"):
        fmt, mime = "ogg", "audio/ogg"
    elif header.startswith(b"\x1a\x45\xdf\xa3"):
        fmt, mime = "matroska", "audio/webm"
    elif header[4:8] == b"ftyp":
        fmt, mime = "mov", "audio/mp4"
    elif header.startswith(b"ID3") or (header[0] == 255 and header[1] & 224 == 224):
        fmt, mime = "mp3", "audio/mpeg"
    else:
        raise HTTPException(415, "Use WAV, MP3, Ogg, WebM or M4A/MP4 audio")
    opts = ["-v", "error", "-protocol_whitelist", "file", "-f", fmt]
    if fmt == "mov":
        opts += ["-enable_drefs", "0"]
    source = [*opts, "-i", str(path)]
    info = json.loads(
        run_decoder(
            [
                "ffprobe",
                *source,
                "-show_entries",
                "format=duration:stream=codec_type,codec_name,channels,sample_rate",
                "-of",
                "json",
            ]
        )
    )
    tracks = info.get("streams", [])
    try:
        duration = float(info.get("format", {}).get("duration", "nan"))
        (track,) = tracks
        if (
            track["codec_type"] != "audio"
            or track["codec_name"]
            not in {
                "opus",
                "vorbis",
                "aac",
                "alac",
                "mp3",
                "pcm_s16le",
                "pcm_s24le",
                "pcm_s32le",
                "pcm_u8",
                "pcm_f32le",
            }
            or not 1 <= int(track["channels"]) <= 2
            or not 8000 <= int(track["sample_rate"]) <= 96000
            or (math.isfinite(duration) and not 0 < duration <= MAX_AUDIO_SECONDS)
        ):
            raise ValueError
    except (KeyError, ValueError) as error:
        raise HTTPException(
            422, "Expected a single audio track within recording limits"
        ) from error
    # Browser WebM streams can omit container duration. Decode a bounded mono sample
    # and measure decoded length even when the header supplies a duration.
    pcm = run_decoder(
        [
            "ffmpeg",
            "-nostdin",
            "-xerror",
            "-threads",
            "1",
            *source,
            "-map",
            "0:a:0",
            "-ac",
            "1",
            "-ar",
            "8000",
            "-t",
            "181",
            "-f",
            "s16le",
            "pipe:1",
        ]
    )
    seconds = len(pcm) / 16000
    if not 0 < seconds <= MAX_AUDIO_SECONDS:
        raise HTTPException(422, "Audio must be between zero and three minutes")
    return {"mime": mime, "seconds": seconds}


def document_info(path, header):
    import pypdfium2 as pdfium
    from PIL import Image

    if header.startswith(b"%PDF-"):
        try:
            with PDF_LOCK, pdfium.PdfDocument(path) as doc:
                if not 1 <= len(doc) <= 50:
                    raise HTTPException(422, "PDFs may contain at most 50 pages")
                return {"mime": "application/pdf", "pages": len(doc)}
        except pdfium.PdfiumError as error:
            raise HTTPException(422, "PDF is invalid or password protected") from error
    try:
        with Image.open(path, formats=["PNG", "JPEG", "WEBP"]) as image:
            if (
                image.width * image.height > MAX_DOCUMENT_PIXELS
                or getattr(image, "n_frames", 1) != 1
            ):
                raise HTTPException(422, "Use a still image of at most 12 megapixels")
            mime = Image.MIME[image.format]
            image.load()
            return {"mime": mime, "pages": 1}
    except (OSError, Image.DecompressionBombError) as error:
        raise HTTPException(
            415, "Use a valid PDF, PNG, JPEG or WebP document"
        ) from error


def inspect_file(path, kind):
    with path.open("rb") as stream:
        header = stream.read(16).ljust(16, b"\0")
    return (
        audio_info(path, header) if kind in AUDIO_KINDS else document_info(path, header)
    )


def preview(path, mime, page):
    import pypdfium2 as pdfium
    from PIL import Image, ImageOps

    if mime == "application/pdf":
        try:
            with (
                PDF_LOCK,
                pdfium.PdfDocument(path) as doc,
                closing(doc[page - 1]) as source,
            ):
                width, height = source.get_size()
                if not all(math.isfinite(n) and n > 0 for n in (width, height)):
                    raise HTTPException(422, "Invalid PDF page dimensions")
                with closing(
                    source.render(scale=min(2, 1500 / max(width, height)))
                ) as bitmap:
                    image = bitmap.to_pil().convert("RGB")
        except (OSError, pdfium.PdfiumError) as error:
            raise HTTPException(422, "PDF page could not be rendered") from error
    else:
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        image.thumbnail((1500, 1500))
    output = io.BytesIO()
    image.save(output, "PNG")
    return output.getvalue()


def install_file(store, path, filename):
    os.replace(path, store.media / filename)
