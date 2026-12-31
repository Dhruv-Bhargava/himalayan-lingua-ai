"""Conservative, CPU-only source, media, and annotation checks."""

import array
import hashlib
import itertools
import json
import math
import shutil
import subprocess
import sys
from contextlib import closing
from statistics import median

from PIL import Image, ImageOps

from lingua_data.corpus.quality import encoding_flags, letters_by_script, normalize

from .model import LANGUAGES, SCRIPTS, annotation_review, contained, digest, file_hash

AUDIO = {"asr", "tts", "unlabelled", "pronunciation"}
IMAGES = {"ocr_synthetic", "ocr_real"}
MAX_MEDIA = 64 * 1024 * 1024
MAX_PIXELS = 12_000_000


def binary_signature(values):
    center = median(values)
    return "".join("1" if value > center else "0" for value in values)


def audio_features(path):
    if not shutil.which("ffmpeg"):
        raise ValueError("ffmpeg_required_for_audio")
    try:
        result = subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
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
                "181",
                "-ar",
                "16000",
                "-ac",
                "1",
                "-f",
                "s16le",
                "pipe:1",
            ],
            check=True,
            capture_output=True,
            timeout=25,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        raise ValueError("audio_decode_failed") from error
    pcm = array.array("h")
    pcm.frombytes(result.stdout)
    if sys.byteorder == "big":
        pcm.byteswap()
    if not 3200 <= len(pcm) <= 2_880_000:
        raise ValueError("audio_duration_out_of_bounds")
    step = len(pcm) // 32
    energy, crossings = [], []
    peak = 0
    for index in range(32):
        values = pcm[index * step : (index + 1) * step]
        peak = max(peak, max(map(abs, values)))
        energy.append(sum(abs(value) for value in values))
        crossings.append(
            sum((left < 0) != (right < 0) for left, right in itertools.pairwise(values))
        )
    return {
        "audio_pcm": hashlib.sha256(result.stdout).hexdigest(),
        "duration_ms": round(len(pcm) / 16),
        "near_audio": binary_signature(energy) + binary_signature(crossings)
        if peak > 32
        else None,
        "audio_signal": peak > 32,
    }


def perceptual(image, region):
    if image.width * image.height > MAX_PIXELS or getattr(image, "n_frames", 1) != 1:
        raise ValueError("image_dimensions_or_frames_out_of_bounds")
    if region:
        x0, y0, x1, y1 = region
        if not (0 <= x0 < x1 <= image.width and 0 <= y0 < y1 <= image.height):
            raise ValueError("invalid_ocr_region")
        image = image.crop(region)
    grey = ImageOps.grayscale(image)
    low, high = grey.getextrema()
    thumb = grey.resize((9, 8), Image.Resampling.LANCZOS)
    signature = "".join(
        "1" if thumb.getpixel((x, y)) > thumb.getpixel((x + 1, y)) else "0"
        for y in range(8)
        for x in range(8)
    )
    return {"near_image": signature, "image_signal": high - low >= 20}


def image_features(path, record, header):
    if header.startswith(b"%PDF-"):
        import pypdfium2 as pdfium

        if not record.page or record.region or record.unit != "page":
            raise ValueError("invalid_pdf_annotation_scope")
        try:
            with pdfium.PdfDocument(path) as doc:
                if not 1 <= record.page <= len(doc) <= 50:
                    raise ValueError("invalid_pdf_annotation_scope")
                with closing(doc[record.page - 1]) as page:
                    width, height = page.get_size()
                    if not all(math.isfinite(n) and n > 0 for n in (width, height)):
                        raise ValueError("invalid_pdf_annotation_scope")
                    with closing(
                        page.render(scale=min(2, 1500 / max(width, height)))
                    ) as bitmap:
                        return {**perceptual(bitmap.to_pil(), None), "suffix": ".pdf"}
        except pdfium.PdfiumError as error:
            raise ValueError("pdf_page_decode_failed") from error
    with Image.open(path, formats=["PNG", "JPEG", "WEBP", "TIFF"]) as image:
        return {
            **perceptual(image, record.region),
            "suffix": "." + image.format.lower(),
        }


def check_media(record, root):
    if not record.media:
        return {}, ["media_missing"] if record.modality in AUDIO | IMAGES else []
    if record.modality not in AUDIO | IMAGES:
        return {}, ["unexpected_media_for_text_modality"]
    features = {}
    issues = []
    try:
        path = contained(root, record.media)
        if not path.is_file() or not 0 < path.stat().st_size <= MAX_MEDIA:
            return {}, ["media_missing_or_exceeds_limit"]
        features["media_sha256"] = file_hash(path)
        if record.media_sha256 and features["media_sha256"] != record.media_sha256:
            return {}, ["media_checksum_mismatch"]
        with path.open("rb") as stream:
            header = stream.read(16)
        if record.modality in AUDIO:
            features.update(audio_features(path))
            if not features["audio_signal"]:
                issues.append("audio_signal_absent")
            if (
                not record.duration_ms
                or abs(features["duration_ms"] - record.duration_ms) > 50
            ):
                issues.append("audio_duration_mismatch")
            if (
                record.pcm_sha256
                and record.modality in {"asr", "unlabelled"}
                and record.pcm_sha256 != features["audio_pcm"]
            ):
                issues.append("decoded_pcm_checksum_mismatch")
            features["suffix"] = audio_suffix(header)
        elif record.modality in IMAGES:
            features.update(image_features(path, record, header))
            if not features["image_signal"]:
                issues.append("low_image_contrast")
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        # Keep error messages free of media paths and embedded source content.
        known = {
            "audio_decode_failed",
            "ffmpeg_required_for_audio",
            "audio_duration_out_of_bounds",
            "image_dimensions_or_frames_out_of_bounds",
            "invalid_ocr_region",
            "invalid_pdf_annotation_scope",
            "pdf_page_decode_failed",
            "unsupported_audio_container",
        }
        issues.append(
            str(error) if str(error) in known else "media_unreadable_or_unsupported"
        )
    return features, issues


def audio_suffix(header):
    if header[:4] == b"RIFF" and header[8:12] == b"WAVE":
        return ".wav"
    if header.startswith(b"OggS"):
        return ".ogg"
    if header.startswith(b"\x1a\x45\xdf\xa3"):
        return ".webm"
    if header[4:8] == b"ftyp":
        return ".m4a"
    if header.startswith(b"fLaC"):
        return ".flac"
    if (
        header.startswith(b"ID3")
        or len(header) > 1
        and header[0] == 255
        and header[1] & 224 == 224
    ):
        return ".mp3"
    raise ValueError("unsupported_audio_container")


def assess(record, root, receipts, attestation, community):
    flags = list(record.issues)
    groups = {key: set(values) for key, values in record.groups.items()}
    for key, values in attestation.groups.items() if attestation else ():
        groups.setdefault(key, set()).update(values)
    authority = []
    if record.origin == "engineering_fixture":
        flags.append("engineering_fixture")
    elif record.language not in LANGUAGES:
        flags.append("script_transfer_only")
    if record.community_id:
        if (
            community is None
            or community["id"] != record.community_id
            or community["version"] != record.community_revision
        ):
            flags.append("live_community_evidence_required")
        elif (
            community["status"] != "approved"
            or community["training"] != 1
            or not community["policy"]
            or not community["accepted"]
            or not record.consent_reference
        ):
            flags.append("community_approval_or_training_consent_missing")
        else:
            authority.append(
                {
                    "asset_id": "community",
                    "licence": "project-private-contributor-consent",
                    "training_permission": "allowed",
                    "redistribution_permission": "prohibited",
                    "consent_id": record.consent_reference,
                    "consent_version": community["policy"],
                    "consent_recorded": community["accepted"],
                    "source_context": json.loads(community["content"])["provenance"],
                }
            )
    elif record.origin != "engineering_fixture":
        if not record.sources:
            flags.append("verified_provenance_missing")
        for source in record.sources:
            meta = receipts.get(source.asset_id)
            if (
                not meta
                or source.sha256 != meta["input_sha256"]
                or source.language not in meta["languages"]
            ):
                flags.append("source_receipt_identity_mismatch")
                continue
            authority.append(meta)
            if record.origin == "authentic" and meta["origin"] != "authentic":
                flags.append("source_origin_conflicts_with_authentic_claim")
            groups.setdefault("document", set()).update(
                {f"input-sha256:{source.sha256}", f"source-id:{meta['source']}"}
            )
            if meta["training_permission"] != "allowed":
                flags.append("licence_training_permission_missing")
        if record.modality in AUDIO and not all(
            meta.get("recording_consent") for meta in authority
        ):
            flags.append("acquisition_recording_consent_missing")
    if (
        record.modality == "parallel"
        and not record.community_id
        and {source.language for source in record.sources}
        != {record.language, record.target_language}
    ):
        flags.append("both_translation_sides_need_provenance")
    if record.modality in AUDIO:
        if not record.consent_reference:
            flags.append("recording_consent_missing")
        if not {"speaker", "session"} <= groups.keys():
            flags.append("speaker_or_session_evidence_missing")
        if record.modality == "tts" and not record.synthesis_reference:
            flags.append("synthesis_consent_missing")
    if (
        record.modality in IMAGES
        and "document" not in groups
        and record.origin != "engineering_fixture"
    ):
        flags.append("document_group_missing")
    if record.modality == "ocr_synthetic" and not (
        record.font_licence == "OFL-1.1"
        and record.font_sha256
        and record.font_licence_url
    ):
        flags.append("font_licence_unverified")
    if not record.language_evidence and record.language:
        flags.append("language_identity_evidence_missing")
    if record.modality != "unlabelled" and (
        not letters_by_script(record.text)[record.script] or encoding_flags(record.text)
    ):
        flags.append("native_text_or_encoding_failed")
    if record.modality == "parallel" and (
        not letters_by_script(record.translation)[SCRIPTS[record.target_language]]
        or encoding_flags(record.translation)
    ):
        flags.append("target_text_or_encoding_failed")
    if record.unit == "glossary":
        flags.append("terminology_only")
    if record.modality == "monolingual" and record.unit != "sentence":
        flags.append("sentence_unit_not_verified")
    tier, agreement = annotation_review(
        record, attestation.votes if attestation else []
    )
    independent = {
        vote.reviewer.casefold(): (vote.decision, vote.annotation_sha256)
        for vote in (*record.votes, *(attestation.votes if attestation else []))
        if vote.role != "adjudicator"
    }
    agreement_sample = (
        len(set(independent.values())) == 1
        if len(independent) >= 2 and agreement != "conflicting_review_identity"
        else None
    )
    if attestation and attestation.withdrawn:
        flags.append("withdrawn")
    if tier == "Bronze":
        flags.append("review_required")
    features, media_issues = check_media(record, root)
    flags.extend(media_issues)
    if record.media:
        expected = attestation.media_sha256 if attestation else None
        if expected and expected != features.get("media_sha256"):
            flags.append("attested_media_checksum_mismatch")
        if not (
            record.media_sha256
            or expected
            or (record.pcm_sha256 and record.modality in {"asr", "unlabelled"})
        ):
            flags.append("source_media_not_checksum_bound")
    effective_licence = bool(authority) and all(
        s["training_permission"] == "allowed" for s in authority
    )
    text = normalize(record.text)
    translation = normalize(record.translation)
    return {
        "tier": tier,
        "agreement": agreement,
        "independent_agreement": agreement_sample,
        "flags": sorted(set(flags)),
        "authority": authority,
        "licence_eligible": effective_licence,
        "groups": groups,
        "features": features,
        "record_key": digest(
            [
                record.language,
                record.modality,
                record.target_language,
                " ".join(text.split()),
                " ".join(translation.split()),
                record.pcm_sha256
                or features.get("audio_pcm")
                or features.get("media_sha256"),
                record.region,
                record.page,
            ]
        ),
        "evaluation_reference": attestation.evaluation_reference
        if attestation
        else None,
        "cloud_reference": attestation.cloud_reference if attestation else None,
        "operator_reviews": [vote.model_dump() for vote in attestation.votes]
        if attestation
        else [],
    }
