"""Load one authorized recording or one explicitly selected embedded Parquet row."""

import hashlib
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from lingua_data.acquisition.store import check
from lingua_data.acquisition.transfer import AcquisitionError

MAX_GROUP = 64 * 1024 * 1024
MAX_EMBEDDED = 32 * 1024 * 1024
EXTENSIONS = {"wav", "flac", "ogg", "opus", "mp3", "m4a", "aac"}


def acquisition(root, record, assets, registry):
    asset = assets.get(record.asset_id)
    source = registry.get(asset.source_id) if asset else None
    if (
        not asset
        or not asset.approved
        or not source
        or source["access"] in {"unavailable", "unverified"}
        or asset.origin != "authentic"
    ):
        raise AcquisitionError("Acquisition or source lacks authentic approved access")
    if record.language not in set(asset.languages) & set(source["languages"]):
        raise AcquisitionError("Recording language conflicts with the acquisition")
    if record.consent.withdrawn or not record.consent.local_processing:
        raise AcquisitionError(
            "Recording consent is withdrawn or excludes local processing"
        )
    receipt, path = check(root, asset)
    statuses = {"allowed", "review-required", "prohibited"}
    if (
        receipt["licence"] != asset.licence
        or receipt["rights_evidence"] != asset.rights_evidence
        or receipt.get("training") not in statuses
        or receipt.get("redistribution") not in statuses
        or not receipt.get("recording_consent_evidence")
        or receipt["recording_consent_evidence"] != asset.recording_consent_evidence
        or (
            source["access"] != "immediately downloadable"
            and (
                not asset.access_evidence
                or receipt.get("access_evidence") != asset.access_evidence
            )
        )
    ):
        raise AcquisitionError(
            "Licence, recording consent or access documentation is missing or changed"
        )
    return asset, receipt, path


def embedded_row(path, record):
    columns = list(
        dict.fromkeys(
            key
            for key in (
                record.audio_column,
                record.language_column,
                record.transcript_column,
            )
            if key
        )
    )
    try:
        with pq.ParquetFile(path) as file:
            if set(columns) - set(file.schema_arrow.names):
                raise AcquisitionError("Missing configured Parquet columns")
            offset = record.parquet_row
            for index in range(file.num_row_groups):
                group = file.metadata.row_group(index)
                if offset >= group.num_rows:
                    offset -= group.num_rows
                    continue
                size = sum(
                    group.column(i).total_uncompressed_size
                    for i in range(group.num_columns)
                    if group.column(i).path_in_schema.split(".")[0] in columns
                )
                if not 0 <= size <= MAX_GROUP:
                    raise AcquisitionError(
                        "Selected audio row group exceeds 64 MiB decompression budget"
                    )
                for batch in file.iter_batches(
                    batch_size=1, columns=columns, row_groups=[index], use_threads=False
                ):
                    if not offset:
                        return batch.to_pylist()[0]
                    offset -= 1
    except (OSError, ValueError, pa.ArrowException):
        raise AcquisitionError("Audio Parquet row failed decoding") from None
    raise AcquisitionError("Parquet row is out of bounds")


def audio_input(asset, path, record, scratch):
    if record.parquet_row is None:
        if asset.format not in EXTENSIONS:
            raise AcquisitionError(
                "Use supported direct audio, or select an embedded Parquet row"
            )
        return path, None, None
    if asset.format != "parquet" or record.language_column is None:
        raise AcquisitionError(
            "Parquet row inputs require an explicit source language column"
        )
    row = embedded_row(path, record)
    label = row.get(record.language_column)
    if (
        not isinstance(label, str)
        or label.lower().replace("_", "-").split("-")[0] != record.language
    ):
        raise AcquisitionError(
            "Embedded recording language conflicts with the requested language"
        )
    audio = row.get(record.audio_column)
    payload = audio.get("bytes") if isinstance(audio, dict) else audio
    if not isinstance(payload, bytes) or not 1 <= len(payload) <= MAX_EMBEDDED:
        raise AcquisitionError(
            "Parquet audio must contain at most 32 MiB of embedded bytes"
        )
    # Ignore any supplied external path, including user or publisher filenames.
    local = Path(scratch) / "embedded.audio"
    local.write_bytes(payload)
    transcript = row.get(record.transcript_column) if record.transcript_column else None
    if record.transcript_column and (
        not isinstance(transcript, str)
        or not 1 <= len(transcript) <= 8192
        or any(0xD800 <= ord(char) <= 0xDFFF for char in transcript)
    ):
        raise AcquisitionError(
            "Configured Parquet transcript is absent or exceeds its limit"
        )
    return local, hashlib.sha256(payload).hexdigest(), transcript
