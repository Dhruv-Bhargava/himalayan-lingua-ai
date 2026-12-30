"""Bounded HTTP streaming with validated resume and retries."""

import json
import re
import shutil
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from urllib.parse import urljoin, urlsplit

import httpx

CHUNK = 128 * 1024
MIB = 1024 * 1024
RETRYABLE = {408, 425, 429, 500, 502, 503, 504}
RANGE = re.compile(r"bytes (\d+)-(\d+)/(\d+)", re.ASCII)


class AcquisitionError(Exception):
    pass


class RetryTransfer(AcquisitionError):
    def __init__(self, message, delay=0):
        super().__init__(message)
        self.delay = delay


@dataclass(frozen=True)
class Limits:
    max_bytes: int = 16 * MIB
    reserve: int = 512 * MIB
    bytes_per_second: int = 2 * MIB
    retries: int = 3
    interval: float = 0.25


def require_space(path, additional_bytes, reserve):
    if shutil.disk_usage(path).free < additional_bytes + reserve:
        raise AcquisitionError(
            "Insufficient free disk space for this operation and its reserve"
        )


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def retry_delay(value):
    if not value:
        return 0
    try:
        seconds = (
            int(value)
            if value.isdecimal()
            else (parsedate_to_datetime(value) - datetime.now(UTC)).total_seconds()
        )
        return max(0, seconds)
    except (ValueError, TypeError, OverflowError):
        return 0


class TransferClient:
    def __init__(self, client, limits):
        self.client = client
        self.limits = limits
        self.last_request = float("-inf")
        self.next_chunk = float("-inf")

    @contextmanager
    def stream(self, url, headers):
        for _ in range(6):
            time.sleep(
                max(0, self.last_request + self.limits.interval - time.monotonic())
            )
            self.last_request = time.monotonic()
            with self.client.stream(
                "GET", url, headers=headers, follow_redirects=False
            ) as response:
                if not response.is_redirect:
                    yield response
                    return
                location = response.headers.get("Location")
                if not location:
                    raise AcquisitionError("Redirect has no Location")
                target = urljoin(url, location)
                previous, remote = urlsplit(url), urlsplit(target)
                if (
                    remote.scheme not in {"http", "https"}
                    or not remote.hostname
                    or remote.username is not None
                    or (previous.scheme == "https" and remote.scheme != "https")
                ):
                    raise AcquisitionError("Unsafe download redirect")
                if (previous.scheme, previous.netloc) != (remote.scheme, remote.netloc):
                    headers = {
                        key: value
                        for key, value in headers.items()
                        if key != "Authorization"
                    }
                url = target
        raise AcquisitionError("Too many download redirects")

    def throttle(self, count):
        self.next_chunk = (
            max(self.next_chunk, time.monotonic())
            + count / self.limits.bytes_per_second
        )
        time.sleep(max(0, self.next_chunk - time.monotonic()))

    def fetch(self, asset, part, checkpoint, token):
        for attempt in range(self.limits.retries + 1):
            try:
                return self.fetch_once(asset, part, checkpoint, token)
            except (RetryTransfer, httpx.TransportError) as error:
                if attempt == self.limits.retries:
                    message = (
                        str(error)
                        if isinstance(error, RetryTransfer)
                        else type(error).__name__
                    )
                    raise AcquisitionError(
                        f"Transfer retries exhausted: {message}"
                    ) from None
                delay = error.delay if isinstance(error, RetryTransfer) else 0
                if delay > 60:
                    raise AcquisitionError(
                        "Server requested a long retry delay. Resume later."
                    ) from None
                time.sleep(max(delay, min(2**attempt, 15)))
        raise AssertionError("unreachable")

    def fetch_once(self, asset, part, checkpoint, token):
        old_tag = (
            json.loads(checkpoint.read_text(encoding="utf-8")).get("etag")
            if checkpoint.exists()
            else None
        )
        offset = part.stat().st_size if part.exists() else 0
        if offset and not (old_tag or asset.expected_sha256):
            part.unlink()
            offset = 0
        if offset > self.limits.max_bytes or (
            asset.expected_bytes and offset > asset.expected_bytes
        ):
            raise AcquisitionError("Partial transfer exceeds the approved size")
        require_space(
            part.parent,
            (asset.expected_bytes or self.limits.max_bytes) - offset,
            self.limits.reserve,
        )

        headers = {"Accept-Encoding": "identity"}
        if asset.hf_repo and token:
            headers["Authorization"] = f"Bearer {token}"
        if offset:
            headers["Range"] = f"bytes={offset}-"
            if old_tag:
                headers["If-Range"] = old_tag

        with self.stream(asset.download_url, headers) as response:
            status = response.status_code
            if status in RETRYABLE:
                raise RetryTransfer(
                    f"HTTP {status}", retry_delay(response.headers.get("Retry-After"))
                )
            if status in {401, 403}:
                raise AcquisitionError(
                    f"HTTP {status}: provider access denied; check grants and credentials"
                )
            if status == 416 and offset:
                part.unlink()
                checkpoint.unlink(missing_ok=True)
                raise RetryTransfer(
                    "Server rejected the saved range; restart from zero"
                )
            if status not in {200, 206}:
                raise AcquisitionError(f"HTTP {status}: expected a file response")
            if (
                response.headers.get("Content-Encoding", "identity").lower()
                != "identity"
            ):
                raise AcquisitionError(
                    "Server did not honor identity transfer encoding"
                )
            html_type = "html" in response.headers.get("Content-Type", "").lower()
            if html_type and asset.format not in {"html", "htm"}:
                raise AcquisitionError(
                    "Server returned an HTML page instead of the approved file"
                )

            tag = response.headers.get("ETag", "")
            strong_tag = tag if tag.startswith('"') and tag.endswith('"') else None
            length = response.headers.get("Content-Length")
            if length is not None and not length.isdecimal():
                raise AcquisitionError("Invalid Content-Length")
            length = int(length) if length is not None else None
            total = length
            if status == 206:
                match = RANGE.fullmatch(response.headers.get("Content-Range", ""))
                if not offset or not match:
                    raise AcquisitionError("Missing or unexpected Content-Range")
                start, end, total = map(int, match.groups())
                if (
                    start != offset
                    or not start <= end == total - 1
                    or (length is not None and length != end - start + 1)
                ):
                    raise AcquisitionError("Invalid Content-Range or response length")
                if old_tag and old_tag != strong_tag and not asset.expected_sha256:
                    raise AcquisitionError(
                        "Remote validator changed or disappeared during resume"
                    )
            else:
                offset = 0
            if total is not None and (
                total > self.limits.max_bytes
                or (asset.expected_bytes is not None and total != asset.expected_bytes)
            ):
                raise AcquisitionError(
                    "Remote size exceeds the budget or disagrees with catalogue"
                )
            require_space(
                part.parent,
                (total or asset.expected_bytes or self.limits.max_bytes) - offset,
                self.limits.reserve,
            )

            count = offset
            with part.open("ab" if offset else "wb") as output:
                write_json(
                    checkpoint, {"etag": strong_tag or (old_tag if offset else None)}
                )
                for chunk in response.iter_raw(chunk_size=CHUNK):
                    count += len(chunk)
                    if (
                        count > self.limits.max_bytes
                        or (
                            asset.expected_bytes is not None
                            and count > asset.expected_bytes
                        )
                        or (total is not None and count > total)
                    ):
                        raise AcquisitionError(
                            "Transfer exceeded its approved or declared byte count"
                        )
                    output.write(chunk)
                    self.throttle(len(chunk))
            if (
                count == 0
                or (total is not None and count != total)
                or (asset.expected_bytes is not None and count != asset.expected_bytes)
            ):
                raise RetryTransfer("Incomplete transfer")
            return count, strong_tag
