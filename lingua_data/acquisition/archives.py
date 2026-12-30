"""Extract only bounded regular files and directories into separate derived storage."""

import os
import re
import stat
import struct
import tarfile
import tempfile
import zipfile
import zlib
from pathlib import Path

from .store import asset_paths, check, exclusive
from .transfer import CHUNK, MIB, AcquisitionError, require_space

MAX_MEMBERS = 20_000
MAX_ZIP_DIRECTORY = 8 * MIB
WINDOWS_RESERVED = re.compile(r"(?i)(con|prn|aux|nul|com[0-9¹²³]|lpt[0-9¹²³])(?:\..*)?")


class BoundedTarInfo(tarfile.TarInfo):
    def _proc_member(self, archive):
        count = getattr(archive, "_hla_headers", 0) + 1
        archive._hla_headers = count
        if count > MAX_MEMBERS:
            raise AcquisitionError("TAR header count exceeds limit")
        if self.type in {
            tarfile.GNUTYPE_SPARSE,
            tarfile.XGLTYPE,
            tarfile.GNUTYPE_LONGLINK,
        }:
            raise AcquisitionError(
                "TAR links, sparse files and global metadata are unsupported"
            )
        if self.type in {
            tarfile.XHDTYPE,
            tarfile.SOLARIS_XHDTYPE,
            tarfile.GNUTYPE_LONGNAME,
        } and (self.size > 64 * 1024):
            raise AcquisitionError("TAR member metadata exceeds limit")
        member = super()._proc_member(archive)
        if member.issparse():
            raise AcquisitionError("TAR sparse files are unsupported")
        return member


def allowed_path(name, directory, known):
    trimmed = name.removesuffix("/") if directory else name
    parts = trimmed.split("/")
    if len(trimmed) > 240 or len(parts) > 24:
        raise AcquisitionError("Archive member path is too long")
    for part in parts:
        if (
            part in {"", ".", ".."}
            or part.endswith((" ", "."))
            or WINDOWS_RESERVED.fullmatch(part)
            or any(ord(char) < 32 or char in '<>:"\\|?*' for char in part)
        ):
            raise AcquisitionError("Archive contains an unsafe member path")
    for i in range(1, len(parts) + 1):
        spelling = "/".join(parts[:i])
        previous = known.setdefault(spelling.casefold(), spelling)
        if previous != spelling:
            raise AcquisitionError("Archive contains case-colliding paths")
    return Path(*parts)


def bound_zip_directory(path):
    # Inspect the standard end record before ZipFile loads its directory in memory.
    with path.open("rb") as handle:
        offset = max(0, path.stat().st_size - 65_557)
        handle.seek(offset)
        tail = handle.read()
    signature = tail.rfind(b"PK\x05\x06")
    if signature < 0 or len(tail) < signature + 22:
        raise AcquisitionError("Missing ZIP central directory")
    disk, directory_disk, disk_count, count, length, start, comment = (
        struct.unpack_from("<4H2IH", tail, signature + 4)
    )
    if (
        disk
        or directory_disk
        or disk_count != count
        or count > MAX_MEMBERS
        or length > MAX_ZIP_DIRECTORY
        or start + length != offset + signature
        or signature + 22 + comment != len(tail)
        or tail[signature - 20 : signature - 16] == b"PK\x06\x07"
    ):
        raise AcquisitionError("Unsupported or oversized ZIP central directory")
    return count


def unpack(raw, output, fmt, limit):
    known = {}
    explicit = set()
    total = 0

    def place(name, is_dir, size, open_content):
        nonlocal total
        relative = allowed_path(name, is_dir, known)
        key = relative.as_posix().casefold()
        if key in explicit:
            raise AcquisitionError("Duplicate archive member")
        explicit.add(key)
        target = output / relative
        if size < 0 or size + total > limit or (is_dir and size):
            raise AcquisitionError(
                "Archive exceeds expanded size budget or has an invalid size"
            )
        if is_dir:
            target.mkdir(parents=True, exist_ok=True)
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        written = 0
        with open_content() as source, target.open("xb") as destination:
            while chunk := source.read(CHUNK):
                written += len(chunk)
                if written > size:
                    raise AcquisitionError("Expanded member exceeds declared size")
                destination.write(chunk)
        if written != size:
            raise AcquisitionError("Expanded member does not match declared size")
        total += written

    if fmt == "zip":
        count = bound_zip_directory(raw)
        with zipfile.ZipFile(raw) as archive:
            members = archive.infolist()
            if len(members) != count or len(members) > MAX_MEMBERS:
                raise AcquisitionError("ZIP directory has an invalid member count")
            for item in members:
                kind = stat.S_IFMT(item.external_attr >> 16)
                if (
                    kind not in {0, stat.S_IFREG, stat.S_IFDIR}
                    or item.flag_bits & 1
                    or (kind == stat.S_IFDIR and not item.is_dir())
                    or item.compress_type
                    not in {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}
                ):
                    raise AcquisitionError(
                        "ZIP contains an unsupported member type or compression"
                    )
                place(
                    item.orig_filename,
                    item.is_dir(),
                    item.file_size,
                    lambda member=item: archive.open(member),
                )
    else:
        mode = {"tar": "r|", "tar.gz": "r|gz", "tgz": "r|gz", "tar.bz2": "r|bz2"}[fmt]
        with tarfile.open(raw, mode, tarinfo=BoundedTarInfo) as archive:
            for item in archive:
                if not (item.isfile() or item.isdir()):
                    raise AcquisitionError("TAR contains a link or special file")
                place(
                    item.name,
                    item.isdir(),
                    item.size,
                    lambda member=item: archive.extractfile(member),
                )
    return {"files_and_directories": len(explicit), "expanded_bytes": total}


def extract(root, asset, limit, reserve):
    if asset.format not in {"zip", "tar", "tar.gz", "tgz", "tar.bz2"}:
        raise AcquisitionError("Use extract only for a supported ZIP or TAR archive")
    staging, _ = asset_paths(root, asset)
    with exclusive(staging.parent / "worker.lock"):
        manifest, raw = check(root, asset)
        target = root / "processed" / "acquisition" / asset.id / manifest["sha256"]
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            raise AcquisitionError("A derived extraction already exists")
        require_space(target.parent, limit, reserve)
        with tempfile.TemporaryDirectory(
            dir=target.parent, prefix=".extract-"
        ) as scratch:
            pending = Path(scratch) / "contents"
            pending.mkdir()
            try:
                result = unpack(raw, pending, asset.format, limit)
            except (
                zipfile.BadZipFile,
                tarfile.TarError,
                zlib.error,
                EOFError,
                RecursionError,
            ):
                raise AcquisitionError(
                    "Archive is malformed or exceeds supported limits"
                ) from None
            os.rename(pending, target)
        return {**result, "path": target.relative_to(root).as_posix()}
