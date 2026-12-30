"""Fetch only pinned font, tokenizer and Unicode QA assets into ignored local storage."""

import hashlib
import json
import tempfile
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]


def main():
    manifest = json.loads((ROOT / "configs" / "lingua_qa_assets.json").read_bytes())
    destination = ROOT / "local_data" / "phase03"
    with httpx.Client(follow_redirects=True, timeout=30) as client:
        for relative, asset in manifest.items():
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                with target.open("rb") as existing:
                    size = target.stat().st_size
                    digest = hashlib.file_digest(existing, "sha256").hexdigest()
                if (size, digest) == (asset["bytes"], asset["sha256"]):
                    print(f"Verified {relative}")
                    continue
                raise SystemExit(
                    f"Existing QA asset differs from the pinned file: {target}"
                )
            with tempfile.TemporaryDirectory(dir=target.parent) as scratch:
                temporary = Path(scratch) / "payload"
                with (
                    client.stream("GET", asset["url"]) as result,
                    temporary.open("wb") as output,
                ):
                    result.raise_for_status()
                    digest = hashlib.sha256()
                    size = 0
                    for chunk in result.iter_bytes(chunk_size=128 * 1024):
                        size += len(chunk)
                        if size > asset["bytes"]:
                            raise SystemExit(
                                f"QA asset exceeds pinned length: {relative}"
                            )
                        digest.update(chunk)
                        output.write(chunk)
                if (size, digest.hexdigest()) != (asset["bytes"], asset["sha256"]):
                    raise SystemExit(f"QA asset integrity check failed: {relative}")
                temporary.replace(target)
                print(f"Fetched and verified {relative}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
