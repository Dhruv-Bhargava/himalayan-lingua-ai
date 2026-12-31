"""Audit and freeze private training data. No training or uploads."""

import argparse
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

from lingua_data.acquisition.transfer import AcquisitionError

from .intake import lines
from .pipeline import build
from .release import verify

ROOT = Path(__file__).resolve().parents[2]
DVC = ["uvx", "--python", "3.12", "--from", "dvc==3.68.0", "dvc"]


def check_withdrawals(root, community, ledger):
    revoked = (
        {row["binding"] for row in lines(ledger) if row.get("withdrawn")}
        if ledger
        else set()
    )
    active = None
    try:
        for manifest in sorted((root / "data" / "local").glob("*/*/*.jsonl")):
            for row in lines(manifest):
                if row["binding"] in revoked:
                    raise ValueError(
                        "A released record was withdrawn. Rebuild the release."
                    )
                if row.get("community_id"):
                    if active is None:
                        active = sqlite3.connect(
                            community.resolve().as_uri() + "?mode=ro", uri=True
                        )
                        active.execute("BEGIN")
                    current = active.execute(
                        """SELECT c.version,c.status,s.training,s.id FROM contributions c
                           JOIN consents s ON c.id=s.contribution AND c.version=s.version
                           WHERE c.id=?""",
                        (row["community_id"],),
                    ).fetchone()
                    if current != (
                        row["community_revision"],
                        "approved",
                        1,
                        row["consent_reference"],
                    ):
                        raise ValueError(
                            "Live community approval or consent has changed. Rebuild the release."
                        )
    finally:
        if active is not None:
            active.close()


def version(root, runner):
    if not (root / ".dvc").is_dir():
        execute_dvc(runner, root, "init", "--no-scm")
    execute_dvc(runner, root, "config", "core.analytics", "false")
    execute_dvc(runner, root, "config", "core.check_update", "false")
    execute_dvc(runner, root, "add", "data", "release.lock.json")
    execute_dvc(runner, root, "status", "--json")
    return verify(root)


def execute_dvc(command, root, *args):
    env = {**os.environ, "DVC_NO_ANALYTICS": "true"}
    subprocess.run([*command, *args], cwd=root, env=env, check=True, timeout=180)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    audit = commands.add_parser(
        "build", help="Validate inputs and build a new sealed release"
    )
    audit.add_argument("--datasets", type=Path, default=ROOT / "datasets")
    audit.add_argument(
        "--catalogue", type=Path, default=ROOT / "configs" / "acquisition.json"
    )
    audit.add_argument(
        "--registry", type=Path, default=ROOT / "research" / "DATASET_REGISTRY.json"
    )
    audit.add_argument(
        "--font-manifest", type=Path, default=ROOT / "configs" / "lingua_qa_assets.json"
    )
    audit.add_argument("--input", dest="inputs", action="append", type=Path)
    audit.add_argument("--records", action="append", type=Path, default=[])
    audit.add_argument("--previous", type=Path)
    audit.add_argument("--seed", type=int, default=911)
    audit.add_argument("--index-mib", type=int, default=512)
    audit.add_argument("--max-mib", type=int, default=256)
    audit.add_argument("--output", type=Path, required=True)
    audit.set_defaults(workspace=ROOT)
    check = commands.add_parser(
        "verify", help="Verify the seal and current community withdrawals"
    )
    track = commands.add_parser(
        "version", help="Verify and store a release with DVC in its private directory"
    )
    for command in (audit, check, track):
        command.add_argument("--reviews", type=Path)
        command.add_argument(
            "--community",
            type=Path,
            default=ROOT / "local_data" / "community" / "community.sqlite3",
        )
    for command in (check, track):
        command.add_argument("release", type=Path)
    track.add_argument(
        "--uvx",
        action="store_true",
        help="Use isolated DVC 3.68.0 if dvc is not on PATH",
    )
    opts = parser.parse_args(argv)
    try:
        if opts.command == "build":
            if not (16 <= opts.index_mib <= 8192 and 4 <= opts.max_mib <= 8192):
                raise ValueError("Unsupported release or index storage cap")
            opts.inputs = opts.inputs or [
                root
                for root in (ROOT / "local_data", opts.datasets / "processed")
                if root.is_dir()
            ]
            if any(not root.is_dir() for root in opts.inputs):
                raise ValueError("An input root does not exist")
            report = build(opts)
            print(
                json.dumps(
                    {
                        "release_sha256": report["release_sha256"],
                        "evaluation_sha256": report["evaluation_sha256"],
                        "engineering_ocr": report["engineering_ocr"],
                        "report": str(opts.output / "report.json"),
                    },
                    indent=2,
                )
            )
        else:
            lock = verify(opts.release)
            check_withdrawals(opts.release, opts.community, opts.reviews)
            if opts.command == "version":
                runner = DVC if opts.uvx else [shutil.which("dvc") or ""]
                if not runner[0]:
                    raise ValueError(
                        "DVC is not on PATH. Pass --uvx for the pinned isolated runner."
                    )
                if not re.fullmatch(r"[0-9a-f]{64}", lock["content_sha256"]):
                    raise ValueError("Unexpected release identifier")
                version(opts.release, runner)
            print(lock["content_sha256"])
    except (
        OSError,
        ValueError,
        sqlite3.Error,
        KeyError,
        TypeError,
        AcquisitionError,
        subprocess.SubprocessError,
    ) as error:
        print(f"dataset readiness: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
