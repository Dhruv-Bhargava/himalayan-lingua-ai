"""Set up the lightweight add-ons in a Linux notebook runtime."""

import argparse
import importlib.metadata
import re
import shutil
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("kaggle", "colab"), required=True)
    parser.add_argument("--task", choices=("ocr", "asr", "mt", "tts"), required=True)
    parser.add_argument("--wheelhouse", type=Path)
    args = parser.parse_args()
    runtime = Path("/kaggle/working" if args.provider == "kaggle" else "/content")
    if not sys.platform.startswith("linux") or not runtime.is_dir():
        parser.error("Setup is for the selected hosted notebook runtime")
    if not (3, 11) <= sys.version_info[:2] <= (3, 12):
        parser.error("Use a Python 3.11 or 3.12 notebook runtime")
    try:
        torch = importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError:
        parser.error("Choose a notebook runtime with CUDA-enabled PyTorch installed")
    version = re.match(r"^(\d+)\.(\d+)", torch)
    if not version or tuple(map(int, version.groups())) < (2, 6):
        parser.error("PyTorch 2.6 or newer is required")
    if args.task in {"asr", "tts"} and not shutil.which("ffmpeg"):
        parser.error(
            "Use a notebook runtime with FFmpeg or install it using the runtime package manager"
        )
    requirements = Path(__file__).with_name("requirements.txt")
    cmd = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--disable-pip-version-check",
        "--only-binary=:all:",
        "-r",
        str(requirements),
    ]
    if args.wheelhouse:
        cmd += ["--no-index", "--find-links", str(args.wheelhouse)]
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
