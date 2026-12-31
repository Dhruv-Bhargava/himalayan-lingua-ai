"""Small notebook-facing helpers for setup and verified dataset mounting."""

import subprocess
import sys
from pathlib import Path

from .data import download, mount, provider_secret, verify_bundle


def provider():
    if Path("/kaggle/working").is_dir():
        return "kaggle"
    if Path("/content").is_dir():
        return "colab"
    raise ValueError(
        "Use the hosted Kaggle or Colab runtime or run the local smoke command"
    )


def call(project, *arguments):
    subprocess.run(
        [sys.executable, "-m", "training.cloud", *map(str, arguments)],
        cwd=project,
        check=True,
    )


def mount_data(
    source, work, selected_provider, bundle_sha256, archive_sha256="", max_mib=256
):
    if source.is_dir():
        verify_bundle(source, bundle_sha256, selected_provider)
        return source
    work.mkdir(parents=True, exist_ok=True)
    mounted = work / f"dataset-{bundle_sha256}"
    if mounted.is_dir():
        verify_bundle(mounted, bundle_sha256, selected_provider)
    else:
        mount(
            source, mounted, bundle_sha256, selected_provider, archive_sha256, max_mib
        )
    return mounted


def download_private(
    provider_name, source_url, approved_host, destination, archive_sha256, max_mib
):
    token = provider_secret(provider_name, "HLA_DATA_TOKEN")
    download(
        source_url, destination, approved_host, archive_sha256, max_mib, token=token
    )
