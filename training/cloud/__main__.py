"""Prepare authorized cloud training runs without scheduling remote jobs."""

import argparse
import json
import math
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import ValidationError

from lingua_data.acquisition.store import exclusive
from lingua_data.acquisition.transfer import AcquisitionError

from .config import PROFILES, TASKS, RunConfig
from .data import (
    Dataset,
    file_hash,
    from_release,
    hash_value,
    metadata,
    mount,
    require_space,
    verify_bundle,
)
from .engine import Experiment, write_json
from .hardware import choose_precision, choose_profile, detect, torch_module
from .smoke import smoke

ROOT = Path(__file__).resolve().parents[2]
PROVIDERS = ("kaggle", "colab")


def code_fingerprint():
    paths = sorted(Path(__file__).parent.glob("*.py"))
    return hash_value({path.name: file_hash(path) for path in paths})


def git_revision():
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def environment():
    from importlib.metadata import PackageNotFoundError, version

    packages = {}
    for name in ("torch", "pillow", "pypdfium2", "regex", "sacrebleu", "safetensors"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return packages


def configured(opts):
    config = RunConfig.load(opts.config)
    lock = verify_bundle(opts.dataset, opts.expected, opts.provider)
    dataset = Dataset(opts.dataset, lock, config, opts.denylist)
    counts = dataset.validate()
    if not all(counts.values()) or not dataset.ready():
        raise ValueError(
            "This task lacks a ready Phase 09 cloud subset with nonempty training and frozen evaluation"
        )
    if config.task == "mt" and counts["train"] < 50:
        raise ValueError(
            "The selected translation direction needs at least 50 training pairs"
        )
    if config.task in {"asr", "tts"} and not shutil.which("ffmpeg"):
        raise ValueError("Install FFmpeg before running this speech task")
    return config, dataset, counts


def experiment(opts, config, dataset):
    from .features import text_vocabulary

    hardware = detect(config.gpu_index)
    if not hardware.cuda_ok:
        raise ValueError(hardware.issue or "A compatible CUDA GPU is required")
    torch = torch_module()
    profile, micro = choose_profile(config, hardware)
    precision = choose_precision(config, hardware, torch)
    prior = (
        metadata(opts.run_dir / "run.json")
        if opts.command in {"evaluate", "export"} or opts.resume
        else None
    )
    if prior:
        profile, precision = prior["profile"], prior["precision"]
        if (
            profile not in PROFILES
            or hardware.free_mib < PROFILES[profile].min_free_mib
        ):
            raise ValueError("The saved model profile needs more free GPU memory")
        if precision == "bf16" and not hardware.bf16:
            raise ValueError("The checkpoint requires native BF16 support")
        micro = min(micro, PROFILES[profile].micro_batch)
    vocabulary = (
        None if config.task == "mt" else text_vocabulary(dataset.select("train"))
    )
    identity = {
        "schema_version": 1,
        "config": config.model_dump(),
        "profile": profile,
        "precision": precision,
        "bundle_sha256": dataset.lock["bundle_sha256"],
        "release_sha256": dataset.lock["release_sha256"],
        "evaluation_sha256": dataset.lock["evaluation_sha256"],
        "provider": opts.provider,
        "vocabulary_sha256": hash_value(vocabulary),
        "code_sha256": code_fingerprint(),
        "git_revision": prior["git_revision"] if prior else git_revision(),
        "environment": environment(),
    }
    if prior and prior != identity:
        raise ValueError(
            "Resume requires the same code, dependencies, dataset, and training configuration"
        )
    from .torch_backend import TorchBackend

    backend = TorchBackend(
        config, dataset, profile, PROFILES[profile], vocabulary, hardware, precision
    )
    if not prior:
        # Exercise the actual model as well as the device probe before starting the run.
        row = next(dataset.select("train"))
        rng = backend.rng_state()
        modes = (
            [precision, "fp32"]
            if config.precision == "auto" and precision != "fp32"
            else [precision]
        )
        for mode in modes:
            backend.set_precision(mode)
            try:
                loss = backend.accumulate([row], 1)
                if math.isfinite(loss):
                    identity["precision"] = mode
                    break
            except RuntimeError:
                pass
            finally:
                backend.reset_gradient()
                backend.set_rng_state(rng)
                backend.release_memory()
        else:
            raise ValueError(
                "Model preflight failed. Try the tiny profile or FP32 and check input limits."
            )
    return Experiment(opts.run_dir, config, dataset, backend, identity, micro)


def export_model(run, output):
    if output.exists():
        raise ValueError("Model artifact already exists")
    output.parent.mkdir(parents=True, exist_ok=True)
    require_space(output.parent, run.backend.checkpoint_reserve())
    with TemporaryDirectory(dir=output.parent) as scratch:
        stage = Path(scratch)
        run.backend.export(stage / "model.safetensors")
        write_json(
            stage / "model.json",
            {
                **run.identity,
                "vocabulary": run.backend.vocabulary,
                "progress": vars(run.state),
                "release_scope": "private",
                "model_architecture": "compact_reference_baseline",
            },
        )
        label = run.config.task
        (stage / "MODEL_CARD.md").write_text(
            f"# {label.upper()} reference baseline\n\n"
            f"Language `{run.config.language}`. Optimizer updates {run.state.updates}.\n\n"
            "Private artifact. Review data, licence, consent and redistribution scopes before external release. "
            "This is a randomly initialized infrastructure baseline.\n"
            + (
                "TTS weights predict acoustic features and duration. This artifact does not include a vocoder.\n"
                if label == "tts"
                else ""
            ),
            encoding="utf-8",
        )
        for split in ("validation", "test"):
            results = run.directory / f"evaluation-{split}.json"
            if results.exists():
                result = metadata(results)
                if (
                    result["updates"] == run.state.updates
                    and result["evaluation_sha256"] == run.identity["evaluation_sha256"]
                ):
                    shutil.copyfile(results, stage / results.name)
        files = sorted(stage.iterdir())
        write_json(
            stage / "SHA256SUMS.json", {path.name: file_hash(path) for path in files}
        )
        temp = stage / "artifact.zip"
        with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in [*files, stage / "SHA256SUMS.json"]:
                archive.write(path, path.name)
        temp.replace(output)
    return {"artifact": str(output), "sha256": file_hash(output)}


def parse(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="command", required=True)
    gpu = command.add_parser("hardware")
    gpu.add_argument("--gpu-index", type=int, default=0)
    command.add_parser("schema")
    cpu = command.add_parser("smoke")
    cpu.add_argument("--task", choices=TASKS, required=True)
    cpu.add_argument("--output", type=Path, required=True)
    pack = command.add_parser("pack-cloud")
    pack.add_argument("release", type=Path)
    pack.add_argument("--output", type=Path, required=True)
    pack.add_argument("--authorization-reference", required=True)
    pack.add_argument(
        "--community",
        type=Path,
        default=ROOT / "local_data" / "community" / "community.sqlite3",
    )
    pack.add_argument("--reviews", type=Path)
    mounted = command.add_parser("mount")
    mounted.add_argument("source", type=Path)
    mounted.add_argument("--output", type=Path)
    mounted.add_argument("--archive-sha256")
    for cmd in (pack, mounted):
        cmd.add_argument("--provider", choices=PROVIDERS, required=True)
        cmd.add_argument(
            "--max-mib",
            type=int,
            choices=range(1, 2049),
            metavar="1..2048",
            default=256,
        )
    for name in ("check", "train", "evaluate", "export"):
        runner = command.add_parser(name)
        runner.add_argument("--provider", choices=PROVIDERS, required=True)
        runner.add_argument("--expected", required=True)
        runner.add_argument("--dataset", type=Path, required=True)
        runner.add_argument("--config", type=Path, required=True)
        runner.add_argument("--denylist", type=Path)
        if name != "check":
            runner.add_argument("--run-dir", type=Path, required=True)
        if name == "train":
            runner.add_argument("--authorize", action="store_true")
            runner.add_argument("--resume", action="store_true")
            runner.add_argument("--stop-after", type=int)
        elif name == "evaluate":
            runner.add_argument(
                "--split", choices=("validation", "test"), required=True
            )
        elif name == "export":
            runner.add_argument("--output", type=Path, required=True)
    mounted.add_argument("--expected", required=True)
    return parser.parse_args(argv)


def run(opts):
    if opts.command == "schema":
        return RunConfig.model_json_schema()
    if opts.command == "hardware":
        return detect(opts.gpu_index).report()
    if opts.command == "smoke":
        return smoke(opts.task, opts.output)
    if opts.command == "pack-cloud":
        return from_release(
            opts.release,
            opts.output,
            opts.provider,
            opts.authorization_reference,
            opts.community,
            opts.reviews,
            opts.max_mib,
        )
    if opts.command == "mount":
        verified = mount(
            opts.source,
            opts.output,
            opts.expected,
            opts.provider,
            opts.archive_sha256,
            opts.max_mib,
        )
        return {
            "bundle_sha256": verified["bundle_sha256"],
            "evaluation_sha256": verified["evaluation_sha256"],
        }
    if opts.command == "train" and (
        not opts.authorize or (opts.stop_after is not None and opts.stop_after < 1)
    ):
        raise ValueError(
            "Training requires explicit --authorize and a positive optional stop limit"
        )
    config, dataset, counts = configured(opts)
    if opts.command == "check":
        hardware = detect(config.gpu_index)
        return {
            "records": counts,
            "bundle_sha256": dataset.lock["bundle_sha256"],
            "evaluation_sha256": dataset.lock["evaluation_sha256"],
            "hardware": hardware.report(),
            "profile_and_micro_batch": choose_profile(config, hardware)
            if hardware.cuda_ok
            else None,
        }
    guard = opts.run_dir.with_name(f".{opts.run_dir.name}.run-lock")
    with exclusive(guard):
        session = experiment(opts, config, dataset)
        if opts.command == "train":
            return session.train(counts, resume=opts.resume, stop_after=opts.stop_after)
        session.restore()
        if session.state.updates < 1:
            raise ValueError("The checkpoint has no completed optimizer update")
        if opts.command == "evaluate":
            return session.evaluate(opts.split)
        return export_model(session, opts.output)


def main(argv=None):
    try:
        print(json.dumps(run(parse(argv)), indent=2, ensure_ascii=True))
    except ValidationError as error:
        print(
            f"cloud training: invalid configuration ({error.error_count()} validation errors)",
            file=sys.stderr,
        )
        return 1
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        RuntimeError,
        AcquisitionError,
    ) as error:
        print(f"cloud training: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
