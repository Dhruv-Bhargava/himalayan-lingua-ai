"""Audit, train, or run the Phase 12 document-line OCR recognizers."""

import argparse
import json
import sqlite3
import sys
from itertools import islice
from pathlib import Path

from lingua_data.acquisition.store import exclusive
from lingua_data.acquisition.transfer import AcquisitionError
from training.cloud.data import file_hash, hash_value, metadata, verify_bundle
from training.cloud.engine import write_json

from .artifacts import approved_snapshot, bundle_model, checked_file, report
from .config import Config
from .data import Corpus, local_corpora

ROOT = Path(__file__).resolve().parents[2]


def snapshot_options(parser):
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--approval", type=Path)
    parser.add_argument("--approval-sha256")


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    audit = commands.add_parser(
        "audit", help="Measure eligible OCR inputs without importing PyTorch"
    )
    audit.add_argument(
        "--release", type=Path, default=ROOT / "local_data/phase09-verified"
    )
    audit.add_argument(
        "--community",
        type=Path,
        default=ROOT / "local_data/community/community.sqlite3",
    )
    audit.add_argument("--denylist", type=Path)
    audit.add_argument("--output", type=Path, required=True)
    for name in ("train", "overfit"):
        command = commands.add_parser(name)
        command.add_argument("--config", type=Path, required=True)
        command.add_argument("--bundle", type=Path, required=True)
        command.add_argument("--bundle-sha256", required=True)
        command.add_argument("--provider", choices=("kaggle", "colab"), required=True)
        command.add_argument("--denylist", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--parent", type=Path)
        command.add_argument("--parent-sha256")
        command.add_argument("--resume", action="store_true")
        snapshot_options(command)
    infer = commands.add_parser("infer")
    for name in (
        "model-dir",
        "image",
        "detections",
        "detector",
        "detector-approval",
        "lexicon",
        "output",
    ):
        infer.add_argument(
            f"--{name}", type=Path, required=name in {"model-dir", "image"}
        )
    infer.add_argument("--model-sha256", required=True)
    infer.add_argument("--detector-sha256")
    infer.add_argument("--lexicon-sha256")
    infer.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    infer.add_argument("--page", action="store_true")
    infer.add_argument("--page-number", type=int)
    infer.add_argument("--columns", type=int, nargs="*", default=[])
    infer.add_argument("--right-to-left", action="store_true")
    infer.add_argument("--threshold", type=float, default=0.35)
    snapshot_options(infer)
    evaluate = commands.add_parser(
        "evaluate", help="Score a completed bundle on a frozen independent real test"
    )
    evaluate.add_argument("--bundle", type=Path, required=True)
    evaluate.add_argument("--bundle-sha256", required=True)
    evaluate.add_argument("--provider", choices=("kaggle", "colab"), required=True)
    evaluate.add_argument("--denylist", type=Path, required=True)
    evaluate.add_argument("--model-dir", type=Path, required=True)
    evaluate.add_argument("--model-sha256", required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    snapshot_options(evaluate)
    return parser.parse_args()


def audit(args):
    corpora = local_corpora(args.release, args.community, args.denylist)
    entries = []
    summary = {}
    for language, corpus in corpora.items():
        summary[language] = {
            "eligible_rows": corpus.counts,
            "groups": corpus.group_counts,
            "evaluation_sha256": corpus.lock["evaluation_sha256"],
            "synthetic_split_sha256": corpus.split_sha256,
            "excluded_page_annotations": corpus.excluded_pages,
            "fine_tune_training_rows": corpus.finetune_rows,
            "synthetic_training": corpus.status("synthetic")[0],
            "real_fine_tuning": corpus.status("real")[0],
            "trocr": "BLOCKED_CHECKPOINT_RIGHTS",
        }
        for split in ("synthetic_test", "real_test"):
            entries.append(
                {
                    "language": language,
                    "partition": split,
                    "eligible_examples": corpus.counts[split],
                    "examples": 0,
                    "document_groups": corpus.group_counts[split],
                    "evaluation_sha256": corpus.lock["evaluation_sha256"],
                    "status": "NOT_RUN" if corpus.counts[split] else "BLOCKED_DATA",
                    "reason": "No completed Phase 12 run."
                    if corpus.counts[split]
                    else "No eligible held-out lines.",
                }
            )
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "readiness.json", summary)
    report(args.output, entries)
    return summary


def training(args):
    from importlib.metadata import PackageNotFoundError, version

    from training.cloud.hardware import choose_precision, detect, torch_module

    from .fit import avoid_overlap, fit, initialize, lineage, overfit, vocabulary
    from .images import line_image

    config = Config.model_validate_json(args.config.read_bytes())
    lock = verify_bundle(args.bundle, args.bundle_sha256, args.provider)
    if lock.get("purpose", "training") != "training":
        raise ValueError("OCR needs an approved Phase 10 training bundle")
    corpus = Corpus(args.bundle, lock, config.language, args.denylist)
    status, reason = corpus.status(config.stage)
    if status != "READY_TO_RUN" and not (
        args.command == "overfit"
        and config.stage == "synthetic"
        and corpus.counts["synthetic_train"]
    ):
        raise ValueError(f"{status} · {reason}")
    split = f"{config.stage}_train"
    keys = lineage(corpus.select(split))
    prior = tensors = parent_path = None
    if config.stage == "real":
        if not args.parent:
            raise ValueError("Fine-tuning needs a completed synthetic checkpoint")
        prior, parent_path = bundle_model(args.parent, args.parent_sha256)
        prior_config = Config.model_validate(prior["config"])
        if prior_config.stage != "synthetic" or any(
            getattr(prior_config, key) != getattr(config, key)
            for key in ("language", "architecture", "profile")
        ):
            raise ValueError(
                "Parent checkpoint does not match the target language and model"
            )
        keys.update(metadata(checked_file(args.parent, prior["lineage"])))
    elif args.parent or args.parent_sha256:
        raise ValueError("Only real fine-tuning takes a synthetic parent")
    avoid_overlap(corpus, keys)
    if args.command == "overfit" and (
        config.architecture != "ctc" or args.resume or prior
    ):
        raise ValueError(
            "Overfit is a fresh CTC engineering check on approved synthetic inputs"
        )
    if config.architecture == "trocr":
        approved_snapshot(
            args.snapshot, args.approval, args.approval_sha256, "trocr-adaptation"
        )
        if prior and prior["run"]["approval_sha256"] != args.approval_sha256:
            raise ValueError(
                "TrOCR fine-tuning requires the parent's approved processor snapshot"
            )
    torch = torch_module()
    initialize(torch, config.seed)
    hw = detect(config.gpu_index)
    if not hw.cuda_ok:
        raise ValueError(f"BLOCKED_RUNTIME · {hw.issue}")
    if hw.free_mib < (8000 if config.architecture == "trocr" else 768):
        raise ValueError(
            "The selected OCR model does not fit the current free GPU memory budget"
        )
    precision = choose_precision(config, hw, torch)
    hardware = {
        key: value
        for key, value in hw.report().items()
        if key not in {"free_mib", "capability"}
    }
    from safetensors.torch import load_file

    from .runtime import CTC, TrOCR

    vocab = None
    if config.architecture == "ctc":
        vocab = vocabulary(corpus, split, prior["vocabulary"] if prior else ())
        adapter = CTC(config, hw.device, vocab)
    else:
        adapter = TrOCR(config, hw.device, args.snapshot)
        for partition in (split, f"{config.stage}_validation"):
            for row in corpus.select(partition):
                adapter.ids(row["text"])
    if parent_path:
        tensors = load_file(parent_path)
        adapter.warm_start(tensors, prior)
        del tensors
    if args.command == "overfit":
        rows = list(islice(corpus.select(split), 2))
        result = overfit(
            adapter,
            [line_image(corpus.root, row) for row in rows],
            [row["text"] for row in rows],
        )
        args.output.mkdir(parents=True, exist_ok=False)
        write_json(
            args.output / "overfit.json",
            {**result, "examples": len(rows), "scope": "engineering_only"},
        )
        return result
    paths = [
        *Path(__file__).parent.glob("*.py"),
        ROOT / "uv.lock",
        ROOT / "training/cloud/models.py",
        ROOT / "training/cloud/features.py",
        ROOT / "training/cloud/hardware.py",
        ROOT / "training/cloud/data.py",
        ROOT / "training/cloud/engine.py",
        ROOT / "evaluation/baselines/metrics.py",
    ]
    versions = {}
    for name in (
        "torch",
        "numpy",
        "Pillow",
        "regex",
        "unicodedata2",
        "lingua-core",
        "safetensors",
        "transformers",
    ):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    identity = {
        "config": config.model_dump(),
        "bundle_sha256": args.bundle_sha256,
        "provider": args.provider,
        "release_sha256": lock["release_sha256"],
        "evaluation_sha256": lock["evaluation_sha256"],
        "split_sha256": corpus.split_sha256,
        "vocabulary_sha256": hash_value(vocab),
        "approval_sha256": args.approval_sha256,
        "parent_sha256": args.parent_sha256,
        "code_sha256": hash_value(
            {path.relative_to(ROOT).as_posix(): file_hash(path) for path in paths}
        ),
        "environment": versions,
        "hardware": hardware,
        "precision": precision,
    }
    with exclusive(args.output.with_name(args.output.name + ".lock")):
        return fit(adapter, corpus, config, args.output, identity, keys, args.resume)


def evaluate(args):
    from .fit import lineage, measure

    info, weights = bundle_model(args.model_dir, args.model_sha256)
    config = Config.model_validate(info["config"])
    lock = verify_bundle(args.bundle, args.bundle_sha256, args.provider)
    corpus = Corpus(args.bundle, lock, config.language, args.denylist)
    frozen = {
        "language": config.language,
        "partition": "real_test",
        "architecture": config.architecture,
        "training_stage": config.stage,
        "model_sha256": args.model_sha256,
        "evaluation_sha256": lock["evaluation_sha256"],
        "provider": args.provider,
        "device": args.device,
    }
    if not corpus.counts["real_test"]:
        result = {
            **frozen,
            "status": "BLOCKED_DATA",
            "examples": 0,
            "document_groups": 0,
            "reason": "There are zero eligible held-out real lines.",
        }
    else:
        known = set(metadata(checked_file(args.model_dir, info["lineage"])))
        if known & lineage(corpus.select("real_test")):
            raise ValueError("Training provenance overlaps the frozen real test split")
        from .inference import load_recognizer

        result = {
            **frozen,
            **measure(load_recognizer(args, info, weights), corpus, "real_test"),
        }
    args.output.mkdir(parents=True, exist_ok=False)
    report(args.output, [result])
    return result


def main():
    args = arguments()
    try:
        if args.command == "audit":
            result = audit(args)
        elif args.command == "evaluate":
            result = evaluate(args)
        elif args.command == "infer":
            from .inference import predict

            if not 0 <= args.threshold <= 1:
                raise ValueError("Detection threshold must be between 0 and 1")
            result = predict(args)
            if args.output:
                if args.output.exists():
                    raise ValueError("Choose a fresh inference output")
                args.output.parent.mkdir(parents=True, exist_ok=True)
                write_json(args.output, result)
        else:
            result = training(args)
        print(json.dumps(result, ensure_ascii=True, indent=2))
        return 2 if result.get("status") in {"FAILED", "BLOCKED_DATA"} else 0
    except (
        AcquisitionError,
        ImportError,
        sqlite3.Error,
        ValueError,
        RuntimeError,
        OSError,
        KeyError,
    ) as error:
        print(f"OCR: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
