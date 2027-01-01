"""Bounded cloud training, resumable optimizer state and evaluation."""

import math
import os
import random
import time
from itertools import islice
from tempfile import NamedTemporaryFile

from evaluation.baselines.metrics import Recognition, latency_summary, normalize
from evaluation.baselines.report import event
from evaluation.baselines.runner import memory_sample
from training.cloud.data import hash_value, metadata, require_space
from training.cloud.engine import batches, shuffled, write_json

from .artifacts import checked_file, receipt, report
from .images import line_image


def vocabulary(corpus, partition, previous=()):
    chars = set(previous[2:])
    for row in corpus.select(partition):
        chars.update(normalize(row["text"]))
        if len(chars) > 4094:
            raise ValueError(
                "OCR training vocabulary exceeds its configured inventory limit"
            )
    return ["<blank>", "<unknown>", *sorted(chars)]


def lineage(rows):
    keys = set()
    for row in rows:
        keys.update(
            [
                row["binding"],
                row["group_id"],
                row["media"]["sha256"],
                hash_value(["normalized-ocr-label", normalize(row["text"])]),
                *(
                    key
                    for family in row.get("group_keys", {}).values()
                    for key in family
                ),
            ]
        )
        if len(keys) > 500_000:
            raise ValueError("Training provenance exceeds the supported index size")
    return keys


def avoid_overlap(corpus, training_keys):
    for split in (
        "real_validation",
        "real_test",
        "synthetic_validation",
        "synthetic_test",
    ):
        if training_keys & lineage(corpus.select(split)):
            raise ValueError(
                "Earlier training provenance overlaps the current OCR holdout"
            )


def measure(adapter, corpus, partition):
    import torch

    errors = Recognition()
    durations = []
    unknown = 0
    adapter.model.eval()
    if not corpus.counts[partition]:
        return {
            "partition": partition,
            "status": "BLOCKED_DATA",
            "examples": 0,
            "document_groups": 0,
            "reason": "There are zero eligible held-out lines.",
        }
    with memory_sample() as memory:
        for row in corpus.select(partition):
            start = time.perf_counter()
            raw, _ = adapter.predict(line_image(corpus.root, row))
            if adapter.device.startswith("cuda"):
                torch.cuda.synchronize(adapter.device)
            durations.append(time.perf_counter() - start)
            errors.add(row["text"], raw)
            unknown += adapter.missing(row["text"])
    return {
        "partition": partition,
        "status": "MEASURED",
        "examples": len(durations),
        "document_groups": corpus.group_counts[partition],
        "reference_codepoints_uncovered": unknown,
        **errors.result(),
        **latency_summary(durations),
        **memory,
        "peak_cuda_bytes": torch.cuda.max_memory_allocated(adapter.device)
        if adapter.device.startswith("cuda")
        else None,
    }


def atomic_binary(output, writer):
    with NamedTemporaryFile(dir=output.parent, delete=False) as scratch:
        temp = output.with_name(os.path.basename(scratch.name))
    try:
        writer(temp)
        with temp.open("r+b") as stream:
            os.fsync(stream.fileno())
        os.replace(temp, output)
    finally:
        temp.unlink(missing_ok=True)


def fit(adapter, corpus, config, output, identity, training_keys, resume=False):
    import torch
    from safetensors.torch import save_file

    precision = identity["precision"]
    cuda = adapter.device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(precision)
    trainable = [param for param in adapter.model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=config.learning_rate)
    state = {
        "epoch": 0,
        "offset": 0,
        "steps": 0,
        "attempts": 0,
        "stale": 0,
        "best": None,
        "best_weights": None,
        "done": False,
    }
    partition = f"{config.stage}_train"
    valid = f"{config.stage}_validation"
    model_bytes = sum(p.numel() * p.element_size() for p in adapter.model.parameters())

    def save_weights(path):
        atomic_binary(
            path,
            lambda temp: save_file(
                {
                    name: tensor.detach().cpu().contiguous()
                    for name, tensor in adapter.model.state_dict().items()
                },
                temp,
            ),
        )
        return receipt(path)

    def snapshot():
        latest = output / "latest.json"
        previous = metadata(latest)["checkpoint"] if latest.exists() else None
        destination = (
            output / f"checkpoint-{state['epoch']:03d}-{state['attempts']:07d}.pt"
        )
        require_space(output, 4 * model_bytes)
        atomic_binary(
            destination,
            lambda temp: torch.save(
                {
                    "model": adapter.model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict(),
                    "cpu_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(adapter.device)
                    if cuda
                    else None,
                },
                temp,
            ),
        )
        write_json(
            latest,
            {"identity": identity, "state": state, "checkpoint": receipt(destination)},
        )
        if previous and previous["path"] != destination.name:
            checked_file(output, previous).unlink()

    if resume:
        record = metadata(output / "latest.json")
        if metadata(output / "run.json") != identity or record["identity"] != identity:
            raise ValueError(
                "Recovery requires the same model, inputs, software and configuration"
            )
        payload = torch.load(
            checked_file(output, record["checkpoint"]),
            map_location="cpu",
            weights_only=True,
        )
        state = record["state"]
        adapter.model.load_state_dict(payload["model"])
        optimizer.load_state_dict(payload["optimizer"])
        scaler.load_state_dict(payload["scaler"])
        torch.set_rng_state(payload["cpu_rng"])
        if cuda:
            torch.cuda.set_rng_state(payload["cuda_rng"], adapter.device)
        event(output, "resumed", epoch=state["epoch"], steps=state["steps"])
    else:
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / "run.json", identity)
        snapshot()

    while not state["done"]:
        stream = shuffled(corpus.select(partition), config.seed + state["epoch"])
        for group in batches(islice(stream, state["offset"], None), config.batch):
            adapter.model.train()
            optimizer.zero_grad(set_to_none=True)
            total_loss = 0.0
            for micro in batches(group, min(config.micro_batch, config.batch)):
                images = [line_image(corpus.root, row) for row in micro]
                with torch.autocast("cuda", dtype=dtype, enabled=dtype is not None):
                    loss = adapter.loss(images, [row["text"] for row in micro]) / len(
                        group
                    )
                loss_number = loss.detach().item()
                if not math.isfinite(loss_number):
                    raise ValueError("Non-finite OCR training loss")
                total_loss += loss_number
                scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(
                trainable, 1.0, error_if_nonfinite=not scaler.is_enabled()
            )
            before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            state["offset"] += len(group)
            state["attempts"] += 1
            state["steps"] += int(scaler.get_scale() >= before)
            event(
                output,
                "update",
                epoch=state["epoch"],
                steps=state["steps"],
                loss=total_loss,
                gradient_norm=norm.item() if torch.isfinite(norm) else None,
            )
            if state["attempts"] % config.checkpoint_every == 0:
                snapshot()
        if state["steps"] == 0:
            raise ValueError("OCR training completed no optimizer steps")
        validation = measure(adapter, corpus, valid)
        improved = state["best"] is None or validation["cer"] < state["best"]
        if improved:
            require_space(output, model_bytes)
            state["best_weights"] = save_weights(
                output / f"best-{state['epoch']:03d}.safetensors"
            )
            state["best"], state["stale"] = validation["cer"], 0
        else:
            state["stale"] += 1
        event(
            output, "validated", epoch=state["epoch"], improved=improved, **validation
        )
        state["epoch"] += 1
        state["offset"] = 0
        state["done"] = (
            state["epoch"] >= config.epochs or state["stale"] >= config.patience
        )
        snapshot()
        if state["done"]:
            event(
                output,
                "stopped",
                reason="early_stopping"
                if state["stale"] >= config.patience
                else "epoch_limit",
                epoch=state["epoch"],
                updates=state["steps"],
            )
        for file in output.glob("best-*.safetensors"):
            if file.name != state["best_weights"]["path"]:
                file.unlink()

    from safetensors.torch import load_file

    weights = checked_file(output, state["best_weights"])
    adapter.model.load_state_dict(load_file(weights))
    rows = [
        {
            "language": config.language,
            "architecture": config.architecture,
            "training_stage": config.stage,
            "evaluation_sha256": identity["evaluation_sha256"],
            "split_sha256": identity["split_sha256"],
            "provider": identity["provider"],
            "hardware": identity["hardware"],
            **measure(adapter, corpus, split),
        }
        for split in ("synthetic_test", "real_test")
    ]
    report(output, rows)
    write_json(output / "lineage.json", sorted(training_keys))
    info = {
        "schema_version": 1,
        "status": "TRAINING_COMPLETED",
        "weights": state["best_weights"],
        "lineage": receipt(output / "lineage.json"),
        "config": config.model_dump(),
        "vocabulary": getattr(adapter, "vocabulary", None),
        "run": identity,
        "updates": state["steps"],
        "epochs": state["epoch"],
        "selection": valid,
        "distribution": "private only, subject to source and checkpoint terms",
    }
    (output / "MODEL_CARD.md").write_text(
        f"# {config.language} OCR · {config.architecture}\n\n"
        f"Completed {state['steps']} optimizer steps. Stage `{config.stage}`. "
        f"Checkpoint selected by CER on `{valid}`. See the separate synthetic and real benchmark rows.\n\n"
        "Line recognition depends on region quality. Confidence is an uncalibrated model score. "
        "Keep artifacts private under the source and checkpoint terms.\n",
        encoding="utf-8",
    )
    write_json(output / "model.json", info)
    event(output, "training_completed", model=receipt(output / "model.json"))
    return receipt(output / "model.json")


def initialize(torch, seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(1)
    # CTC CUDA backwards may use a nondeterministic kernel.
    torch.backends.cudnn.benchmark = False


def overfit(adapter, images, texts, steps=100):
    import torch

    adapter.model.train()
    opt = torch.optim.AdamW(adapter.model.parameters(), lr=0.004)
    first = final = None
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = adapter.loss(images, texts) / len(images)
        final = loss.detach().item()
        if not math.isfinite(final):
            raise ValueError("Overfit check produced a non-finite loss")
        if first is None:
            first = final
        loss.backward()
        opt.step()
        adapter.model.eval()
        predictions = [adapter.predict(image)[0] for image in images]
        if predictions == [normalize(text) for text in texts]:
            return {
                "status": "PASSED",
                "steps": step + 1,
                "initial_loss": first,
                "final_loss": final,
            }
        adapter.model.train()
    return {
        "status": "FAILED",
        "steps": steps,
        "initial_loss": first,
        "final_loss": final,
    }
