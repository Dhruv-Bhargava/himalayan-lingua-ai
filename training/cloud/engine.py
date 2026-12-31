"""Checkpointed experiment loop shared by CUDA runs and CPU engineering tests."""

import itertools
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

from .data import dump, file_hash, metadata, relative_file, require_space


class BatchTooLarge(RuntimeError):
    pass


@dataclass
class Progress:
    epoch: int = 0
    offset: int = 0
    updates: int = 0
    attempts: int = 0
    examples: int = 0


def write_json(path, value):
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", delete=False, dir=path.parent
    ) as scratch:
        temp = Path(scratch.name)
        try:
            scratch.write(dump(value) + "\n")
            scratch.flush()
            os.fsync(scratch.fileno())
            scratch.close()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def batches(stream, count):
    stream = iter(stream)
    while chunk := list(itertools.islice(stream, count)):
        yield chunk


def shuffled(stream, seed):
    rng = random.Random(seed)
    for block in batches(stream, 256):
        rng.shuffle(block)
        yield from block


def checkpoint_info(directory):
    return metadata(directory / "latest.json")


class Experiment:
    def __init__(self, directory, config, dataset, backend, identity, micro):
        self.directory = directory
        self.config, self.dataset, self.backend = config, dataset, backend
        self.identity, self.micro = identity, micro
        self.state = Progress()

    def event(self, name, **values):
        with (self.directory / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(
                dump({"event": name, "time_unix": time.time(), **values}) + "\n"
            )

    def save(self):
        name = f"checkpoint-{self.state.attempts:07d}{self.backend.suffix}"
        target = self.directory / name
        if not target.exists():
            require_space(self.directory, self.backend.checkpoint_reserve())
            with NamedTemporaryFile(delete=False, dir=self.directory) as scratch:
                path = Path(scratch.name)
            try:
                self.backend.save(path)
                with path.open("r+b") as stream:
                    os.fsync(stream.fileno())
                os.replace(path, target)
            finally:
                path.unlink(missing_ok=True)
        write_json(
            self.directory / "latest.json",
            {
                "schema_version": 1,
                "file": name,
                "sha256": file_hash(target),
                "bytes": target.stat().st_size,
                "identity": self.identity,
                "progress": asdict(self.state),
                "micro_batch": self.micro,
            },
        )
        self.event("checkpoint", file=name, updates=self.state.updates)

    def restore(self):
        if metadata(self.directory / "run.json") != self.identity:
            raise ValueError(
                "Run identity differs from the verified configuration, code, dataset or model profile"
            )
        entry = checkpoint_info(self.directory)
        if entry.get("schema_version") != 1 or entry.get("identity") != self.identity:
            raise ValueError("Checkpoint identity mismatch")
        path = relative_file(self.directory, entry["file"])
        if path.stat().st_size != entry["bytes"] or file_hash(path) != entry["sha256"]:
            raise ValueError("Checkpoint SHA-256 verification failed")
        self.state = Progress(**entry["progress"])
        self.micro = min(self.micro, entry["micro_batch"])
        self.backend.load(path)
        self.event("restored", **asdict(self.state))

    def update(self, group):
        rng = self.backend.rng_state()
        while True:
            self.backend.reset_gradient()
            total = 0.0
            try:
                for micro in batches(group, self.micro):
                    total += self.backend.accumulate(micro, len(group))
            except BatchTooLarge:
                self.backend.reset_gradient()
                self.backend.set_rng_state(rng)
                self.backend.release_memory()
                if self.micro <= 1:
                    raise ValueError(
                        "A single example exceeds available GPU memory. Use a smaller profile or shorter inputs."
                    ) from None
                self.micro = max(1, self.micro // 2)
                self.event("micro_batch_reduced", micro_batch=self.micro)
                continue
            if not math.isfinite(total):
                raise ValueError("Training produced a non-finite loss")
            # Never retry a partially executed optimizer step after an OOM.
            return total / len(group), self.backend.apply_gradient()

    def train(self, counts, *, resume=False, stop_after=None):
        if resume:
            self.restore()
        else:
            self.directory.mkdir(parents=True, exist_ok=False)
            write_json(self.directory / "run.json", self.identity)
            self.event(
                "started",
                counts=counts,
                micro_batch=self.micro,
                hardware=self.backend.hardware,
            )
            self.save()
        limit = min(self.config.max_updates, stop_after or self.config.max_updates)
        try:
            while self.state.epoch < self.config.epochs and self.state.updates < limit:
                stream = shuffled(
                    self.dataset.select("train"), self.config.seed + self.state.epoch
                )
                stream = itertools.islice(stream, self.state.offset, None)
                for group in batches(stream, self.config.target_batch):
                    start = time.monotonic()
                    loss, stepped = self.update(group)
                    self.state.offset += len(group)
                    self.state.examples += len(group)
                    self.state.attempts += 1
                    self.state.updates += int(stepped)
                    self.event(
                        "update",
                        **asdict(self.state),
                        mean_loss=loss,
                        optimizer_step=stepped,
                        micro_batch=self.micro,
                        micro_batches=math.ceil(len(group) / self.micro),
                        wall_seconds=time.monotonic() - start,
                        peak_gpu_mib=self.backend.peak_memory(),
                    )
                    if self.state.attempts % self.config.checkpoint_every == 0:
                        self.save()
                    if self.state.updates >= limit:
                        break
                else:
                    self.state.epoch += 1
                    self.state.offset = 0
            self.save()
            self.event("training_window_finished", **asdict(self.state))
            return asdict(self.state)
        except Exception as error:
            self.event("failed", error_type=type(error).__name__, **asdict(self.state))
            raise

    def evaluate(self, split):
        started = time.monotonic()
        result = self.backend.evaluate(self.dataset.select(split))
        result.update(
            split=split,
            updates=self.state.updates,
            evaluation_sha256=self.identity["evaluation_sha256"],
            hardware=self.backend.hardware,
            wall_seconds=time.monotonic() - started,
            peak_gpu_mib=self.backend.peak_memory(),
        )
        write_json(self.directory / f"evaluation-{split}.json", result)
        self.event("evaluated", split=split, examples=result["examples"])
        return result
