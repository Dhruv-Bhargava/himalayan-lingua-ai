"""Dependency-light numerical fixtures for local training lifecycle tests."""

import json
from pathlib import Path

from .config import RunConfig
from .data import hash_value
from .engine import BatchTooLarge, Experiment, write_json


class Fixture:
    def __init__(self, task):
        axis = {"ocr": 2, "asr": 3, "mt": 4, "tts": 5}[task]
        self.splits = {
            name: [
                {"x": (index + axis) / 25, "y": (index + axis) / 50} for index in points
            ]
            for name, points in {
                "train": range(11),
                "validation": range(11, 15),
                "test": range(15, 19),
            }.items()
        }

    def select(self, split):
        yield from self.splits[split]


class LinearFixture:
    suffix = ".json"

    def __init__(self):
        self.hardware = {"device": "cpu", "backend": "stdlib engineering fixture"}
        self.weight, self.gradient, self.steps = 0.0, 0.0, 0

    def reset_gradient(self):
        self.gradient = 0.0

    def rng_state(self):
        return None

    def set_rng_state(self, _):
        pass

    def release_memory(self):
        pass

    def peak_memory(self):
        return None

    def checkpoint_reserve(self):
        return 4096

    def accumulate(self, micro, denominator):
        if len(micro) > 2:
            raise BatchTooLarge()
        loss = 0.0
        for row in micro:
            residual = self.weight * row["x"] - row["y"]
            loss += residual**2
            self.gradient += 2 * residual * row["x"] / denominator
        return loss

    def apply_gradient(self):
        self.weight -= 0.4 / (1 + 0.05 * self.steps) * self.gradient
        self.steps += 1
        return True

    def save(self, path):
        write_json(path, {"weight": self.weight, "optimizer_steps": self.steps})

    def load(self, path):
        data = json.loads(Path(path).read_bytes())
        self.weight, self.steps = data["weight"], data["optimizer_steps"]

    def evaluate(self, stream):
        losses = [(self.weight * row["x"] - row["y"]) ** 2 for row in stream]
        return {
            "examples": len(losses),
            "fixture_mse": sum(losses) / len(losses),
            "engineering_fixture": True,
        }


def smoke(task, output):
    data = Fixture(task)
    counts = {name: len(rows) for name, rows in data.splits.items()}
    config = RunConfig(
        task=task,
        language="lep",
        target_language="eng" if task == "mt" else None,
        target_batch=5,
        max_updates=3,
        checkpoint_every=1,
        epochs=2,
    )
    identity = {
        "schema_version": 1,
        "engineering_fixture": True,
        "task": task,
        "config": config.model_dump(),
        "dataset_sha256": hash_value(data.splits),
        "evaluation_sha256": hash_value(
            [data.splits["validation"], data.splits["test"]]
        ),
    }
    first = Experiment(output, config, data, LinearFixture(), identity, 4)
    first.train(counts, stop_after=1)
    resumed = Experiment(output, config, data, LinearFixture(), identity, 4)
    progress = resumed.train(counts, resume=True)
    metrics = resumed.evaluate("validation")
    model = output / "fixture-model.json"
    resumed.backend.save(model)
    return {
        "task": task,
        "device": "cpu",
        "engineering_fixture": True,
        "progress": progress,
        "validation": metrics,
    }
