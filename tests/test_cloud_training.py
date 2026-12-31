import json
import zipfile
from pathlib import Path

import pytest

from training.cloud.__main__ import main
from training.cloud.config import TASKS, RunConfig
from training.cloud.data import (
    Dataset,
    dump,
    file_hash,
    hash_value,
    mount,
    verify_bundle,
)
from training.cloud.engine import Experiment
from training.cloud.hardware import Hardware, choose_profile
from training.cloud.smoke import Fixture, LinearFixture, smoke


@pytest.mark.parametrize("task", TASKS)
def test_cpu_smoke_resumes_accumulation_and_exports(task, tmp_path):
    target = tmp_path / task
    result = smoke(task, target)
    assert result["progress"]["updates"] == 3
    assert result["progress"]["examples"] == 11
    assert result["validation"]["examples"] == 4
    assert result["validation"]["engineering_fixture"] is True
    pointer = json.loads((target / "latest.json").read_bytes())
    assert file_hash(target / pointer["file"]) == pointer["sha256"]
    events = [
        json.loads(line) for line in (target / "events.jsonl").read_text().splitlines()
    ]
    assert [event["event"] for event in events].count("restored") == 1
    assert any(
        event["event"] == "micro_batch_reduced" and event["micro_batch"] == 2
        for event in events
    )
    updates = [event for event in events if event["event"] == "update"]
    assert [item["micro_batches"] for item in updates] == [3, 3, 1]
    assert (target / "fixture-model.json").is_file()
    with (target / pointer["file"]).open("ab") as file:
        file.write(b"tampered")
    experiment = Experiment(
        target,
        RunConfig.model_validate(pointer["identity"]["config"]),
        Fixture(task),
        LinearFixture(),
        pointer["identity"],
        2,
    )
    with pytest.raises(ValueError, match="Checkpoint SHA-256"):
        experiment.restore()


def test_interrupted_and_uninterrupted_trajectory_match(tmp_path):
    result = smoke("ocr", tmp_path / "resumed")
    identity = json.loads((tmp_path / "resumed" / "run.json").read_bytes())
    experiment = Experiment(
        tmp_path / "full",
        RunConfig.model_validate(identity["config"]),
        Fixture("ocr"),
        LinearFixture(),
        identity,
        4,
    )
    assert (
        experiment.train({"train": 11, "validation": 4, "test": 4})
        == result["progress"]
    )
    stored = json.loads((tmp_path / "resumed" / "fixture-model.json").read_bytes())
    assert experiment.backend.weight == stored["weight"]


def cloud_fixture(path, *, leak=False):
    scope = path / "lep" / "parallel"
    scope.mkdir(parents=True)
    for split in ("train", "validation", "test"):
        payload = {
            "schema_version": 1,
            "split": split,
            "modality": "parallel",
            "language": "lep",
            "target_language": "eng",
            "cloud_reference": "isolated-fixture",
            "binding": hash_value(split),
            "group_id": "same" if leak else split,
            "tier": "Gold",
            "origin": "authentic",
            "evaluation_reference": "isolated-fixture",
            "source_rights": [{"training_permission": "allowed"}],
            "text": "engineering",
            "translation": "only",
        }
        (scope / f"{split}.jsonl").write_text(dump(payload) + "\n", encoding="utf-8")
    (path / "DATASET_CARD.md").write_text(
        "| lep | parallel | PILOT_READY |", encoding="utf-8"
    )

    def seal():
        return {
            p.relative_to(path).as_posix(): {
                "sha256": file_hash(p),
                "bytes": p.stat().st_size,
            }
            for p in path.rglob("*")
            if p.is_file()
        }

    evaluation = {
        name: value
        for name, value in seal().items()
        if name.endswith(("/test.jsonl", "/validation.jsonl"))
    }
    (path / "evaluation.lock.json").write_text(
        dump({"files": evaluation, "evaluation_sha256": hash_value(evaluation)}),
        encoding="utf-8",
    )
    lock = {
        "schema_version": 1,
        "provider": "kaggle",
        "authorization_reference": "isolated-fixture",
        "release_sha256": "1" * 64,
        "files": seal(),
        "evaluation_sha256": hash_value(evaluation),
    }
    lock["bundle_sha256"] = hash_value(lock)
    (path / "cloud.lock.json").write_text(dump(lock), encoding="utf-8")
    return lock["bundle_sha256"]


def test_verify_mount_holdouts_and_provider_scope(tmp_path):
    cloud = tmp_path / "cloud"
    expected = cloud_fixture(cloud)
    archive_path = tmp_path / "bundle.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        for file in cloud.rglob("*"):
            if file.is_file():
                archive.write(file, file.relative_to(cloud).as_posix())
    output = tmp_path / "mounted"
    lock = mount(archive_path, output, expected, "kaggle", file_hash(archive_path), 1)
    cfg = RunConfig(task="mt", language="lep", target_language="eng")
    dataset = Dataset(output, lock, cfg)
    assert dataset.validate() == {"train": 1, "validation": 1, "test": 1}
    assert dataset.ready()
    with pytest.raises(ValueError, match="provider approval"):
        verify_bundle(output, expected, "colab")
    (output / "lep" / "parallel" / "test.jsonl").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Integrity check failed"):
        verify_bundle(output, expected, "kaggle")


def test_rejects_leakage_and_withdrawal(tmp_path):
    cloud = tmp_path / "cloud"
    expected = cloud_fixture(cloud, leak=True)
    cfg = RunConfig(task="mt", language="lep", target_language="eng")
    lock = verify_bundle(cloud, expected, "kaggle")
    with pytest.raises(ValueError, match="crosses frozen splits"):
        Dataset(cloud, lock, cfg).validate()
    denylist = tmp_path / "withdrawn.jsonl"
    denylist.write_text(
        dump({"binding": hash_value("test"), "withdrawn": True}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="withdrawn material"):
        Dataset(cloud, lock, cfg, denylist).validate()


def test_hardware_profile_does_not_depend_on_gpu_model_name():
    config = RunConfig(task="ocr", language="lep", target_batch=7, micro_batch_cap=4)
    assert choose_profile(config, Hardware("cpu", "test", free_mib=1024)) == ("tiny", 2)
    assert choose_profile(config, Hardware("cpu", "test", free_mib=4096)) == (
        "small",
        4,
    )
    assert choose_profile(config, Hardware("cpu", "test", free_mib=9325)) == ("base", 4)
    with pytest.raises(ValueError, match="Insufficient free GPU memory"):
        choose_profile(config, Hardware("cpu", "test", free_mib=500))


def test_notebooks_are_wrappers_with_execution_off():
    root = Path(__file__).resolve().parents[1]
    for task in TASKS:
        document = json.loads((root / "notebooks" / f"{task}.ipynb").read_bytes())
        assert document["nbformat"] == 4
        for cell in (item for item in document["cells"] if item["cell_type"] == "code"):
            body = "".join(cell["source"])
            compile(body, f"{task}.ipynb", "exec")
            assert cell["execution_count"] is None and not cell["outputs"]
        source = "".join("".join(c["source"]) for c in document["cells"])
        assert all(
            flag + " = False" in source
            for flag in ("RUN_TRAINING", "RUN_EVALUATION", "RUN_EXPORT")
        )


def test_real_training_requires_explicit_authorization(tmp_path, capsys):
    missing = str(tmp_path / "not-created")
    assert (
        main(
            [
                "train",
                "--config",
                missing,
                "--dataset",
                missing,
                "--provider",
                "kaggle",
                "--expected",
                "0" * 64,
                "--run-dir",
                missing,
            ]
        )
        == 1
    )
    assert "explicit --authorize" in capsys.readouterr().err
    assert not Path(missing).exists()
