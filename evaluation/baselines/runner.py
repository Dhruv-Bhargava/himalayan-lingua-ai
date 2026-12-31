"""Run benchmark inference or score blinded TTS judgments on an unchanged holdout."""

import json
import math
import platform
import secrets
import threading
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from training.cloud.data import dump, file_hash, hash_value, rows
from training.cloud.engine import write_json

from .adapters import GeneratedAudio, create_adapter, verify_weights
from .contracts import Rating, Term
from .metrics import Recognition, Translation, latency_summary, listening
from .report import event, export


@contextmanager
def memory_sample(interval=0.025):
    import psutil

    process = psutil.Process()
    stop = threading.Event()

    def measure():
        usage = process.memory_info().rss
        for child in process.children(recursive=True):
            try:
                usage += child.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return usage

    base = measure()
    state = {
        "rss_baseline_bytes": base,
        "rss_peak_bytes": base,
        "rss_sample_interval_ms": interval * 1000,
    }

    def track():
        while not stop.wait(interval):
            state["rss_peak_bytes"] = max(state["rss_peak_bytes"], measure())

    worker = threading.Thread(target=track, daemon=True)
    worker.start()
    try:
        yield state
    finally:
        stop.set()
        worker.join()
        state["rss_peak_bytes"] = max(state["rss_peak_bytes"], measure())
        state["rss_delta_bytes"] = state["rss_peak_bytes"] - base


def load_terms(path, expected):
    output = defaultdict(list)
    if not path:
        return output
    if not expected or file_hash(path) != expected:
        raise ValueError(
            "Terminology annotations need an independently recorded SHA-256"
        )
    entries = set()
    for raw in rows(path):
        item = Term.model_validate(raw)
        key = (item.binding, item.source.strip().casefold())
        if key in entries or len(entries) >= 50000:
            raise ValueError(
                "Terminology file contains a duplicate or exceeds the record limit"
            )
        entries.add(key)
        output[item.binding].append(item)
    return output


def execute(model, planned, benchmark, config, adapter_factory=create_adapter):
    directory = config.output
    details = dict(planned)
    details["experiment"] = {
        "device": config.device,
        "seed": config.seed,
        "batch_size": 1,
        "warmup_examples": int(config.warmup),
        "host": platform.platform(),
        "terminology_sha256": config.terms_sha256,
    }
    if (
        details["status"] == "READY_TO_RUN"
        and config.device == "cpu"
        and model.placement == "cuda"
    ):
        details.update(
            status="BLOCKED_HARDWARE",
            reason="This checkpoint is assigned to an authorized cloud CUDA runtime.",
        )
    if details["status"] == "READY_TO_RUN" and details["available_examples"] > 50000:
        details.update(
            status="BLOCKED_LIMIT",
            reason="This runner accepts up to 50,000 examples per frozen split.",
        )
    if details["status"] == "READY_TO_RUN":
        try:
            verify_weights(model, config.weights)
        except (OSError, ValueError):
            details.update(
                status="BLOCKED_WEIGHTS",
                reason="The exact publisher-verified files were not staged.",
            )
    directory.mkdir(parents=True, exist_ok=False)
    event(
        directory,
        "preflight",
        status=details["status"],
        evaluation_sha256=details["evaluation_sha256"],
    )
    if details["status"] != "READY_TO_RUN":
        export(directory, [details])
        return details
    metrics = Translation(config.target) if model.task == "mt" else Recognition()
    durations = []
    attempted = successes = failures = char_count = unknown = 0
    generated_seconds = 0.0
    seen = set()
    audio = directory / "listening"
    queue = []
    if model.task == "tts":
        audio.mkdir()
        salt = secrets.token_hex(16)
    try:
        terms = (
            load_terms(config.terms, config.terms_sha256) if model.task == "mt" else {}
        )
        with (
            TemporaryDirectory(prefix="hla-baseline-") as work,
            memory_sample() as memory,
        ):
            start = time.perf_counter()
            adapter = adapter_factory(
                model,
                config.weights,
                config.language,
                config.target,
                config.device,
                config.seed,
                Path(work),
            )
            adapter.sync()
            load_s = time.perf_counter() - start
            if config.warmup:
                first = next(
                    benchmark.select(
                        model.task, config.language, config.split, config.target
                    )
                )
                adapter.infer(first, benchmark.root)
                adapter.sync()
            for row in benchmark.select(
                model.task, config.language, config.split, config.target
            ):
                attempted += 1
                if row["binding"] in seen:
                    raise ValueError("Duplicate benchmark binding")
                seen.add(row["binding"])
                began = time.perf_counter()
                try:
                    prediction = adapter.infer(row, benchmark.root)
                    adapter.sync()
                    elapsed = time.perf_counter() - began
                    if not math.isfinite(elapsed):
                        raise ValueError("Invalid inference wall time")
                    if model.task == "tts":
                        if not isinstance(prediction, GeneratedAudio):
                            raise ValueError("TTS adapter did not return audio")
                        clip = hash_value([salt, row["binding"]])
                        path = audio / f"{clip}.wav"
                        generated_seconds += prediction.save(path)
                        checksum = file_hash(path)
                        queue.append(
                            {
                                "clip_id": clip,
                                "audio_sha256": checksum,
                                "binding": row["binding"],
                            }
                        )
                    elif model.task == "mt":
                        metrics.add(
                            row["translation"],
                            prediction,
                            row["text"],
                            terms.pop(row["binding"], []),
                        )
                    else:
                        metrics.add(row["text"], prediction)
                    if hasattr(adapter, "characters"):
                        slots, misses = adapter.characters(row["text"])
                        char_count += slots
                        unknown += misses
                except (ValueError, RuntimeError, OSError) as error:
                    failures += 1
                    event(
                        directory,
                        "sample_failed",
                        binding=row["binding"],
                        error_type=type(error).__name__,
                    )
                    # Model-device failures can leave a device context unusable.
                    if isinstance(error, RuntimeError):
                        break
                    continue
                successes += 1
                durations.append(elapsed)
                event(directory, "sample", binding=row["binding"], wall_seconds=elapsed)
            gpu = adapter.gpu_memory()
            details["experiment"]["hardware"] = adapter.hardware
        perf = latency_summary(durations) or {}
        timed = perf.get("total_timed_seconds", 0)
        details["performance"] = {
            **perf,
            **memory,
            "gpu": gpu,
            "load_seconds": load_s,
            "attempted_examples": attempted,
            "failed_examples": failures,
            "real_time_factor": None,
        }
        if failures or successes != details["available_examples"] or terms:
            details.update(
                status="INCOMPLETE",
                reason="The selected frozen split was not scored completely. Check the run events.",
            )
        elif model.task == "tts":
            details.update(
                status="AWAITING_HUMAN",
                reason="Audio generated. Blinded transcription and MOS judgments are pending.",
                generated_examples=successes,
            )
            write_json(
                directory / "listening-map.json",
                {
                    "evaluation_sha256": details["evaluation_sha256"],
                    "clips": queue,
                },
            )
            with (audio / "queue.jsonl").open("w", encoding="utf-8") as stream:
                for row in sorted(queue, key=lambda item: item["clip_id"]):
                    stream.write(
                        dump(
                            {
                                "clip_id": row["clip_id"],
                                "audio_sha256": row["audio_sha256"],
                                "file": f"{row['clip_id']}.wav",
                            }
                        )
                        + "\n"
                    )
            if timed and generated_seconds:
                details["performance"]["real_time_factor"] = timed / generated_seconds
        else:
            details.update(
                status="MEASURED",
                reason="The complete frozen split was evaluated.",
                evaluated_examples=successes,
                metrics=metrics.result(),
            )
            if model.task == "asr" and timed and details["reference_audio_seconds"]:
                details["performance"]["real_time_factor"] = (
                    timed / details["reference_audio_seconds"]
                )
        if char_count:
            details["tokenizer_observation"] = {
                "reference_nonspace_codepoints": char_count,
                "unknown_codepoints": unknown,
            }
    except ImportError as error:
        details.update(
            status="BLOCKED_RUNTIME",
            reason="The selected model runtime is unavailable.",
        )
        event(directory, "error", error_type=type(error).__name__)
    except (RuntimeError, OSError, ValueError, KeyError, StopIteration) as error:
        details.update(
            status="ERROR",
            reason=f"Benchmark stopped before a comparable score ({type(error).__name__}).",
        )
        event(directory, "error", error_type=type(error).__name__)
    event(directory, "finished", status=details["status"], completed=successes)
    export(directory, [details])
    return details


def score_tts(run, directory, benchmark, ratings_path):
    payload = json.loads((run / "benchmark.json").read_bytes())["results"]
    (record,) = payload
    if record["status"] != "AWAITING_HUMAN" or any(
        record[key] != value for key, value in benchmark.identity.items()
    ):
        raise ValueError("TTS run does not match this frozen benchmark")
    mapping = json.loads((run / "listening-map.json").read_bytes())
    if mapping["evaluation_sha256"] != record["evaluation_sha256"]:
        raise ValueError("Listening reference identity mismatch")
    by_binding = {row["binding"]: row for row in mapping["clips"]}
    if len(by_binding) != record["available_examples"]:
        raise ValueError("Unexpected listening map size")
    references, checksums = {}, {}
    for example in benchmark.select("tts", record["language"], record["split"]):
        pair = by_binding[example["binding"]]
        clip = pair["clip_id"]
        if (
            len(clip) != 64
            or not all(ch in "0123456789abcdef" for ch in clip)
            or file_hash(run / "listening" / f"{clip}.wav") != pair["audio_sha256"]
        ):
            raise ValueError("Listening clip has changed")
        references[clip] = example["text"]
        checksums[clip] = pair["audio_sha256"]
    metrics = listening(
        references,
        (Rating.model_validate(row) for row in rows(ratings_path)),
        checksums,
    )
    record["listening_progress"] = {
        key: metrics[key]
        for key in ("clips", "clips_with_two_raters", "judgments", "complete")
    }
    if metrics["complete"]:
        record.update(
            status="MEASURED",
            reason="Blinded MOS and intelligibility review is complete.",
            metrics=metrics,
            evaluated_examples=record["available_examples"],
        )
    record["ratings_sha256"] = file_hash(ratings_path)
    directory.mkdir(parents=True, exist_ok=False)
    event(
        directory,
        "listening_scored",
        status=record["status"],
        judgments=metrics["judgments"],
    )
    export(directory, [record])
    return record
