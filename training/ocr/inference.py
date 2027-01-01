"""Decode one line or deskew and recognize a page using PaddleOCR regions."""

import numpy as np

from .artifacts import approved_snapshot, bundle_model
from .config import Config
from .decoding import Lexicon
from .images import crop_quad, deskew, ordered, page_image, quads


def load_recognizer(args, info, weights):
    from safetensors.torch import load_file

    from .runtime import CTC, TrOCR

    config = Config.model_validate(info["config"])
    if config.architecture == "ctc":
        adapter = CTC(config, args.device, info["vocabulary"])
    else:
        approved_snapshot(
            args.snapshot, args.approval, args.approval_sha256, "trocr-adaptation"
        )
        if args.approval_sha256 != info["run"]["approval_sha256"]:
            raise ValueError(
                "Use the same TrOCR processor snapshot approved for training"
            )
        adapter = TrOCR(config, args.device, args.snapshot)
    adapter.model.load_state_dict(load_file(weights))
    adapter.model.eval()
    return adapter


def predict(args):
    info, weights = bundle_model(args.model_dir, args.model_sha256)
    adapter = load_recognizer(args, info, weights)
    config = adapter.config
    lexicon = (
        Lexicon(args.lexicon, args.lexicon_sha256, config.language)
        if args.lexicon
        else None
    )
    image = page_image(args.image, args.page_number)

    def read(region):
        raw, score = adapter.predict(region)
        return {
            "raw_text": raw,
            "suggested_text": lexicon.suggest(raw, score) if lexicon else raw,
            "confidence": score,
            "confidence_type": "uncalibrated_geometric_mean",
        }

    if not args.page:
        return {"mode": "line", "language": config.language, "result": read(image)}
    image, angle = deskew(image)
    if tuple(sorted(set(args.columns))) != tuple(args.columns) or any(
        not 0 < x < image.width for x in args.columns
    ):
        raise ValueError("Column boundaries must increase within the deskewed image")
    if args.detections:
        from training.cloud.data import metadata

        payload = metadata(args.detections)
    else:
        import os

        approval = approved_snapshot(
            args.detector,
            args.detector_approval,
            args.detector_sha256,
            "paddle-text-detection",
        )
        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        from paddleocr import TextDetection

        model = TextDetection(
            model_name=approval["model"],
            model_dir=str(args.detector),
            device="cpu",
            cpu_threads=1,
        )
        pixels = np.asarray(image.convert("RGB"))[:, :, ::-1].copy()
        payload = next(iter(model.predict(pixels, batch_size=1)))
    lines = [
        {
            "polygon": polygon,
            "detection_confidence": score,
            **read(crop_quad(image, polygon)),
        }
        for polygon, score in ordered(
            quads(payload, image.size, args.threshold), args.columns, args.right_to_left
        )
    ]
    return {
        "mode": "page",
        "language": config.language,
        "deskew_degrees": angle,
        "coordinates": "deskewed_image_pixels",
        "lines": lines,
    }
