"""Bounded page preparation, PaddleOCR quadrilaterals and line extraction."""

from math import dist, isfinite

import numpy as np
from PIL import Image, ImageOps

from training.cloud.features import OCR_HEIGHT, load_image


def page_image(path, page=None):
    return load_image(path, {"page": page})


def deskew(image, limit=5):
    # Select a small rotation only when the horizontal ink projection improves.
    image = image.convert("L")
    probe = image.copy()
    probe.thumbnail((800, 800))
    cut = max(0, min(40, min(probe.size) // 12))
    if cut == 0:
        return image, 0.0
    scores = []
    for half in range(-2 * limit, 2 * limit + 1):
        angle = half / 2
        test = probe.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=255)
        ink = np.asarray(test)[cut:-cut, cut:-cut] < 170
        projection = ink.mean(axis=1)
        scores.append((float(projection.var()), -abs(angle), angle))
    best, _, angle = max(scores)
    if best <= scores[2 * limit][0] * 1.10 + 1e-6:
        return image, 0.0
    return image.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=255), angle


def quads(payload, size, threshold=0.35):
    """Validate PaddleOCR dt_polys and dt_scores in deskewed image pixels."""
    entry = payload.get("res", payload)
    polygons, scores = entry["dt_polys"], entry["dt_scores"]
    if len(polygons) != len(scores) or len(scores) > 512:
        raise ValueError("Invalid PaddleOCR detection array lengths")
    for polygon, raw_score in zip(polygons, scores, strict=True):
        score = float(raw_score)
        if not isfinite(score) or not 0 <= score <= 1 or len(polygon) != 4:
            raise ValueError("Invalid text detection score or quadrilateral")
        if score < threshold:
            continue
        points = [(float(x), float(y)) for x, y in polygon]
        if (
            any(not (0 <= x <= size[0] and 0 <= y <= size[1]) for x, y in points)
            or len(set(points)) != 4
        ):
            raise ValueError("Text detection polygon is outside the deskewed image")
        top = sorted(sorted(points, key=lambda p: p[1])[:2])
        bottom = sorted(sorted(points, key=lambda p: p[1])[2:])
        tl, tr, br, bl = top[0], top[1], bottom[1], bottom[0]
        corners = [tl, tr, br, bl]
        area = sum(
            x1 * y2 - x2 * y1
            for (x1, y1), (x2, y2) in zip(
                corners, corners[1:] + corners[:1], strict=True
            )
        )
        if area < 16:
            raise ValueError("Degenerate text region")
        yield corners, score


def ordered(regions, columns=(), right_to_left=False):
    """Order rows within columns with optional operator-supplied column cuts."""
    import bisect

    grouped = {}
    for polygon, score in regions:
        xs, ys = zip(*polygon, strict=True)
        col = bisect.bisect(columns, (min(xs) + max(xs)) / 2)
        grouped.setdefault(col, []).append(
            (min(xs), sum(ys) / 4, max(ys) - min(ys), polygon, score)
        )
    for col in sorted(grouped, reverse=right_to_left):
        pending = sorted(grouped[col], key=lambda item: (item[1], item[0]))
        while pending:
            lead = pending[0]
            height = lead[2]
            line = [item for item in pending if item[1] - lead[1] <= height * 0.35]
            pending = pending[len(line) :]
            for _, _, _, polygon, score in sorted(
                line, key=lambda item: item[0], reverse=right_to_left
            ):
                yield polygon, score


def crop_quad(image, polygon):
    tl, tr, br, bl = polygon
    width = round(max(dist(tl, tr), dist(bl, br)))
    height = round(max(dist(tl, bl), dist(tr, br)))
    if not 3 <= width <= 6000 or not 3 <= height <= 3000 or width * height > 4_000_000:
        raise ValueError("Text polygon exceeds line extraction bounds")
    return image.transform(
        (width, height),
        Image.Transform.QUAD,
        (*tl, *bl, *br, *tr),
        resample=Image.Resampling.BICUBIC,
        fillcolor=255,
    )


def line_image(root, row):
    from training.cloud.data import relative_file

    return load_image(relative_file(root, row["media"]["path"]), row)


def ctc_pixels(image, max_width):
    image = ImageOps.autocontrast(image.convert("L"))
    # Bound aspect ratio without silently squeezing very long annotated lines.
    width = max(8, round(OCR_HEIGHT * image.width / image.height))
    if width > max_width:
        raise ValueError(
            "Line exceeds OCR width cap. Review segmentation or increase the configured limit."
        )
    pixels = np.asarray(
        image.resize((width, OCR_HEIGHT), Image.Resampling.BILINEAR), dtype=np.float32
    )
    return (1 - pixels.T / 255).copy()
