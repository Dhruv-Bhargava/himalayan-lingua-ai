"""Prepare and validate local real-document line or word annotations."""

import json
import shutil
from contextlib import closing
from importlib.resources import files

import pypdfium2 as pdfium
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from lingua_data.corpus.extract import PDF_BYTES
from lingua_data.parallel.export import new_output, write_line

from .generate import SCRIPTS, label_text
from .rendering import image_digest

PAGE_PIXELS = 4_000_000


class Region(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    bbox: list[int] = Field(min_length=4, max_length=4)
    text: str = Field(min_length=1, max_length=256)
    kind: str = Field(pattern=r"^(word|line)$")


class Annotation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    image_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    regions: list[Region] = Field(min_length=1, max_length=2000)


def page_image(path, fmt, page):
    if fmt == "pdf":
        if path.stat().st_size > PDF_BYTES:
            raise ValueError("PDF exceeds the per-document byte limit")
        with pdfium.PdfDocument(path) as pdf:
            if not 1 <= page <= len(pdf):
                raise ValueError("PDF page is outside the document")
            with closing(pdf[page - 1]) as source:
                width, height = source.get_size()
                if width <= 0 or height <= 0:
                    raise ValueError("Invalid source page size")
                scale = min(
                    2.5,
                    (3_900_000 / (width * height)) ** 0.5,
                    2500 / max(width, height),
                )
                with closing(source.render(scale=scale)) as bitmap:
                    return bitmap.to_pil().convert("RGB")
    if fmt not in {"png", "jpg", "jpeg", "webp"} or page != 1:
        raise ValueError("Use one page from a PDF or a single acquired page image")
    with Image.open(path) as image:
        if (
            image.width * image.height > PAGE_PIXELS
            or getattr(image, "n_frames", 1) != 1
        ):
            raise ValueError(
                "Page image exceeds the pixel budget or has multiple frames"
            )
        return image.convert("RGB")


def prepare(path, fmt, page, meta, language, evidence, output):
    with new_output(output) as stage:
        image = page_image(path, fmt, page)
        image.save(stage / "page.png")
        info = {
            "schema_version": 1,
            "provenance": meta,
            "page": page,
            "language": language,
            "script": SCRIPTS[language],
            "purpose": "real_test_review",
            "evaluation_rights_reference": evidence,
            "image_sha256": image_digest(stage / "page.png"),
            "width": image.width,
            "height": image.height,
        }
        (stage / "source.json").write_text(
            json.dumps(info, indent=2) + "\n", encoding="utf-8"
        )
        template = (
            files("lingua_data.ocr")
            .joinpath("annotate.html")
            .read_text(encoding="utf-8")
        )
        (stage / "annotate.html").write_text(
            template.replace(
                "__PAGE_META__",
                json.dumps({k: info[k] for k in ("width", "height", "image_sha256")}),
            ),
            encoding="utf-8",
        )
    return info


def validate(project, annotations, output, reviewer):
    meta = json.loads((project / "source.json").read_text(encoding="utf-8"))
    if meta.get("purpose") != "real_test_review" or meta.get("language") not in {
        "lep",
        "sip",
    }:
        raise ValueError("Expected a prepared real target-language page")
    with annotations.open("rb") as handle:
        content = handle.read(2 * 1024 * 1024 + 1)
    if len(content) > 2 * 1024 * 1024:
        raise ValueError("Annotation file exceeds the local limit")
    validated = Annotation.model_validate_json(content)
    if (
        validated.image_sha256 != meta["image_sha256"]
        or image_digest(project / "page.png") != validated.image_sha256
    ):
        raise ValueError("Annotation page does not match the prepared image")
    with new_output(output) as stage:
        shutil.copyfile(project / "page.png", stage / "page.png")
        if image_digest(stage / "page.png") != validated.image_sha256:
            raise ValueError("Prepared image changed during export")
        with (stage / "manifest.jsonl").open("w", encoding="utf-8") as stream:
            for index, region in enumerate(validated.regions, 1):
                x0, y0, x1, y1 = region.bbox
                if (
                    not 0 <= x0 < x1 <= meta["width"]
                    or not 0 <= y0 < y1 <= meta["height"]
                ):
                    raise ValueError(f"Region {index} is outside the page or empty")
                label = label_text(region.text, SCRIPTS[meta["language"]], region.kind)
                write_line(
                    stream,
                    {
                        **meta,
                        "image": "page.png",
                        "region": index,
                        "bbox": region.bbox,
                        "kind": region.kind,
                        "original_text": region.text,
                        "label": label,
                        "origin": "authentic",
                        "split": "real_test_review",
                        "review_status": "human_reviewed" if reviewer else "pending",
                        "review_reference": reviewer,
                        "tier": "silver" if reviewer else "bronze",
                        "training_eligible": False,
                        "evaluation_eligible": False,
                    },
                )
    return {"validated_regions": len(validated.regions), "evaluation_eligible": 0}
