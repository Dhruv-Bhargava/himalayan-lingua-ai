"""Deterministic raster augmentation and bounded visual QA sheets."""

import hashlib
import io
import random

from lingua_core.render import render_glyphs
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps


def image_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sample_seed(seed, key, variation):
    return int.from_bytes(
        hashlib.sha256(f"{seed}:{key}:{variation}".encode()).digest()[:8], "big"
    )


def make_image(label, font, seed, clean, max_pixels):
    rng = random.Random(seed)
    size = rng.randint(46, 76)
    weight = rng.choice((400, 500, 600, 700)) if font["script"] == "Tibt" else None
    glyphs, metrics = render_glyphs(
        label, font["path"], size=size, weight=weight, max_pixels=max_pixels
    )
    if clean:
        return glyphs, metrics, {"preset": "clean"}, "png"

    border = max(36, round(max(glyphs.size) * 0.14))
    width, height = glyphs.width + 2 * border, glyphs.height + 2 * border
    if width * height > max_pixels:
        raise ValueError("Augmented image exceeds the configured pixel budget")
    mask = ImageOps.expand(ImageOps.invert(glyphs), border=border, fill=0)
    rotation = rng.uniform(-3.5, 3.5)
    perspective = [
        1,
        rng.uniform(-0.025, 0.025),
        0,
        rng.uniform(-0.015, 0.015),
        1,
        0,
        rng.uniform(-0.035, 0.035) / width,
        rng.uniform(-0.025, 0.025) / height,
    ]
    mask = mask.rotate(rotation, resample=Image.Resampling.BICUBIC, fillcolor=0)
    mask = mask.transform(
        mask.size,
        Image.Transform.PERSPECTIVE,
        perspective,
        resample=Image.Resampling.BICUBIC,
        fillcolor=0,
    )
    bounds = mask.getbbox()
    if (
        not bounds
        or min(bounds[0], bounds[1], width - bounds[2], height - bounds[3]) < 2
    ):
        raise ValueError("Geometric transform clipped or lost glyph ink")

    paper_base = rng.randint(225, 250)
    grid = Image.frombytes(
        "L",
        (32, 24),
        bytes(
            max(0, min(255, paper_base + rng.randrange(-12, 13)))
            for _ in range(32 * 24)
        ),
    )
    paper = grid.resize(mask.size, Image.Resampling.BICUBIC)
    direction = rng.choice((0, 90, 180, 270))
    shadow = rng.randint(7, 30)
    light = (
        Image.linear_gradient("L")
        .rotate(direction)
        .resize(mask.size)
        .point([round(shadow * level / 255) for level in range(256)])
    )
    paper = ImageChops.subtract(paper, light)
    image = Image.composite(
        Image.new("L", mask.size, rng.randrange(15, 50)), paper, mask
    )
    strength = rng.randint(2, 9)
    noise = Image.frombytes(
        "L",
        image.size,
        bytes(128 + rng.randint(-strength, strength) for _ in range(width * height)),
    )
    image = ImageChops.add(image, noise, offset=-128)
    blur = round(rng.uniform(0.25, 1.0), 3)
    image = image.filter(ImageFilter.GaussianBlur(blur))
    jpeg = rng.randint(45, 86)
    return (
        image,
        metrics,
        {
            "preset": "mixed",
            "padding": border,
            "rotation": rotation,
            "inverse_perspective": perspective,
            "paper_base": paper_base,
            "lighting_axis": direction,
            "lighting_strength": shadow,
            "noise_amplitude": strength,
            "blur_radius": blur,
            "jpeg_quality": jpeg,
        },
        "jpg",
    )


def encode(image, suffix, effects):
    buffer = io.BytesIO()
    if suffix == "jpg":
        image.save(
            buffer,
            "JPEG",
            quality=effects["jpeg_quality"],
            optimize=False,
            progressive=False,
        )
    else:
        image.save(buffer, "PNG")
    return buffer.getvalue()


class ContactSheet:
    def __init__(self):
        self.canvas = Image.new("L", (1000, 840), 240)
        self.count = 0

    def add(self, image, caption):
        if self.count >= 24:
            return
        thumb = image.convert("L")
        thumb.thumbnail((232, 112))
        left, top = (self.count % 4) * 250, (self.count // 4) * 140
        self.canvas.paste(thumb, (left + (250 - thumb.width) // 2, top + 8))
        ImageDraw.Draw(self.canvas).text((left + 8, top + 121), caption[:37], fill=25)
        self.count += 1

    def save(self, path):
        if self.count:
            self.canvas.crop((0, 0, 1000, ((self.count + 3) // 4) * 140)).save(path)
