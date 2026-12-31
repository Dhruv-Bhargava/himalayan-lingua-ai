"""Shape LTR native-script QA lines with HarfBuzz and rasterize their glyphs."""

from pathlib import Path

from fontTools.ttLib import TTFont

from .text import text_statistics


def render_glyphs(
    text: str,
    font_path: Path,
    *,
    size: int = 80,
    weight: int | None = None,
    max_pixels: int = 4_000_000,
):
    import freetype
    import uharfbuzz as hb
    from PIL import Image

    if not 12 <= size <= 128 or not 1 <= max_pixels <= 12_000_000:
        raise ValueError("Unsupported font size or pixel budget")
    if not text.strip() or len(text) > 256 or any(char in text for char in "\r\n\t"):
        raise ValueError("Render requires one nonblank line of up to 256 codepoints")
    scripts = text_statistics(text)["scripts"]
    if scripts not in (["Lepc"], ["Tibt"]):
        raise ValueError("Render requires one Lepcha-script or Tibetan-script line")
    if font_path.stat().st_size > 8 * 1024 * 1024:
        raise ValueError("Font exceeds 8 MiB QA limit")
    with TTFont(font_path, lazy=True) as source:
        cmap = source.getBestCmap()
        missing = sorted(
            {f"U+{ord(char):04X}" for char in text if ord(char) not in cmap}
        )
        name = source["name"].getDebugName(1)
        version = source["name"].getDebugName(5)
        axes = list(source["fvar"].axes) if "fvar" in source else []
        variations = {axis.axisTag: axis.defaultValue for axis in axes}
        if weight is not None:
            axis = next((axis for axis in axes if axis.axisTag == "wght"), None)
            if axis is None or not axis.minValue <= weight <= axis.maxValue:
                raise ValueError("Requested font weight is not available")
            variations["wght"] = weight
    if missing:
        raise ValueError("Font is missing character mappings: " + ", ".join(missing))

    font = hb.Font(hb.Face(font_path.read_bytes()))
    font.scale = (size * 64, size * 64)
    hb.ot_font_set_funcs(font)
    if variations:
        font.set_variations(variations)
    buffer = hb.Buffer()
    buffer.add_str(text)
    buffer.direction = "ltr"
    buffer.script = scripts[0]
    buffer.language = "und"
    hb.shape(font, buffer)
    if not buffer.glyph_infos or any(
        info.codepoint == 0 for info in buffer.glyph_infos
    ):
        raise ValueError("HarfBuzz returned a missing glyph")

    face = freetype.Face(str(font_path))
    if variations:
        face.set_var_design_coords(tuple(variations.values()))
    face.set_pixel_sizes(0, size)
    x = y = 0
    masks = []
    allocated_pixels = 0
    for info, position in zip(buffer.glyph_infos, buffer.glyph_positions, strict=True):
        face.load_glyph(info.codepoint, freetype.FT_LOAD_RENDER)
        glyph = face.glyph
        bitmap = glyph.bitmap
        if bitmap.width and bitmap.rows:
            allocated_pixels += bitmap.pitch * bitmap.rows
            if allocated_pixels > 2 * max_pixels:
                raise ValueError("Glyph raster budget exceeded")
            if (
                bitmap.pixel_mode != freetype.FT_PIXEL_MODE_GRAY
                or bitmap.pitch < bitmap.width
            ):
                raise ValueError("Unsupported FreeType grayscale bitmap format")
            mask = Image.frombytes(
                "L",
                (bitmap.width, bitmap.rows),
                bytes(bitmap.buffer),
                "raw",
                "L",
                bitmap.pitch,
                1,
            )
            left = round((x + position.x_offset) / 64) + glyph.bitmap_left
            top = -round((y + position.y_offset) / 64) - glyph.bitmap_top
            masks.append((left, top, mask))
        x += position.x_advance
        y += position.y_advance
    if not masks:
        raise ValueError("Shaping produced no ink")

    left = min(x for x, _, _ in masks)
    top = min(y for _, y, _ in masks)
    right = max(x + mask.width for x, _, mask in masks)
    bottom = max(y + mask.height for _, y, mask in masks)
    width, height = right - left + 40, bottom - top + 40
    if width > 24000 or height > 512 or width * height > max_pixels:
        raise ValueError("Sample exceeds the rendering dimensions budget")
    image = Image.new("L", (width, height), color=255)
    for x, y, mask in masks:
        image.paste(0, (x - left + 20, y - top + 20), mask)
    ink_pixels = width * height - image.histogram()[255]
    return image, {
        "font": name,
        "font_version": version,
        "layout": "HarfBuzz+FreeType",
        "harfbuzz": hb.version_string(),
        "glyphs": len(buffer.glyph_infos),
        "font_size": size,
        "font_weight": weight,
        "dimensions": [width, height],
        "ink_pixels": ink_pixels,
    }


def render_sample(text: str, font_path: Path, output: Path) -> dict:
    image, metadata = render_glyphs(text, font_path, size=80)
    image.save(output, format="PNG")
    return metadata
