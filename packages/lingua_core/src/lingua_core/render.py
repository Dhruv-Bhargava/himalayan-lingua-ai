"""Shape LTR native-script QA lines with HarfBuzz and rasterize their glyphs."""

from pathlib import Path

from fontTools.ttLib import TTFont

from .text import text_statistics


def render_sample(text: str, font_path: Path, output: Path) -> dict:
    import freetype
    import uharfbuzz as hb
    from PIL import Image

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
    if missing:
        raise ValueError("Font is missing character mappings: " + ", ".join(missing))

    size = 80
    font = hb.Font(hb.Face(font_path.read_bytes()))
    font.scale = (size * 64, size * 64)
    hb.ot_font_set_funcs(font)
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
    face.set_pixel_sizes(0, size)
    x = y = 0
    masks = []
    for info, position in zip(buffer.glyph_infos, buffer.glyph_positions, strict=True):
        face.load_glyph(info.codepoint, freetype.FT_LOAD_RENDER)
        glyph = face.glyph
        bitmap = glyph.bitmap
        if bitmap.width and bitmap.rows:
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
    if width > 24000 or height > 512:
        raise ValueError("Sample exceeds the rendering dimensions budget")
    image = Image.new("L", (width, height), color=255)
    for x, y, mask in masks:
        image.paste(0, (x - left + 20, y - top + 20), mask)
    ink_pixels = width * height - image.histogram()[255]
    image.save(output, format="PNG")
    return {
        "font": name,
        "font_version": version,
        "layout": "HarfBuzz+FreeType",
        "harfbuzz": hb.version_string(),
        "glyphs": len(buffer.glyph_infos),
        "dimensions": [width, height],
        "ink_pixels": ink_pixels,
    }
