"""Read local documents one page or bounded record at a time."""

import csv
import json
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pdfplumber
import pyarrow.parquet as pq
from bs4 import BeautifulSoup

RECORD_BYTES = 256 * 1024
DOCUMENT_BYTES = 8 * 1024 * 1024
PDF_BYTES = 128 * 1024 * 1024
PARQUET_GROUP_BYTES = 64 * 1024 * 1024
PARAGRAPH_BREAK = re.compile(r"\r?\n(?:[^\S\r\n]*\r?\n)+")


@dataclass(frozen=True)
class Piece:
    text: str
    locator: str
    page: int | None = None
    language_label: str | None = None
    flags: tuple[str, ...] = ()


def bounded_lines(stream, limit=RECORD_BYTES):
    while line := stream.readline(limit + 1):
        if len(line) > limit:
            raise ValueError(f"Input line exceeds {limit} bytes")
        yield line


def bounded_document(path):
    with path.open("rb") as stream:
        data = stream.read(DOCUMENT_BYTES + 1)
    if len(data) > DOCUMENT_BYTES:
        raise ValueError("HTML or JSON document exceeds the in-memory document limit")
    return data


def paragraphs(text):
    start = 0
    for gap in PARAGRAPH_BREAK.finditer(text):
        yield text[start : gap.end()]
        start = gap.end()
    if start < len(text):
        yield text[start:]


def extract_pdf(path: Path) -> Iterator[Piece]:
    if path.stat().st_size > PDF_BYTES:
        raise ValueError("PDF exceeds the per-document byte limit")
    with pdfplumber.open(path, unicode_norm=None, laparams={"all_texts": True}) as pdf:
        for number, page in enumerate(pdf.pages, 1):
            try:
                text = page.extract_text() or ""
                left, top, right, bottom = page.bbox
                area = (right - left) * (bottom - top)
                largest_image = max(
                    (
                        max(0, min(right, img["x1"]) - max(left, img["x0"]))
                        * max(0, min(bottom, img["bottom"]) - max(top, img["top"]))
                        for img in page.images
                    ),
                    default=0,
                )
                flags = []
                if area and largest_image / area >= 0.55:
                    flags.append(
                        "possible_ocr_layer"
                        if text.strip()
                        else "likely_scan_needs_ocr"
                    )
                elif not text.strip():
                    flags.append("no_extractable_text")
                if not text.strip():
                    yield Piece(text, f"page:{number}", page=number, flags=tuple(flags))
                    continue
                for index, paragraph in enumerate(paragraphs(text), 1):
                    yield Piece(
                        paragraph,
                        f"page:{number}/paragraph:{index}",
                        page=number,
                        flags=tuple(flags),
                    )
            finally:
                page.close()


def html_label(node):
    while node is not None:
        if label := node.get("lang") or node.get("xml:lang"):
            return label
        node = node.parent
    return None


def extract_html(path):
    soup = BeautifulSoup(bounded_document(path), "html.parser")
    for node in soup.select(
        "script,style,nav,header,footer,aside,noscript,template,[hidden]"
    ):
        if node.parent is not None:
            node.decompose()
    main = soup.find("main") or soup.find("article") or soup.body or soup
    selectors = "p, li, blockquote, h1, h2, h3, h4, h5, h6, pre"
    blocks = [node for node in main.select(selectors) if not node.select_one(selectors)]
    for index, node in enumerate(blocks or [main], 1):
        for line_break in node.find_all("br"):
            line_break.replace_with("\n")
        yield Piece(
            node.get_text(), f"html:block:{index}", language_label=html_label(node)
        )


def csv_rows(path, delimiter):
    with path.open("rb") as stream:
        remaining = RECORD_BYTES

        def lines():
            nonlocal remaining
            for line in bounded_lines(stream):
                remaining -= len(line)
                if remaining < 0:
                    raise ValueError("CSV row exceeds the byte limit")
                yield line.decode("utf-8")

        reader = csv.reader(lines(), delimiter=delimiter, strict=True)
        headers = next(reader, [])
        if headers:
            headers[0] = headers[0].removeprefix("\ufeff")
        if not headers or len(set(headers)) != len(headers):
            raise ValueError("Missing or duplicate CSV header")
        while True:
            remaining = RECORD_BYTES
            row = next(reader, None)
            if row is None:
                break
            if len(row) != len(headers):
                raise ValueError(
                    f"CSV row width differs from header at line {reader.line_num}"
                )
            yield dict(zip(headers, row, strict=True))


def parquet_rows(path, columns):
    with pq.ParquetFile(path) as file:
        missing = set(columns) - set(file.schema_arrow.names)
        if missing:
            raise ValueError(f"Missing Parquet columns: {sorted(missing)}")
        for group_index in range(file.num_row_groups):
            group = file.metadata.row_group(group_index)
            size = sum(
                group.column(i).total_uncompressed_size
                for i in range(group.num_columns)
                if group.column(i).path_in_schema.split(".")[0] in columns
            )
            if not 0 <= size <= PARQUET_GROUP_BYTES:
                raise ValueError(
                    "Selected Parquet row group exceeds the uncompressed byte budget"
                )
            for batch in file.iter_batches(
                batch_size=64,
                row_groups=[group_index],
                columns=columns,
                use_threads=False,
            ):
                yield from batch.to_pylist()


def structured_rows(path, format, columns):
    if format in {"csv", "tsv"}:
        yield from csv_rows(path, "," if format == "csv" else "\t")
    elif format == "parquet":
        yield from parquet_rows(path, columns)
    elif format == "jsonl":
        with path.open("rb") as stream:
            for line in bounded_lines(stream):
                if line.strip():
                    yield json.loads(line.decode("utf-8"))
    else:
        data = json.loads(bounded_document(path))
        if not isinstance(data, list):
            raise ValueError(
                "JSON input must be a root array of records; use JSONL for larger files"
            )
        yield from data


def extract_structured(path, format, text_field, language_field):
    columns = [text_field, language_field] if language_field else [text_field]
    for index, row in enumerate(structured_rows(path, format, columns), 1):
        if not isinstance(row, dict) or not isinstance(row.get(text_field), str):
            yield Piece("", f"row:{index}", flags=("invalid_text_field",))
            continue
        text = row[text_field]
        if any(0xD800 <= ord(char) <= 0xDFFF for char in text):
            yield Piece("", f"row:{index}", flags=("invalid_unicode_scalar",))
            continue
        label = row.get(language_field) if language_field else None
        if language_field and (not isinstance(label, str) or not label.strip()):
            yield Piece(text, f"row:{index}", flags=("missing_row_language",))
            continue
        yield Piece(text, f"row:{index}", language_label=label)


def extract_text(path, *, by_line):
    with path.open("rb") as stream:
        current = bytearray()
        start = 1
        oversized = False
        for index, raw in enumerate(bounded_lines(stream), 1):
            if by_line:
                yield Piece(raw.decode("utf-8"), f"line:{index}")
                continue
            if not oversized:
                current.extend(raw)
                oversized = len(current) > RECORD_BYTES
                if oversized:
                    current.clear()
            if not raw.strip():
                flags = ("paragraph_exceeds_byte_limit",) if oversized else ()
                yield Piece(
                    current.decode("utf-8"), f"lines:{start}-{index}", flags=flags
                )
                current.clear()
                oversized = False
                start = index + 1
        if current or oversized:
            flags = ("paragraph_exceeds_byte_limit",) if oversized else ()
            yield Piece(current.decode("utf-8"), f"lines:{start}-{index}", flags=flags)


def extract(path, format, text_field="text", language_field=None, *, audit=False):
    if format == "pdf":
        yield from extract_pdf(path)
    elif format in {"html", "htm"}:
        yield from extract_html(path)
    elif format == "txt":
        yield from extract_text(path, by_line=audit)
    else:
        yield from extract_structured(path, format, text_field, language_field)
