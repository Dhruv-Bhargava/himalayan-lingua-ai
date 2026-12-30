"""Stream native-script records and run small tokenizer and font QA probes."""

import argparse
import json
import sys
from contextlib import ExitStack
from pathlib import Path

import unicodedata2 as ucd

from .batch import DEFAULT_MAX_RECORD_BYTES, corpus_vocabulary, read_records
from .coverage import byt5_coverage, ctc_coverage, load_trocr_bpe, trocr_coverage
from .lexicon import LexiconEntry
from .render import render_sample
from .text import graphemes, text_statistics
from .transliteration import MappingScheme, TableTransliterator


def emit(value):
    print(json.dumps(value, ensure_ascii=True))


def add_input(command):
    command.add_argument("input", help='UTF-8 source file or "-" for stdin')
    command.add_argument("--format", choices=["text", "jsonl"], default="text")
    command.add_argument(
        "--max-record-bytes", type=int, default=DEFAULT_MAX_RECORD_BYTES
    )
    command.add_argument(
        "--language", help="Declared ISO 639-3 code for plain text input"
    )
    command.add_argument(
        "--source-id", help="Provenance identifier for plain text input"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser(
        "inspect", help="Stream originals, NFC, and Unicode statistics"
    )
    add_input(inspect)
    inspect.add_argument("--graphemes", action="store_true")
    vocab = commands.add_parser(
        "vocab", help="Stream corpus grapheme counts sorted by frequency"
    )
    add_input(vocab)
    vocab.add_argument("--exclude-punctuation", action="store_true")

    cover = commands.add_parser(
        "coverage", help="Test proposed CTC, ByT5, or TrOCR tokenizer coverage"
    )
    add_input(cover)
    cover.add_argument("--model", choices=["ctc", "byt5", "trocr"], required=True)
    cover.add_argument(
        "--labels", type=Path, help="JSON list of proposed CTC grapheme labels"
    )
    cover.add_argument(
        "--trocr-dir", type=Path, help="Directory with pinned vocab.json and merges.txt"
    )
    convert = commands.add_parser(
        "transliterate", help="Apply an explicitly provided mapping scheme"
    )
    add_input(convert)
    convert.add_argument("--scheme", type=Path, required=True)
    schema = commands.add_parser("schema", help="Print a lexicon-entry JSON Schema")
    schema.set_defaults(command="schema")
    render = commands.add_parser(
        "render", help="Render a line using the specified complex-layout font"
    )
    render.add_argument("--text", required=True)
    render.add_argument("--font", type=Path, required=True)
    render.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    try:
        if args.command == "schema":
            emit(LexiconEntry.model_json_schema())
        elif args.command == "render":
            emit(render_sample(ucd.normalize("NFC", args.text), args.font, args.output))
        else:
            run_batch(args)
    except (ValueError, OSError, RuntimeError, ImportError) as error:
        print(f"lingua-core: {error}", file=sys.stderr)
        return 1
    return 0


def run_batch(args):
    if args.format == "jsonl" and (
        args.language is not None or args.source_id is not None
    ):
        raise ValueError("JSONL records declare their own language and source ID")
    with ExitStack() as stack:
        stream = (
            sys.stdin.buffer
            if args.input == "-"
            else stack.enter_context(Path(args.input).open("rb"))
        )
        records = read_records(
            stream,
            format=args.format,
            max_bytes=args.max_record_bytes,
            language=args.language,
            source_id=args.source_id,
        )
        if args.command == "vocab":
            for token, count in corpus_vocabulary(
                records, include_punctuation=not args.exclude_punctuation
            ):
                emit({"grapheme": token, "count": count})
            return

        if args.command == "coverage":
            measure = coverage_probe(args)
        if args.command == "transliterate":
            converter = TableTransliterator(
                MappingScheme.model_validate_json(args.scheme.read_bytes())
            )

        for number, record in enumerate(records, 1):
            identity = {
                "record": number,
                "language": record.language,
                "source_id": record.source_id,
            }
            if args.command == "coverage":
                emit({**identity, "model": args.model, **measure(record.nfc)})
            elif args.command == "transliterate":
                if record.language != converter.scheme.language:
                    raise ValueError(
                        f"Record {number} requires declared language {converter.scheme.language}"
                    )
                result = converter.transliterate(record.text)
                emit(
                    {
                        **identity,
                        "original": record.text,
                        "result": result.text,
                        "unmapped": result.unmapped,
                    }
                )
            else:
                output = {
                    **identity,
                    "original": record.text,
                    "nfc": record.nfc,
                    "statistics": text_statistics(record.nfc),
                }
                if args.graphemes:
                    output["graphemes"] = list(graphemes(record.nfc))
                emit(output)


def coverage_probe(args):
    if args.model == "ctc":
        if args.labels is None:
            raise ValueError("CTC coverage requires --labels")
        labels = json.loads(args.labels.read_bytes())
        if not isinstance(labels, list) or not all(
            isinstance(label, str)
            and not label.isspace()
            and label == ucd.normalize("NFC", label)
            and list(graphemes(label)) == [label]
            for label in labels
        ):
            raise ValueError(
                "CTC labels must be a JSON list of single non-whitespace NFC graphemes"
            )
        label_set = set(labels)
        return lambda text: ctc_coverage(text, label_set)
    if args.model == "trocr":
        if args.trocr_dir is None:
            raise ValueError("TrOCR coverage requires --trocr-dir")
        tokenizer = load_trocr_bpe(
            args.trocr_dir / "vocab.json", args.trocr_dir / "merges.txt"
        )
        return lambda text: trocr_coverage(text, tokenizer)
    return byt5_coverage
