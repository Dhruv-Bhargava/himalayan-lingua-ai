"""Construct attested translation candidates from checksum-verified local acquisitions."""

from contextlib import closing
from pathlib import Path

from lingua_data.acquisition.policy import Catalogue
from lingua_data.acquisition.transfer import AcquisitionError
from lingua_data.corpus.extract import extract, structured_rows
from lingua_data.corpus.pipeline import SUPPORTED
from lingua_data.corpus.quality import (
    encoding_flags,
    letters_by_script,
    normalize,
    sentence_spans,
)
from lingua_data.discovery.cli import read_registry

from .align import MAX_UNITS, align, entity_checks, metrics, profile
from .export import write_metadata
from .inputs import Documents, verified_asset
from .memory import connect, entities, initialize, insert_pair, insert_term, issue

SCRIPT = {"lep": "Lepc", "sip": "Tibt", "eng": "Latn", "hin": "Deva"}
LANG_ALIASES = {"en": "eng", "hi": "hin", "bo": "bod"}
ROW_FORMATS = {"json", "jsonl", "csv", "tsv", "parquet"}
MAX_TEXT = 32 * 1024
MAX_DOC = 512 * 1024


def label_matches(label, expected):
    if not isinstance(label, str) or not label.strip():
        return False
    code = label.strip().lower().split("-")[0]
    return LANG_ALIASES.get(code, code) == expected


def text_flags(text, language):
    if not isinstance(text, str) or not text.strip():
        return ["missing_text"]
    try:
        if len(text.encode("utf-8")) > MAX_TEXT:
            return ["text_exceeds_byte_limit"]
    except UnicodeEncodeError:
        return ["invalid_unicode_scalar"]
    counts = letters_by_script(text)
    if not counts[SCRIPT[language]]:
        return ["missing_expected_script"]
    return list(encoding_flags(text))


def save_pair(db, item, source, target, meta, terms, confidence):
    flags = text_flags(source, item.source_language) + text_flags(
        target, item.target_language
    )
    if flags:
        issue(
            db,
            item.id,
            "text_validation_failed",
            flags=sorted(set(flags)),
            provenance=meta,
        )
        return

    source_nfc, target_nfc = normalize(source), normalize(target)
    checks = metrics(profile(source_nfc), profile(target_nfc))
    checks["named_entities"] = entity_checks(source_nfc, target_nfc, terms)
    pair_id, inserted = insert_pair(
        db,
        item.pair,
        {
            "input_id": item.id,
            "source_language": item.source_language,
            "target_language": item.target_language,
            "source_text": source,
            "target_text": target,
            "source_nfc": source_nfc,
            "target_nfc": target_nfc,
            "language_evidence": item.language_evidence,
            "provenance": meta,
            "alignment": confidence,
            "checks": checks,
            "unit": "sentence_candidate",
        },
    )
    if not inserted:
        issue(db, item.id, "duplicate_pair", pair_id=pair_id, provenance=meta)


def ingest_rows(db, item, resolved, terms):
    asset, meta, path = resolved
    if asset.format not in ROW_FORMATS:
        raise AcquisitionError(
            "Row ingestion requires CSV, TSV, JSON, JSONL or Parquet"
        )
    columns = list(
        dict.fromkeys(
            col
            for col in (
                item.source_field,
                item.target_field,
                item.source_language_field,
                item.target_language_field,
                item.key_field,
                item.context_field,
            )
            if col
        )
    )
    for index, row in enumerate(structured_rows(path, asset.format, columns), 1):
        locator = {"row": index}
        row_meta = {
            "source": {**meta, **locator, "column": item.source_field},
            "target": {**meta, **locator, "column": item.target_field},
            "attestation": item.evidence,
        }
        if not isinstance(row, dict):
            issue(db, item.id, "invalid_structured_row", provenance=row_meta)
            continue
        if item.key_field:
            key = row.get(item.key_field)
            if (
                isinstance(key, bool)
                or not isinstance(key, (str, int))
                or not str(key).strip()
                or len(str(key)) > 256
                or not str(key).isprintable()
            ):
                issue(db, item.id, "missing_or_invalid_shared_key", provenance=row_meta)
                continue
            row_meta["shared_key"] = key
        if any(
            field and not label_matches(row.get(field), expected)
            for field, expected in (
                (item.source_language_field, item.source_language),
                (item.target_language_field, item.target_language),
            )
        ):
            issue(
                db, item.id, "language_label_conflict_or_missing", provenance=row_meta
            )
            continue
        source, target = row.get(item.source_field), row.get(item.target_field)
        if item.kind == "bitext":
            save_pair(
                db,
                item,
                source,
                target,
                row_meta,
                terms,
                {
                    "method": "attested_paired_row",
                    "score": None,
                    "ambiguous": None,
                },
            )
            continue
        flags = text_flags(source, item.source_language) + text_flags(
            target, item.target_language
        )
        if flags:
            issue(
                db,
                item.id,
                "term_validation_failed",
                flags=sorted(set(flags)),
                provenance=row_meta,
            )
            continue
        context = row.get(item.context_field) if item.context_field else None
        if context is not None and (
            not isinstance(context, str)
            or len(context) > 4096
            or any(0xD800 <= ord(char) <= 0xDFFF for char in context)
        ):
            issue(db, item.id, "invalid_term_context", provenance=row_meta)
            continue
        term_id, inserted = insert_term(
            db,
            item.pair,
            item.term_kind,
            {
                "input_id": item.id,
                "source_term": source,
                "target_term": target,
                "source_nfc": normalize(source),
                "target_nfc": normalize(target),
                "domain": item.domain,
                "context": context,
                "source_language": item.source_language,
                "target_language": item.target_language,
                "provenance": row_meta,
                "language_evidence": item.language_evidence,
            },
        )
        if not inserted:
            issue(db, item.id, "duplicate_term", term_id=term_id, provenance=row_meta)


def document_pieces(asset, path, prefix, language):
    if asset.format not in SUPPORTED - ROW_FORMATS:
        raise AcquisitionError(
            "Document matching requires PDF, HTML or TXT; use paired-row ingestion for tables"
        )
    output = []
    total = 0
    for piece in extract(path, asset.format):
        if (
            prefix
            and piece.locator != prefix
            and not piece.locator.startswith(prefix + "/")
        ):
            continue
        if piece.flags:
            raise AcquisitionError(
                f"Unreadable or uncertain document at {piece.locator}: {', '.join(piece.flags)}"
            )
        if piece.language_label and not label_matches(piece.language_label, language):
            raise AcquisitionError(
                f"Document language label conflicts at {piece.locator}"
            )
        if not piece.text.strip():
            continue
        total += len(piece.text.encode("utf-8"))
        if len(output) >= MAX_UNITS or total > MAX_DOC:
            raise AcquisitionError(
                "Document alignment exceeds the bounded slice budget"
            )
        output.append(piece)
    if not output:
        raise AcquisitionError(
            "Document or selected locator has no extractable passages"
        )
    return output


def passage_location(meta, pieces, index):
    if index is None:
        return None
    piece = pieces[index]
    return {**meta, "locator": piece.locator, "page": piece.page}


def align_documents(db, item, source, target, terms):
    left_asset, left_meta, left_path = source
    right_asset, right_meta, right_path = target
    left = document_pieces(
        left_asset, left_path, item.source_locator_prefix, item.source_language
    )
    right = document_pieces(
        right_asset, right_path, item.target_locator_prefix, item.target_language
    )
    paragraphs = align([p.text for p in left], [p.text for p in right])
    for i, j, paragraph_score, paragraph_ambiguous in paragraphs:
        meta = {
            "source": passage_location(left_meta, left, i),
            "target": passage_location(right_meta, right, j),
            "document_match": item.match_evidence.model_dump(),
        }
        if i is None or j is None:
            issue(db, item.id, "unaligned_paragraph", provenance=meta)
            continue
        src = [text for text in sentence_spans(left[i].text) if text.strip()]
        tgt = [text for text in sentence_spans(right[j].text) if text.strip()]
        if max(len(src), len(tgt)) > MAX_UNITS:
            issue(db, item.id, "sentence_slice_exceeds_unit_limit", provenance=meta)
            continue
        for k, l, sentence_score, sentence_ambiguous in align(src, tgt):
            if k is None or l is None:
                issue(
                    db,
                    item.id,
                    "unaligned_sentence",
                    provenance=meta,
                    source_sentence=k + 1 if k is not None else None,
                    target_sentence=l + 1 if l is not None else None,
                )
                continue
            save_pair(
                db,
                item,
                src[k],
                tgt[l],
                {
                    **meta,
                    "source": {**meta["source"], "sentence": k + 1},
                    "target": {**meta["target"], "sentence": l + 1},
                },
                terms,
                {
                    "method": "monotone_length_numbers_v1",
                    "score": min(paragraph_score, sentence_score),
                    "paragraph_score": paragraph_score,
                    "sentence_score": sentence_score,
                    "ambiguous": paragraph_ambiguous or sentence_ambiguous,
                },
            )


def populate(db, plan, catalogue, registry_path, root):
    catalogue_assets = Catalogue.model_validate_json(catalogue.read_bytes()).assets
    assets = {asset.id: asset for asset in catalogue_assets}
    registry = {source["id"]: source for source in read_registry(registry_path)}
    initialize(db)
    audits = []
    for skip in plan.excluded:
        try:
            _, meta, _ = verified_asset(
                root, skip.asset, assets, registry, training=False
            )
        except AcquisitionError as error:
            audits.append(
                {
                    "asset": skip.asset,
                    "reason": skip.reason,
                    "verified": False,
                    "detail": str(error),
                }
            )
        else:
            audits.append(
                {
                    "asset": skip.asset,
                    "reason": skip.reason,
                    "verified": True,
                    "provenance": meta,
                }
            )
    # Glossaries precede aligned texts, regardless of their order in the plan.
    for item in sorted(plan.inputs, key=lambda row: row.kind != "glossary"):
        try:
            with db:
                terms = [] if item.kind == "glossary" else entities(db, item.pair)
                if isinstance(item, Documents):
                    left = verified_asset(
                        root,
                        item.source_asset,
                        assets,
                        registry,
                        [item.source_language],
                    )
                    right = verified_asset(
                        root,
                        item.target_asset,
                        assets,
                        registry,
                        [item.target_language],
                    )
                    align_documents(db, item, left, right, terms)
                else:
                    resolved = verified_asset(
                        root,
                        item.asset,
                        assets,
                        registry,
                        [item.source_language, item.target_language],
                    )
                    ingest_rows(db, item, resolved, terms)
        except AcquisitionError as error:
            issue(db, item.id, "input_blocked", detail=str(error))
            db.commit()
    return audits


def build_database(database: Path, plan, catalogue, registry_path, root):
    with closing(connect(database)) as db:
        audits = populate(db, plan, catalogue, registry_path, root)
        write_metadata(db, audits, len(plan.inputs))
        db.commit()
