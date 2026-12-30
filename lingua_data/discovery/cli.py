"""Search public catalog metadata and validate and export a reviewed source registry."""

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from urllib.parse import urlsplit

import httpx

DEFAULT_REGISTRY = (
    Path(__file__).resolve().parents[2] / "research" / "DATASET_REGISTRY.json"
)
ACCESS = (
    "immediately downloadable",
    "gated",
    "permission-required",
    "restricted",
    "unavailable",
    "unverified",
)
FIELDS = (
    "id",
    "title",
    "url",
    "languages",
    "language_evidence",
    "modality",
    "access",
    "available_files",
    "formats",
    "reported_size",
    "verified_size",
    "revision",
    "licence",
    "training_permission",
    "redistribution_permission",
    "authentication",
    "download_instructions",
    "linguistic_validation",
    "checked_on",
    "evidence_urls",
)
LICENCE_FIELDS = (
    "id",
    "title",
    "url",
    "access",
    "licence",
    "training_permission",
    "redistribution_permission",
    "authentication",
    "checked_on",
    "evidence_urls",
)
MAX_METADATA_BYTES = 512 * 1024
TARGET_QUERIES = ("Lepcha", "Bhutia", "Drenjongke", "Sikkimese", "Rongkup", "Lhoke")


def read_registry(path):
    registry = json.loads(path.read_text(encoding="utf-8"))
    if registry.get("schema_version") != 1 or not isinstance(
        registry.get("sources"), list
    ):
        raise ValueError("Expected schema version 1 and a sources list")

    seen = set()
    for source in registry["sources"]:
        if set(source) != set(FIELDS):
            raise ValueError(f"Invalid fields for {source.get('id', '<missing id>')}")
        source_id = source["id"]
        if not isinstance(source_id, str) or not re.fullmatch(
            r"[a-z0-9]+(?:-[a-z0-9]+)*", source_id
        ):
            raise ValueError(f"Invalid source id: {source_id}")
        if source_id in seen:
            raise ValueError(f"Duplicate source id: {source_id}")
        seen.add(source_id)
        if source["access"] not in ACCESS:
            raise ValueError(f"{source_id}: unknown access classification")

        for field in FIELDS:
            value = source[field]
            if field in {"languages", "modality", "formats", "evidence_urls"}:
                if not isinstance(value, list) or not all(
                    isinstance(item, str) and item for item in value
                ):
                    raise ValueError(
                        f"{source_id}: {field} must be a list of nonempty strings"
                    )
            elif not isinstance(value, str) or not value.strip():
                raise ValueError(f"{source_id}: {field} must be a nonempty string")

        for url in [source["url"], *source["evidence_urls"]]:
            parsed = urlsplit(url)
            if (
                parsed.scheme not in {"http", "https"}
                or not parsed.hostname
                or parsed.username
            ):
                raise ValueError(f"{source_id}: invalid public URL")

    return registry["sources"]


def write_csv(path, fields, sources):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for source in sources:
            writer.writerow(
                {
                    field: " | ".join(source[field])
                    if isinstance(source[field], list)
                    else source[field]
                    for field in fields
                }
            )


def fetch_metadata(client, url, params):
    with client.stream("GET", url, params=params) as response:
        response.raise_for_status()
        body = bytearray()
        for chunk in response.iter_bytes(chunk_size=8192):
            if len(body) + len(chunk) > MAX_METADATA_BYTES:
                raise ValueError("Catalog metadata exceeded the response limit")
            body.extend(chunk)
        return json.loads(body)


def search_catalog(client, provider, query, limit):
    if provider == "github":
        payload = fetch_metadata(
            client,
            "https://api.github.com/search/repositories",
            {"q": f'"{query}" in:name,description,readme', "per_page": limit},
        )
        return [
            {"id": row["full_name"], "url": row["html_url"]} for row in payload["items"]
        ]

    category = "datasets" if provider == "hf-datasets" else "models"
    payload = fetch_metadata(
        client,
        f"https://huggingface.co/api/{category}",
        {"search": query, "limit": limit},
    )
    prefix = "datasets/" if category == "datasets" else ""
    return [
        {"id": row["id"], "url": f"https://huggingface.co/{prefix}{row['id']}"}
        for row in payload
    ]


def search(args):
    providers = args.provider or ["hf-datasets", "hf-models", "github"]
    queries = args.query or TARGET_QUERIES
    results = []
    with httpx.Client(
        timeout=10, headers={"User-Agent": "HimalayanLinguaAI/0.1 metadata"}
    ) as client:
        for provider in dict.fromkeys(providers):
            for query in dict.fromkeys(queries):
                row = {"provider": provider, "query": query, "results": []}
                try:
                    row["results"] = search_catalog(client, provider, query, args.limit)
                except (httpx.HTTPError, ValueError, KeyError, TypeError) as error:
                    row["error"] = str(error)
                results.append(row)
    print(
        json.dumps(
            {"review_status": "unverified leads", "searches": results},
            indent=2,
            ensure_ascii=True,
        )
    )
    return int(any("error" in result for result in results))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="Validate the local registry")

    listing = commands.add_parser("list", help="List reviewed records as JSON")
    listing.add_argument("--language", help="ISO 639-3 code")
    listing.add_argument("--access", choices=ACCESS)

    export = commands.add_parser("export", help="Regenerate dataset and licence CSVs")
    export.add_argument("--output-dir", type=Path, default=DEFAULT_REGISTRY.parent)

    live = commands.add_parser(
        "search", help="Search public metadata without downloading assets"
    )
    live.add_argument(
        "--provider", action="append", choices=("hf-datasets", "hf-models", "github")
    )
    live.add_argument("--query", action="append", help="Search term, repeatable")
    live.add_argument(
        "--limit", type=int, choices=range(1, 31), default=10, metavar="1-30"
    )
    args = parser.parse_args(argv)

    if args.command == "search":
        return search(args)
    try:
        sources = read_registry(args.registry)
        if args.command == "check":
            print(f"Validated {len(sources)} reviewed records")
        elif args.command == "list":
            matches = [
                source
                for source in sources
                if (not args.language or args.language in source["languages"])
                and (not args.access or args.access == source["access"])
            ]
            print(json.dumps(matches, indent=2, ensure_ascii=True))
        else:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            write_csv(args.output_dir / "DATASET_REGISTRY.csv", FIELDS, sources)
            write_csv(args.output_dir / "LICENCE_MATRIX.csv", LICENCE_FIELDS, sources)
    except (OSError, ValueError, TypeError, AttributeError) as error:
        print(f"Discovery registry: {error}", file=sys.stderr)
        return 1
    return 0
