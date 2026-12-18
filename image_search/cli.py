"""Command line: ``image-search serve | ingest | reindex``."""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path

from .config import Settings
from .engine import NewImage, build_engine

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"}
MANIFEST_COLUMNS = ("path", "title", "source_url", "tags")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="image-search", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="run the web UI and HTTP API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)

    ingest = sub.add_parser("ingest", help="add image files or folders to the catalog")
    ingest.add_argument("paths", nargs="*", type=Path, help="image files or folders")
    ingest.add_argument("--recursive", "-r", action="store_true", help="descend into subfolders")
    ingest.add_argument(
        "--manifest",
        type=Path,
        help="CSV with columns path,title,source_url,tags (tags separated by '|'); "
        "paths are relative to the CSV file",
    )

    sub.add_parser("reindex", help="re-embed the whole catalog with the configured model")

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    # httpx logs full request URLs at INFO, and SerpApi URLs carry the API key.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    settings = Settings()

    if args.command == "serve":
        return _serve(settings, args.host, args.port)
    if args.command == "ingest":
        if not args.paths and args.manifest is None:
            parser.error("give image paths, --manifest, or both")
        return _ingest(settings, args.paths, args.recursive, args.manifest)
    return _reindex(settings)


def _serve(settings: Settings, host: str, port: int) -> int:
    import uvicorn

    from .api import create_app

    # One process only: the vector index lives in memory and must see every write.
    uvicorn.run(create_app(settings), host=host, port=port, workers=1)
    return 0


def _ingest(settings: Settings, paths: list[Path], recursive: bool, manifest: Path | None) -> int:
    jobs: list[tuple[Path, dict[str, str]]] = []
    try:
        jobs.extend((p, {}) for p in _collect_files(paths, recursive))
        if manifest is not None:
            jobs.extend(_read_manifest(manifest))
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if not jobs:
        print("no images found", file=sys.stderr)
        return 1

    engine = build_engine(settings)
    added = existing = failed = 0
    try:
        batch_size = settings.embed_batch_size
        for start in range(0, len(jobs), batch_size):
            batch = jobs[start : start + batch_size]
            items: list[NewImage] = []
            readable: list[Path] = []
            for path, meta in batch:
                try:
                    data = path.read_bytes()
                except OSError as exc:
                    print(f"failed  {path}: {exc}", file=sys.stderr)
                    failed += 1
                    continue
                readable.append(path)
                items.append(
                    NewImage(
                        data=data,
                        original_name=path.name,
                        title=meta.get("title"),
                        source_url=meta.get("source_url"),
                        tags=[t for t in meta.get("tags", "").split("|") if t.strip()],
                    )
                )
            for path, result in zip(readable, engine.add_images(items), strict=True):
                if result.error is not None:
                    print(f"failed  {path}: {result.error}", file=sys.stderr)
                    failed += 1
                elif result.created:
                    added += 1
                else:
                    existing += 1
            print(f"processed {min(start + batch_size, len(jobs))}/{len(jobs)}")
    finally:
        engine.close()

    print(f"done: {added} added, {existing} already indexed, {failed} failed")
    return 1 if failed and not added and not existing else 0


def _reindex(settings: Settings) -> int:
    engine = build_engine(settings, allow_model_change=True)
    try:
        count = engine.reindex(progress=lambda done, total: print(f"reindexed {done}/{total}"))
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        engine.close()
    print(f"done: {count} images embedded with {engine.model_id}")
    return 0


def _collect_files(paths: list[Path], recursive: bool) -> Iterator[Path]:
    for path in paths:
        if path.is_dir():
            candidates = path.rglob("*") if recursive else path.iterdir()
            yield from sorted(
                p for p in candidates if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
            )
        elif path.is_file():
            yield path
        else:
            raise ValueError(f"{path} does not exist")


def _read_manifest(manifest: Path) -> list[tuple[Path, dict[str, str]]]:
    base = manifest.parent
    with manifest.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "path" not in reader.fieldnames:
            raise ValueError(f"{manifest} needs a header row with a 'path' column")
        unknown = set(reader.fieldnames) - set(MANIFEST_COLUMNS)
        if unknown:
            raise ValueError(f"{manifest} has unknown columns: {', '.join(sorted(unknown))}")
        rows = []
        for line, row in enumerate(reader, start=2):
            if not (row.get("path") or "").strip():
                raise ValueError(f"{manifest}:{line}: empty path")
            meta = {k: (v or "").strip() for k, v in row.items() if k != "path"}
            rows.append((base / row["path"].strip(), meta))
        return rows


if __name__ == "__main__":
    raise SystemExit(main())
