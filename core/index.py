"""ChromaDB publication index built from the CoS publication corpus.

Chroma 1.1.1 was checked live: list-valued metadata is rejected, so the CoS
author ids are stored as a pipe-delimited string. Grouping never parses that
metadata; ``get_pub_author_ids()`` builds the authoritative
``pub_id -> [faculty_id]`` map from the source DataFrame.

Embeddings are computed locally with the sentence-transformers model pinned in
config.yaml. The collection uses cosine space with normalized vectors, and the
same model name is recorded in collection metadata so a mismatched rebuild is
detected instead of silently returning meaningless distances.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any

import chromadb
import pandas as pd

from team_builder_submission_copy.core.config import get_settings
from team_builder_submission_copy.core.faculty import FacultyDataError, load_publications

COLLECTION_NAME = "publications"
CHROMA_BATCH_SIZE = 256
EMBED_BATCH_SIZE = 64

# Populated from the source DataFrame during build; never read from Chroma.
_PUB_AUTHOR_IDS: dict[str, list[str]] | None = None


class IndexingError(RuntimeError):
    """Base class for clear index failures."""


class IndexNotFoundError(IndexingError):
    """The user asked for a query before the collection was built."""


class IndexConfigError(IndexingError):
    """The existing collection was built with a different embedding model."""


class IndexBuildError(IndexingError):
    """The build failed or produced an inconsistent collection."""


@dataclass(frozen=True)
class IndexBuildReport:
    """Result of one ``build_index`` run."""

    collection: str
    embedding_model: str
    faculty_source: str
    device: str
    source_count: int
    indexed_count: int
    skipped_missing_text: int
    skipped_existing: bool
    elapsed_seconds: float


def _clean_text(value: Any) -> str:
    """Return stripped text, or an empty string for NA/None values."""
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        # pd.isna on a non-scalar raises; those values are not text fields.
        pass
    return str(value).strip()


def _collection_names(client: chromadb.PersistentClient) -> set[str]:
    """Return collection names across Chroma versions (objects or strings)."""
    return {
        getattr(collection, "name", str(collection))
        for collection in client.list_collections()
    }


def _get_client() -> chromadb.PersistentClient:
    """Open the persistent Chroma client at the configured data/chroma path."""
    return chromadb.PersistentClient(path=str(get_settings().chroma_dir))


@lru_cache(maxsize=1)
def _get_embedder(model_name: str) -> tuple[Any, str]:
    """Load and cache the pinned sentence-transformers model.

    CUDA is used when the installed torch build can see a usable GPU; otherwise
    the model runs on CPU. The model is lazy-imported so CLI help and unrelated
    modules do not pay the torch import cost.
    """
    import torch
    from sentence_transformers import SentenceTransformer

    # A machine with an old CUDA driver still has a working CPU; torch emits a
    # UserWarning while probing. Hide that noisy warning but keep the real
    # availability result so a usable GPU is still selected when present.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*CUDA initialization.*")
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(model_name, device=device)
    return model, device


def _ensure_index_compatibility(
    collection: Any, embedding_model: str, faculty_source: str
) -> dict[str, Any]:
    """Verify that a persisted collection matches the configured inputs."""
    metadata = collection.metadata or {}
    built_model = metadata.get("embedding_model")
    if built_model != embedding_model:
        raise IndexConfigError(
            f"collection {collection.name!r} was built with {built_model!r}, "
            f"but config.yaml uses {embedding_model!r}. "
            "Run `python -m core.index --build --force` to rebuild it."
        )

    built_source = metadata.get("faculty_source")
    if built_source is None:
        # Indexes created before Phase 9 predate this metadata and were CSV.
        if faculty_source != "csv":
            raise IndexConfigError(
                f"collection {collection.name!r} has no faculty_source "
                f"metadata; rebuild with --force before using "
                f"FACULTY_SOURCE={faculty_source!r}."
            )
    elif built_source != faculty_source:
        raise IndexConfigError(
            f"collection {collection.name!r} was built from "
            f"FACULTY_SOURCE={built_source!r}, but config uses "
            f"{faculty_source!r}. Use a separate CHROMA_DIR or rebuild "
            "with --force."
        )
    return metadata


def _publication_author_map(publications: pd.DataFrame) -> dict[str, list[str]]:
    """Build ``pub_id -> [faculty_id]`` from the source DataFrame."""
    return {
        str(row.pub_id): [str(author_id) for author_id in row.author_ids]
        for row in publications.itertuples(index=False)
    }


def get_pub_author_ids(force_reload: bool = False) -> dict[str, list[str]]:
    """Return the authoritative publication -> CoS author id mapping.

    The map is built from ``load_publications()``, not from Chroma metadata.
    A copy is returned so callers cannot mutate the module cache.
    """
    global _PUB_AUTHOR_IDS
    if _PUB_AUTHOR_IDS is None or force_reload:
        _PUB_AUTHOR_IDS = _publication_author_map(load_publications())
    return {
        pub_id: list(author_ids)
        for pub_id, author_ids in _PUB_AUTHOR_IDS.items()
    }


def _build_records(
    publications: pd.DataFrame,
) -> tuple[list[tuple[str, str, dict[str, Any]]], int, dict[str, list[str]]]:
    """Create document text and scalar metadata for every indexable paper.

    Papers with neither a title nor an abstract are skipped and counted. A
    paper with either one is indexed even if the other is missing.
    """
    records: list[tuple[str, str, dict[str, Any]]] = []
    author_map: dict[str, list[str]] = {}
    skipped_missing_text = 0

    for row in publications.itertuples(index=False):
        pub_id = str(row.pub_id)
        author_ids = [str(author_id) for author_id in row.author_ids]
        author_map[pub_id] = author_ids

        title = _clean_text(row.title)
        abstract = _clean_text(row.abstract)
        if not title and not abstract:
            skipped_missing_text += 1
            continue

        document = " ".join(
            part
            for part in (title, abstract, _clean_text(row.keywords))
            if part
        )
        year = int(row.year) if pd.notna(row.year) else -1
        citations = int(row.citations) if pd.notna(row.citations) else 0

        metadata = {
            "pub_id": pub_id,
            "year": year,
            "journal": _clean_text(row.journal),
            "citations": citations,
            # Chroma 1.1.1 rejects list metadata; use the documented string form.
            "author_ids": "|".join(author_ids),
        }
        records.append((pub_id, document, metadata))

    return records, skipped_missing_text, author_map


def _log_build(
    report: IndexBuildReport, force: bool, chroma_path: str, logs_dir: Any
) -> None:
    """Append one JSON line recording the build or skip."""
    logs_dir.mkdir(parents=True, exist_ok=True)
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "collection": report.collection,
        "embedding_model": report.embedding_model,
        "faculty_source": report.faculty_source,
        "device": report.device,
        "source_count": report.source_count,
        "indexed_count": report.indexed_count,
        "skipped_missing_text": report.skipped_missing_text,
        "skipped_existing": report.skipped_existing,
        "force": force,
        "elapsed_seconds": report.elapsed_seconds,
        "chroma_path": chroma_path,
    }
    with (logs_dir / "index_builds.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")


def build_index(force: bool = False) -> IndexBuildReport:
    """Build the publication collection, or skip it when it already exists.

    ``force=True`` deletes the existing collection and rebuilds it. The build
    is wrapped so a failure mid-insert deletes the partial collection rather
    than leaving an index that looks complete but is not.
    """
    started = time.perf_counter()
    settings = get_settings()
    client = _get_client()
    existing_names = _collection_names(client)

    if COLLECTION_NAME in existing_names and not force:
        collection = client.get_collection(COLLECTION_NAME)
        metadata = _ensure_index_compatibility(
            collection,
            settings.embedding_model,
            settings.faculty_source,
        )
        report = IndexBuildReport(
            collection=COLLECTION_NAME,
            embedding_model=settings.embedding_model,
            faculty_source=str(
                metadata.get("faculty_source", "csv")
            ),
            device=str(metadata.get("device", "unknown")),
            source_count=int(metadata.get("source_count", 0)),
            indexed_count=int(collection.count()),
            skipped_missing_text=int(metadata.get("skipped_missing_text", 0)),
            skipped_existing=True,
            elapsed_seconds=round(time.perf_counter() - started, 3),
        )
        _log_build(
            report,
            force=False,
            chroma_path=str(settings.chroma_dir),
            logs_dir=settings.logs_dir,
        )
        return report

    if COLLECTION_NAME in existing_names:
        client.delete_collection(COLLECTION_NAME)

    publications = load_publications()
    records, skipped_missing_text, author_map = _build_records(publications)

    # Keep the grouping map in memory for the current process.
    global _PUB_AUTHOR_IDS
    _PUB_AUTHOR_IDS = author_map

    if not records:
        raise IndexBuildError(
            "no publications have a title or abstract, so the index would be empty"
        )

    try:
        model, device = _get_embedder(settings.embedding_model)
    except Exception as exc:
        raise IndexBuildError(
            f"could not load embedding model {settings.embedding_model!r}: {exc}"
        ) from exc

    dimension_getter = getattr(model, "get_embedding_dimension", None)
    if dimension_getter is None:
        dimension_getter = model.get_sentence_embedding_dimension
    dimension = int(dimension_getter())

    try:
        collection = client.create_collection(
            name=COLLECTION_NAME,
            metadata={
                "hnsw:space": "cosine",
                "embedding_model": settings.embedding_model,
                "faculty_source": settings.faculty_source,
                "embedding_dimension": dimension,
                "device": device,
                "source_count": len(publications),
                "indexed_count": len(records),
                "skipped_missing_text": skipped_missing_text,
                "built_at": datetime.now(timezone.utc).isoformat(),
            },
        )
    except Exception as exc:
        raise IndexBuildError(
            f"could not create collection {COLLECTION_NAME!r}: {exc}"
        ) from exc

    last_progress = 0
    try:
        for start in range(0, len(records), CHROMA_BATCH_SIZE):
            batch = records[start : start + CHROMA_BATCH_SIZE]
            ids = [record[0] for record in batch]
            documents = [record[1] for record in batch]
            metadatas = [record[2] for record in batch]

            embeddings = model.encode(
                documents,
                batch_size=EMBED_BATCH_SIZE,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            collection.add(
                ids=ids,
                documents=documents,
                embeddings=embeddings.tolist(),
                metadatas=metadatas,
            )

            done = min(start + CHROMA_BATCH_SIZE, len(records))
            if done == len(records) or done - last_progress >= 2000:
                print(f"  indexed {done:,}/{len(records):,} publications")
                last_progress = done
    except Exception as exc:
        # Do not leave a half-built collection that would later look usable.
        try:
            client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass
        raise IndexBuildError(f"index build failed during insert: {exc}") from exc

    actual_count = int(collection.count())
    if actual_count != len(records):
        raise IndexBuildError(
            f"collection contains {actual_count:,} records, expected "
            f"{len(records):,}"
        )

    report = IndexBuildReport(
        collection=COLLECTION_NAME,
        embedding_model=settings.embedding_model,
        faculty_source=settings.faculty_source,
        device=device,
        source_count=len(publications),
        indexed_count=len(records),
        skipped_missing_text=skipped_missing_text,
        skipped_existing=False,
        elapsed_seconds=round(time.perf_counter() - started, 3),
    )
    _log_build(
        report,
        force=force,
        chroma_path=str(settings.chroma_dir),
        logs_dir=settings.logs_dir,
    )
    return report


def query(text: str, k: int) -> list[tuple[str, float]]:
    """Return the top ``k`` publication ids and cosine distances.

    Results are sorted by ``(distance, pub_id)`` so ties cannot depend on
    Chroma's internal ordering. The query embedding uses the same pinned model
    and normalization as the indexed documents.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("query text must be a non-empty string")
    if k < 1:
        raise ValueError("k must be at least 1")

    settings = get_settings()
    client = _get_client()
    if COLLECTION_NAME not in _collection_names(client):
        raise IndexNotFoundError(
            f"no {COLLECTION_NAME!r} collection in {settings.chroma_dir}; "
            "run `python -m core.index --build` first"
        )

    collection = client.get_collection(COLLECTION_NAME)
    _ensure_index_compatibility(
        collection,
        settings.embedding_model,
        settings.faculty_source,
    )

    count = int(collection.count())
    if count == 0:
        return []

    try:
        model, _ = _get_embedder(settings.embedding_model)
    except Exception as exc:
        raise IndexingError(
            f"could not load embedding model {settings.embedding_model!r}: {exc}"
        ) from exc

    vector = model.encode(
        [text],
        batch_size=1,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )[0]

    results = collection.query(
        query_embeddings=[vector.tolist()],
        n_results=min(k, count),
        include=["distances"],
    )
    ids = (results.get("ids") or [[]])[0]
    distances = (results.get("distances") or [[]])[0]

    pairs = [
        (str(pub_id), float(distance))
        for pub_id, distance in zip(ids, distances)
    ]
    pairs.sort(key=lambda pair: (pair[1], pair[0]))
    return pairs


def _main() -> None:
    """Phase 4 done check: build the index and run a semantic query."""
    parser = argparse.ArgumentParser(
        description="Build or query the ChromaDB publication index."
    )
    commands = parser.add_mutually_exclusive_group(required=True)
    commands.add_argument("--build", action="store_true", help="Build the index.")
    commands.add_argument("--query", type=str, help="Semantic query text.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Delete and rebuild an existing collection.",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=None,
        help="Number of query results (default: top_k from config.yaml).",
    )
    args = parser.parse_args()

    settings = get_settings()
    try:
        if args.build:
            report = build_index(force=args.force)
            print("Index build complete:")
            print(f"  collection:              {report.collection}")
            print(f"  embedding model:         {report.embedding_model}")
            print(f"  faculty source:          {report.faculty_source}")
            print(f"  device:                  {report.device}")
            print(f"  source publications:     {report.source_count:,}")
            print(f"  indexed publications:    {report.indexed_count:,}")
            print(
                "  skipped (no title and no abstract): "
                f"{report.skipped_missing_text:,}"
            )
            print(f"  skipped existing index:  {report.skipped_existing}")
            print(f"  elapsed:                 {report.elapsed_seconds:.1f}s")
            if report.skipped_existing:
                print(
                    "  note: the collection already existed; use --force to rebuild."
                )
            return

        k = args.k if args.k is not None else settings.top_k
        results = query(args.query, k)
        print(f"Query: {args.query!r} (k={k})")
        if not results:
            print("No results.")
            return

        publications = load_publications()
        by_id = {
            str(row.pub_id): row for row in publications.itertuples(index=False)
        }
        for rank, (pub_id, distance) in enumerate(results, start=1):
            row = by_id.get(pub_id)
            if row is None:
                print(f"{rank:2d}. {pub_id}  distance={distance:.4f}")
                continue
            print(
                f"{rank:2d}. {pub_id}  distance={distance:.4f}  "
                f"{row.year}  {_clean_text(row.journal)}  {row.title}"
            )
    except (IndexingError, FacultyDataError, ValueError) as exc:
        raise SystemExit(f"Phase 4 check failed: {exc}") from exc


if __name__ == "__main__":
    _main()
