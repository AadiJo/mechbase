"""Build the search index from every binder in DATA_DIR.

    python -m app.rag.ingest

Each run builds a fresh Qdrant collection named `<alias>_<timestamp>` from all binders, checks its
point count, then moves the alias to it in one atomic call. Readers only ever query the alias, so
they see the old index or the new one, never a mix. Extraction output, page descriptions, and
embeddings are cached by content hash, so a rebuild only pays for pages that changed.

The previous collection is kept so in-flight reads finish; older ones and their artifacts are
deleted.
"""

import argparse
import fcntl
import re
import shutil
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from qdrant_client import QdrantClient, models

from app.rag.config import Settings, get_settings
from app.rag.describe import Describer, PageToDescribe
from app.rag.extract import extract_source
from app.rag.models import Page
from app.rag.qdrant import IMAGE_VECTOR, SPARSE_VECTOR, TEXT_VECTOR, connect, point_id
from app.rag.sources import GAME_NAMES, iter_pdfs
from app.rag.sparse import document_vector, tokenize
from app.rag.voyage import Voyage

UPSERT_BATCH = 64
VERSION_DIR = re.compile(r"[0-9a-f]{16}")
PAYLOAD_INDEXES = {
    "id": models.PayloadSchemaType.KEYWORD,
    "source_id": models.PayloadSchemaType.KEYWORD,
    "team": models.PayloadSchemaType.KEYWORD,
    "year": models.PayloadSchemaType.INTEGER,
    "page": models.PayloadSchemaType.INTEGER,
    "description.mechanism_types": models.PayloadSchemaType.KEYWORD,
}


def build_pages(
    settings: Settings, describer: Describer, source_ids: list[str] | None = None
) -> list[Page]:
    """Extract and describe every page of every binder in DATA_DIR, or of the named ones."""
    indexed_at = datetime.now(UTC).isoformat()
    pages: list[Page] = []
    for source in iter_pdfs(settings.data_dir):
        if source_ids and source.source_id not in source_ids:
            continue
        print(f"extracting {source.path.name}", file=sys.stderr)
        game = GAME_NAMES.get(source.year) if source.year else None
        for extracted in extract_source(source, settings.artifact_dir, settings.render_dpi):
            pages.append(
                Page(
                    id=f"{source.source_id}:{source.source_version}:p{extracted.page}",
                    source_id=source.source_id,
                    source_version=source.source_version,
                    source_pdf=source.path.name,
                    source_url=source.source_url,
                    team=source.team,
                    year=source.year,
                    game=game,
                    page=extracted.page,
                    page_count=extracted.page_count,
                    section=extracted.section,
                    text=extracted.text,
                    page_image=extracted.page_image,
                    figures=extracted.figures,
                    indexed_at=indexed_at,
                )
            )
    print(f"describing {len(pages)} pages", file=sys.stderr)
    descriptions = describer.describe_all(
        [
            PageToDescribe(
                image=settings.artifact_dir / page.page_image,
                text=page.text,
                page=page.page,
                page_count=page.page_count,
                team=page.team,
                season=" ".join(str(part) for part in (page.year, page.game) if part) or "unknown",
            )
            for page in pages
        ]
    )
    return [
        page.model_copy(update={"description": description})
        for page, description in zip(pages, descriptions, strict=True)
    ]


def build_index(settings: Settings, client: QdrantClient | None = None) -> str:
    """Build a new collection, swap the alias to it, and return its name."""
    client = client or connect(settings)
    voyage = Voyage(settings)
    pages = build_pages(settings, Describer(settings))
    if not pages:
        raise RuntimeError(f"No PDF pages found in {settings.data_dir}.")

    documents = [page.document() for page in pages]
    print(f"embedding {len(pages)} pages", file=sys.stderr)
    text_vectors = voyage.embed_texts(documents, "document")
    image_vectors = voyage.embed_images([settings.artifact_dir / page.page_image for page in pages])
    average_length = sum(len(tokenize(document)) for document in documents) / len(documents)

    collection = f"{settings.collection_alias}_{datetime.now(UTC).strftime('%Y%m%d%H%M%S%f')}"
    vector = models.VectorParams(size=settings.embedding_dim, distance=models.Distance.COSINE)
    client.create_collection(
        collection,
        vectors_config={TEXT_VECTOR: vector, IMAGE_VECTOR: vector},
        sparse_vectors_config={
            SPARSE_VECTOR: models.SparseVectorParams(modifier=models.Modifier.IDF)
        },
    )
    for field, schema in PAYLOAD_INDEXES.items():
        client.create_payload_index(collection, field, schema, wait=True)
    points = [
        models.PointStruct(
            id=point_id(page.id),
            vector={
                TEXT_VECTOR: text_vector,
                IMAGE_VECTOR: image_vector,
                SPARSE_VECTOR: document_vector(document, average_length),
            },
            payload=page.model_dump(mode="json"),
        )
        for page, document, text_vector, image_vector in zip(
            pages, documents, text_vectors, image_vectors, strict=True
        )
    ]
    for start in range(0, len(points), UPSERT_BATCH):
        client.upsert(collection, points[start : start + UPSERT_BATCH], wait=True)
    count = client.count(collection, exact=True).count
    if count != len(pages):
        client.delete_collection(collection)
        raise RuntimeError(f"Indexed {count} points but expected {len(pages)}; alias unchanged.")

    kept = swap_alias(client, settings.collection_alias, collection)
    print(f"alias {settings.collection_alias} -> {collection} ({count} pages)", file=sys.stderr)
    _prune_artifacts(client, settings, kept)
    return collection


def swap_alias(client: QdrantClient, alias: str, collection: str) -> set[str]:
    """Point the alias at a finished collection and drop all but it and the one it replaces.

    Returns the collections that were kept. Shared by page and design ingestion.
    """
    previous = _alias_target(client, alias)
    operations: list[models.AliasOperations] = []
    if previous:
        operations.append(
            models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name=alias))
        )
    operations.append(
        models.CreateAliasOperation(
            create_alias=models.CreateAlias(collection_name=collection, alias_name=alias)
        )
    )
    client.update_collection_aliases(operations)
    kept = {name for name in (collection, previous) if name}
    for name in _collections(client, alias) - kept:
        client.delete_collection(name)
    return kept


def _collections(client: QdrantClient, alias: str) -> set[str]:
    """Every collection built for an alias. Names are `<alias>_<timestamp>`."""
    built = re.compile(rf"{re.escape(alias)}_\d+")
    return {
        item.name for item in client.get_collections().collections if built.fullmatch(item.name)
    }


def _alias_target(client: QdrantClient, alias: str) -> str | None:
    return next(
        (item.collection_name for item in client.get_aliases().aliases if item.alias_name == alias),
        None,
    )


def _prune_artifacts(client: QdrantClient, settings: Settings, kept: set[str]) -> None:
    """Delete artifacts that no kept page collection and no design collection uses."""
    used: set[tuple[str, str]] = set()
    for collection in kept | _collections(client, settings.design_collection_alias):
        offset = None
        while True:
            records, offset = client.scroll(
                collection,
                limit=256,
                offset=offset,
                with_payload=["source_id", "source_version"],
                with_vectors=False,
            )
            used.update(
                (str(record.payload["source_id"]), str(record.payload["source_version"]))
                for record in records
                if record.payload
            )
            if offset is None:
                break
    if not settings.artifact_dir.is_dir():
        return
    # Only touch directories this module wrote: <source_id>/<16 hex content hash>/.
    for source_dir in settings.artifact_dir.iterdir():
        if not source_dir.is_dir() or source_dir.is_symlink():
            continue
        for version_dir in source_dir.iterdir():
            if (
                version_dir.is_dir()
                and not version_dir.is_symlink()
                and VERSION_DIR.fullmatch(version_dir.name)
                and (source_dir.name, version_dir.name) not in used
            ):
                shutil.rmtree(version_dir)
        if not any(source_dir.iterdir()):
            source_dir.rmdir()


@contextmanager
def ingestion_lock(state_dir: Path) -> Iterator[None]:
    state_dir.mkdir(parents=True, exist_ok=True)
    with (state_dir / "ingest.lock").open("a") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another ingestion is already running.") from exc
        yield


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the FRC binder search index.")
    parser.add_argument("--data-dir", type=Path, default=None)
    args = parser.parse_args()
    settings = get_settings()
    if args.data_dir is not None:
        settings = settings.model_copy(update={"data_dir": args.data_dir})
    with ingestion_lock(settings.rag_state_dir):
        build_index(settings)


if __name__ == "__main__":
    main()
