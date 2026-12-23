"""Build the design record index from the binders in DATA_DIR.

    python -m app.designs.ingest --data-dir data [--source-id 254-2023 ...]

Works like `app.rag.ingest`: describe pages, build a fresh `<alias>_<timestamp>` collection, check
it, then move DESIGN_COLLECTION_ALIAS to it. The page index is never touched. Every model output is
cached by content, so a full rebuild only pays for binders that changed.

The new index holds exactly the binders of this run. With `--source-id` that means only the named
ones, which is for trying a few binders, not for refreshing one in a full index.

Each binder's records, and everything the evidence checks dropped, are also written to
RAG_STATE_DIR/records/<source_id>.json for people to read.
"""

import argparse
import json
import sys
from datetime import UTC, datetime
from itertools import groupby
from pathlib import Path

from qdrant_client import QdrantClient, models

from app.designs.extract import BinderDesigns, DesignExtractor
from app.designs.models import DesignRecord
from app.rag.config import Settings, get_settings
from app.rag.describe import Describer
from app.rag.ingest import UPSERT_BATCH, build_pages, ingestion_lock, swap_alias
from app.rag.qdrant import FIGURE_VECTOR, SPARSE_VECTOR, TEXT_VECTOR, connect, point_id
from app.rag.sparse import document_vector, tokenize
from app.rag.voyage import Voyage

PAYLOAD_INDEXES = {
    "source_id": models.PayloadSchemaType.KEYWORD,
    "team": models.PayloadSchemaType.KEYWORD,
    "season": models.PayloadSchemaType.INTEGER,
    "mechanism": models.PayloadSchemaType.KEYWORD,
}


def build_design_index(
    settings: Settings, source_ids: list[str] | None = None, client: QdrantClient | None = None
) -> str:
    """Build a new collection of design records, swap the alias to it, and return its name."""
    client = client or connect(settings)
    pages = build_pages(settings, Describer(settings), source_ids)
    if not pages:
        raise RuntimeError(f"No matching PDF pages found in {settings.data_dir}.")
    binders = [list(group) for _, group in groupby(pages, key=lambda page: page.source_id)]
    print(f"writing design records for {len(binders)} binders", file=sys.stderr)
    results = DesignExtractor(settings).extract_all(binders)
    for result in results:
        _save(settings.rag_state_dir / "records", result)
    records = [record for result in results for record in result.records]
    if not records:
        raise RuntimeError("No mechanisms found in these binders; alias unchanged.")
    collection = _write_collection(settings, client, records)
    swap_alias(client, settings.design_collection_alias, collection)
    print(
        f"alias {settings.design_collection_alias} -> {collection} ({len(records)} records)",
        file=sys.stderr,
    )
    return collection


def _write_collection(settings: Settings, client: QdrantClient, records: list[DesignRecord]) -> str:
    voyage = Voyage(settings)
    documents = [record.document() for record in records]
    print(f"embedding {len(records)} records", file=sys.stderr)
    text_vectors = voyage.embed_texts(documents, "document")
    paths = [figure.path for record in records for figure in record.figures]
    figure_vectors = dict(
        zip(paths, voyage.embed_images([settings.artifact_dir / path for path in paths]))
    )
    average_length = sum(len(tokenize(document)) for document in documents) / len(documents)

    collection = (
        f"{settings.design_collection_alias}_{datetime.now(UTC).strftime('%Y%m%d%H%M%S%f')}"
    )
    client.create_collection(
        collection,
        vectors_config={
            TEXT_VECTOR: models.VectorParams(
                size=settings.embedding_dim, distance=models.Distance.COSINE
            ),
            # All of a record's figures live on its own point, so any one of them finds the record.
            FIGURE_VECTOR: models.VectorParams(
                size=settings.embedding_dim,
                distance=models.Distance.COSINE,
                multivector_config=models.MultiVectorConfig(
                    comparator=models.MultiVectorComparator.MAX_SIM
                ),
            ),
        },
        sparse_vectors_config={
            SPARSE_VECTOR: models.SparseVectorParams(modifier=models.Modifier.IDF)
        },
    )
    for field, schema in PAYLOAD_INDEXES.items():
        client.create_payload_index(collection, field, schema, wait=True)
    points = []
    for record, document, text_vector in zip(records, documents, text_vectors, strict=True):
        vector = {
            TEXT_VECTOR: text_vector,
            SPARSE_VECTOR: document_vector(document, average_length),
            # Embedded Qdrant fails to search a multivector that some points lack, so a record
            # without figures gets a zero vector, which matches nothing.
            FIGURE_VECTOR: [figure_vectors[figure.path] for figure in record.figures]
            or [[0.0] * settings.embedding_dim],
        }
        points.append(
            models.PointStruct(
                id=point_id(record.id), vector=vector, payload=record.model_dump(mode="json")
            )
        )
    for start in range(0, len(points), UPSERT_BATCH):
        client.upsert(collection, points[start : start + UPSERT_BATCH], wait=True)
    count = client.count(collection, exact=True).count
    if count != len(records):
        client.delete_collection(collection)
        raise RuntimeError(f"Indexed {count} records, not {len(records)}; alias unchanged.")
    return collection


def _save(directory: Path, result: BinderDesigns) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result.model_dump(mode="json"), indent=2, ensure_ascii=False)
    (directory / f"{result.source_id}.json").write_text(text + "\n", encoding="utf-8")
    quotes = sum(item.quote is not None for item in result.dropped)
    print(
        f"{result.source_id}: {len(result.records)} records, "
        f"{quotes} of {result.quotes_checked} quotes dropped, "
        f"{len(result.dropped) - quotes} other drops, "
        f"mechanism pages without a record: {result.pages_without_record or 'none'}",
        file=sys.stderr,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the FRC design record index.")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument(
        "--source-id",
        action="append",
        dest="source_ids",
        help="index only this binder, such as 254-2023; repeat for more",
    )
    args = parser.parse_args()
    settings = get_settings()
    if args.data_dir is not None:
        settings = settings.model_copy(update={"data_dir": args.data_dir})
    with ingestion_lock(settings.rag_state_dir):
        build_design_index(settings, args.source_ids)


if __name__ == "__main__":
    main()
