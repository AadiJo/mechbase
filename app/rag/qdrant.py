from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient

from app.rag.config import Settings

TEXT_VECTOR = "text"
IMAGE_VECTOR = "image"
SPARSE_VECTOR = "bm25"
# Design records only: one vector per figure, matched by the best one.
FIGURE_VECTOR = "figures"


def connect(settings: Settings) -> QdrantClient:
    """Connect to a Qdrant server, or open embedded storage for a path or ":memory:"."""
    target = settings.qdrant_url
    if target.startswith(("http://", "https://")):
        return QdrantClient(url=target, timeout=int(settings.qdrant_timeout_seconds))
    if target == ":memory:":
        return QdrantClient(location=":memory:")
    return QdrantClient(path=target)


def point_id(page_id: str) -> str:
    """Qdrant point id for a page id. Deterministic, so reads need no lookup table."""
    return str(uuid5(NAMESPACE_URL, page_id))
