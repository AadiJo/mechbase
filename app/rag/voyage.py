"""Voyage AI client: text embeddings, page-image embeddings, and reranking."""

import base64
import time
from pathlib import Path
from typing import Literal

import httpx

from app.rag.cache import DiskCache, cache_key, file_digest
from app.rag.config import Settings
from app.rag.image_cache import cached_resized_image

InputType = Literal["query", "document"]
TEXT_BATCH = 64
IMAGE_BATCH = 8
RETRY_STATUSES = {429, 500, 502, 503, 504}


class MissingVoyageApiKey(RuntimeError):
    pass


class Voyage:
    def __init__(self, settings: Settings) -> None:
        if not settings.voyage_api_key:
            raise MissingVoyageApiKey("VOYAGE_API_KEY is required for ingestion and search.")
        self.settings = settings
        self.client = httpx.Client(
            base_url="https://api.voyageai.com/v1",
            headers={"Authorization": f"Bearer {settings.voyage_api_key}"},
            timeout=httpx.Timeout(120, connect=10),
        )
        self.cache = DiskCache(settings.rag_state_dir, "embeddings")

    def embed_texts(self, texts: list[str], input_type: InputType) -> list[list[float]]:
        """Embed with the text model. Document embeddings are cached on disk."""
        model = self.settings.text_model
        keys = [cache_key(model, input_type, self.settings.embedding_dim, text) for text in texts]
        vectors = self._cached(keys) if input_type == "document" else [None] * len(texts)
        missing = [index for index, vector in enumerate(vectors) if vector is None]
        for start in range(0, len(missing), TEXT_BATCH):
            batch = missing[start : start + TEXT_BATCH]
            data = self._post(
                "/embeddings",
                {
                    "input": [texts[index] for index in batch],
                    "model": model,
                    "input_type": input_type,
                    "output_dimension": self.settings.embedding_dim,
                },
            )["data"]
            for index, item in zip(batch, data, strict=True):
                vectors[index] = item["embedding"]
                if input_type == "document":
                    self.cache.put(keys[index], item["embedding"])
        return [vector for vector in vectors if vector is not None]

    def embed_images(self, images: list[Path]) -> list[list[float]]:
        """Embed page images alone with the multimodal model, so the vector carries layout and
        shape rather than repeating the text vector. Cached on disk by image content."""
        model = self.settings.multimodal_model
        keys = [
            cache_key(
                model,
                self.settings.embedding_dim,
                self.settings.max_embed_image_side,
                file_digest(path),
            )
            for path in images
        ]
        vectors = self._cached(keys)
        missing = [index for index, vector in enumerate(vectors) if vector is None]
        resized_dir = self.settings.rag_state_dir / "cache" / "resized"
        for start in range(0, len(missing), IMAGE_BATCH):
            batch = missing[start : start + IMAGE_BATCH]
            inputs = []
            for index in batch:
                resized = cached_resized_image(
                    images[index], self.settings.max_embed_image_side, resized_dir
                )
                encoded = base64.b64encode(resized.read_bytes()).decode("ascii")
                inputs.append(
                    {
                        "content": [
                            {
                                "type": "image_base64",
                                "image_base64": f"data:image/jpeg;base64,{encoded}",
                            }
                        ]
                    }
                )
            data = self._post(
                "/multimodalembeddings",
                {
                    "inputs": inputs,
                    "model": model,
                    "input_type": "document",
                    "output_dimension": self.settings.embedding_dim,
                },
            )["data"]
            for index, item in zip(batch, data, strict=True):
                vectors[index] = item["embedding"]
                self.cache.put(keys[index], item["embedding"])
        return [vector for vector in vectors if vector is not None]

    def embed_image_query(self, text: str) -> list[float]:
        """Embed a text query into the multimodal space to match page images."""
        data = self._post(
            "/multimodalembeddings",
            {
                "inputs": [{"content": [{"type": "text", "text": text}]}],
                "model": self.settings.multimodal_model,
                "input_type": "query",
                "output_dimension": self.settings.embedding_dim,
            },
        )["data"]
        return data[0]["embedding"]

    def rerank(self, query: str, documents: list[str]) -> list[float]:
        """Relevance score in [0, 1] for each document, in input order."""
        if not documents:
            return []
        data = self._post(
            "/rerank",
            {"query": query, "documents": documents, "model": self.settings.rerank_model},
        )["data"]
        scores = [0.0] * len(documents)
        for item in data:
            scores[item["index"]] = float(item["relevance_score"])
        return scores

    def _cached(self, keys: list[str]) -> list[list[float] | None]:
        return [value if isinstance(value, list) else None for value in map(self.cache.get, keys)]

    def _post(self, path: str, payload: dict) -> dict:
        for attempt in range(5):
            try:
                response = self.client.post(path, json=payload)
            except (httpx.TimeoutException, httpx.TransportError):
                if attempt == 4:
                    raise
            else:
                if response.status_code not in RETRY_STATUSES or attempt == 4:
                    response.raise_for_status()
                    return response.json()
            time.sleep(2**attempt)
        raise AssertionError("unreachable")
