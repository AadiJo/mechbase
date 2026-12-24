"""Search and page reads over the index that `app.rag.ingest` builds.

Search runs three retrievers in one Qdrant call (dense text, BM25, page image), fuses them with
reciprocal rank fusion, then reranks the fused pages with a cross-encoder. Rerank scores are
comparable across queries, so one threshold decides when to abstain.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Literal

from qdrant_client import QdrantClient, models

from app.rag.config import Settings
from app.rag.models import (
    Page,
    PageView,
    ScoreBand,
    SearchCoverage,
    SearchRequest,
    SearchResponse,
    SearchResult,
    SimilarPagesResponse,
    SourceSummary,
)
from app.rag.qdrant import IMAGE_VECTOR, SPARSE_VECTOR, TEXT_VECTOR, connect, point_id
from app.rag.sparse import query_vector
from app.rag.voyage import Voyage

PREFETCH_LIMIT = 50
# The reranker reads at most this much of each page document.
RERANK_DOCUMENT_CHARS = 6000
SCROLL_PAGE = 256
SimilarityReason = Literal["text", "shape", "both"]


@dataclass
class ScoredPage:
    page: Page
    score: float
    debug: dict = field(default_factory=dict)


class Retriever:
    def __init__(
        self,
        settings: Settings,
        client: QdrantClient | None = None,
        voyage: Voyage | None = None,
    ) -> None:
        self.settings = settings
        self.client = client or connect(settings)
        self._voyage = voyage
        self.alias = settings.collection_alias
        self.pool = ThreadPoolExecutor(4)

    @property
    def voyage(self) -> Voyage:
        if self._voyage is None:
            self._voyage = Voyage(self.settings)
        return self._voyage

    def revision(self) -> str:
        """The collection the alias points at. Changes on every ingestion."""
        return next(
            (
                item.collection_name
                for item in self.client.get_aliases().aliases
                if item.alias_name == self.alias
            ),
            "missing",
        )

    def rank(self, request: SearchRequest) -> list[ScoredPage]:
        """Hybrid retrieval plus rerank, best first, with no abstention threshold applied."""
        query = request.query.strip()
        if not query:
            return []
        dense = self.pool.submit(self.voyage.embed_texts, [query], "query")
        image = self.pool.submit(self.voyage.embed_image_query, query)
        sparse = query_vector(query)
        query_filter = _filter(request)
        prefetch = [
            models.Prefetch(
                query=dense.result()[0],
                using=TEXT_VECTOR,
                filter=query_filter,
                limit=PREFETCH_LIMIT,
            ),
            models.Prefetch(
                query=image.result(), using=IMAGE_VECTOR, filter=query_filter, limit=PREFETCH_LIMIT
            ),
        ]
        if sparse.indices:
            prefetch.append(
                models.Prefetch(
                    query=sparse, using=SPARSE_VECTOR, filter=query_filter, limit=PREFETCH_LIMIT
                )
            )
        fused = self.client.query_points(
            self.alias,
            prefetch=prefetch,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=self.settings.rerank_candidates,
            with_payload=True,
        ).points
        pages = [Page.model_validate(point.payload) for point in fused]
        scores = self.voyage.rerank(
            query, [page.document()[:RERANK_DOCUMENT_CHARS] for page in pages]
        )
        ranked = [
            ScoredPage(page, score, {"fusion_rank": rank + 1, "fusion_score": point.score})
            for rank, (page, score, point) in enumerate(zip(pages, scores, fused, strict=True))
        ]
        ranked.sort(key=lambda item: item.score, reverse=True)
        return ranked[: request.top_k]

    def search(self, request: SearchRequest) -> SearchResponse:
        ranked = self.rank(request.model_copy(update={"top_k": self.settings.rerank_candidates}))
        relevant = [item for item in ranked if item.score >= self.settings.search_min_score]
        if request.sort == "newest":
            relevant.sort(key=lambda item: (item.page.year or 0, item.score), reverse=True)
        elif request.sort == "oldest":
            relevant.sort(key=lambda item: (item.page.year or 9999, -item.score))
        results = [
            self.result(item.page, item.score, debug=item.debug if request.debug else {})
            for item in relevant[: request.top_k]
        ]
        abstention_reason = None
        if not results:
            abstention_reason = (
                "No indexed page was relevant enough to this query and filter set."
                if ranked
                else "No indexed pages matched this filter set."
            )
        return SearchResponse(
            query=request.query,
            results=results,
            coverage=SearchCoverage(
                candidate_pages=len(ranked),
                weak_pages_dropped=len(ranked) - len(relevant),
                returned_pages=len(results),
            ),
            abstention_reason=abstention_reason,
        )

    def similar(
        self,
        page_id: str,
        top_k: int,
        *,
        team_numbers: list[str] | None = None,
        years: list[int] | None = None,
        source_ids: list[str] | None = None,
    ) -> SimilarPagesResponse | None:
        """Pages near a seed page by text embedding, image embedding, or both."""
        seed = self.page(page_id)
        if seed is None:
            return None
        query_filter = _filter(
            SearchRequest(
                query="",
                team_numbers=team_numbers or [],
                years=years or [],
                source_ids=source_ids or [],
            )
        )
        lists: dict[str, list[models.ScoredPoint]] = {}
        for vector in (TEXT_VECTOR, IMAGE_VECTOR):
            lists[vector] = self.client.query_points(
                self.alias,
                query=point_id(seed.id),
                using=vector,
                query_filter=query_filter,
                limit=top_k * 3,
                with_payload=True,
            ).points
        fused: dict[str, tuple[float, Page, set[str]]] = {}
        for vector, points in lists.items():
            for rank, point in enumerate(points):
                page = Page.model_validate(point.payload)
                if page.id == seed.id:
                    continue
                score, _page, vectors = fused.get(page.id, (0.0, page, set()))
                fused[page.id] = (score + 1 / (60 + rank), page, vectors | {vector})
        ranked = sorted(fused.values(), key=lambda item: item[0], reverse=True)[:top_k]
        results = [
            self.result(page, score, similarity_reason=_similarity_reason(vectors))
            for score, page, vectors in ranked
        ]
        return SimilarPagesResponse(
            seed=self.view(seed),
            results=results,
            coverage=SearchCoverage(candidate_pages=len(fused), returned_pages=len(results)),
            abstention_reason=None if results else "No similar pages matched this filter set.",
        )

    def page(self, page_id: str) -> Page | None:
        return self.pages([page_id]).get(page_id)

    def pages(self, page_ids: list[str]) -> dict[str, Page]:
        """Pages by id. Ids from a replaced binder version are simply absent."""
        if not page_ids:
            return {}
        records = self.client.retrieve(
            self.alias, [point_id(page_id) for page_id in page_ids], with_payload=True
        )
        found = {
            page.id: page for page in (Page.model_validate(record.payload) for record in records)
        }
        return {page_id: found[page_id] for page_id in page_ids if page_id in found}

    def source_pages(
        self, source_id: str, first: int | None = None, last: int | None = None
    ) -> list[Page]:
        """Pages of one binder in page order, optionally limited to a page range."""
        conditions: list[models.Condition] = [_match("source_id", [source_id])]
        if first is not None or last is not None:
            conditions.append(
                models.FieldCondition(key="page", range=models.Range(gte=first, lte=last))
            )
        return sorted(
            (
                Page.model_validate(payload)
                for payload in self._scroll(models.Filter(must=conditions))
            ),
            key=lambda page: page.page,
        )

    def page_by_number(self, source_pdf: str, page: int) -> Page | None:
        source_id = source_pdf.removesuffix(".pdf")
        return next(iter(self.source_pages(source_id, page, page)), None)

    def list_sources(
        self,
        *,
        team_numbers: list[str] | None = None,
        years: list[int] | None = None,
        source_ids: list[str] | None = None,
    ) -> list[SourceSummary]:
        conditions = [
            condition
            for condition in (
                _match("team", team_numbers or []),
                _match("year", years or []),
                _match("source_id", source_ids or []),
            )
            if condition is not None
        ]
        by_source: dict[str, list[Page]] = {}
        for payload in self._scroll(models.Filter(must=conditions) if conditions else None):
            page = Page.model_validate(payload)
            by_source.setdefault(page.source_id, []).append(page)
        summaries = []
        for pages in by_source.values():
            pages.sort(key=lambda page: page.page)
            first = pages[0]
            samples = [figure.path for page in pages for figure in page.figures][:3] or [
                page.page_image for page in pages[:3]
            ]
            summaries.append(
                SourceSummary(
                    source_id=first.source_id,
                    source_version=first.source_version,
                    source_pdf=first.source_pdf,
                    source_url=first.source_url,
                    team=first.team,
                    year=first.year,
                    game=first.game,
                    page_count=first.page_count,
                    figure_count=sum(len(page.figures) for page in pages),
                    sample_image_urls=[self.settings.artifact_url(path) for path in samples],
                    indexed_at=first.indexed_at,
                )
            )
        return sorted(summaries, key=lambda source: (-(source.year or 0), source.source_id))

    def view(self, page: Page) -> PageView:
        description = page.description
        context_url = f"/pages/{page.source_pdf}/{page.page}"
        return PageView(
            id=page.id,
            source_id=page.source_id,
            source_version=page.source_version,
            source_pdf=page.source_pdf,
            source_url=page.source_url,
            team=page.team,
            year=page.year,
            game=page.game,
            page=page.page,
            page_count=page.page_count,
            section=page.section,
            title=description.title if description else None,
            summary=description.summary if description else None,
            mechanism_types=description.mechanism_types if description else [],
            text=page.text,
            page_image_url=self.settings.artifact_url(page.page_image),
            figure_urls=[self.settings.artifact_url(figure.path) for figure in page.figures],
            page_context_url=context_url,
            page_text_url=f"{context_url}/text",
        )

    def result(
        self,
        page: Page,
        score: float,
        *,
        debug: dict | None = None,
        similarity_reason: SimilarityReason | None = None,
    ) -> SearchResult:
        view = self.view(page)
        return SearchResult(
            **view.model_dump(),
            score=score,
            score_band=self.score_band(score),
            artifact_url=view.page_image_url,
            linked_artifact_urls=view.figure_urls,
            similarity_reason=similarity_reason,
            debug=debug or {},
        )

    def score_band(self, score: float) -> ScoreBand:
        floor = self.settings.search_min_score
        if score >= floor + (1 - floor) * 0.5:
            return "strong"
        if score >= floor + (1 - floor) * 0.2:
            return "good"
        return "relevant"

    def _scroll(self, scroll_filter: models.Filter | None) -> list[dict]:
        payloads: list[dict] = []
        offset = None
        while True:
            records, offset = self.client.scroll(
                self.alias,
                scroll_filter=scroll_filter,
                limit=SCROLL_PAGE,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            payloads.extend(record.payload for record in records if record.payload)
            if offset is None:
                return payloads


def _filter(request: SearchRequest) -> models.Filter | None:
    conditions = [
        condition
        for condition in (
            _match("team", request.team_numbers),
            _match("year", request.years),
            _match("source_id", request.source_ids),
            _match("description.mechanism_types", list(request.mechanism_types)),
        )
        if condition is not None
    ]
    return models.Filter(must=conditions) if conditions else None


def _match(key: str, values: list[str] | list[int]) -> models.FieldCondition | None:
    unique = list(dict.fromkeys(values))
    if not unique:
        return None
    return models.FieldCondition(key=key, match=models.MatchAny(any=unique))


def _similarity_reason(vectors: set[str]) -> SimilarityReason:
    if vectors == {TEXT_VECTOR, IMAGE_VECTOR}:
        return "both"
    return "shape" if vectors == {IMAGE_VECTOR} else "text"
