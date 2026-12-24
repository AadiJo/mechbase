"""Search and page reads over the index that `app.rag.ingest` builds.

Search runs three retrievers in one Qdrant call (dense text, BM25, page image), fuses them with
reciprocal rank fusion, then reranks the fused pages with a cross-encoder. Rerank scores are
comparable across queries, so one threshold decides when to abstain.

A comparison retrieves each named robot separately and returns the best page of each one first, so
a robot with many good pages cannot hide the others. A robot whose best page is under the threshold
still gets that page, marked weak.

Teams and seasons that the question clearly names become filters, and a search for a robot that is
not indexed declines before it costs anything. See `app.rag.query` and `app.rag.grounding`.
"""

from collections.abc import Collection
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import cached_property
from typing import Literal

from qdrant_client import QdrantClient, models

from app.catalog.store import load_catalog
from app.rag import grounding
from app.rag.config import Settings
from app.rag.grounding import IndexedBinder
from app.rag.models import (
    AppliedFilters,
    FilterName,
    Page,
    PageView,
    ScoreBand,
    SearchRequest,
    SearchResponse,
    SearchResult,
    SimilarPagesResponse,
    SourceCredit,
    SourceSummary,
)
from app.rag.qdrant import IMAGE_VECTOR, SPARSE_VECTOR, TEXT_VECTOR, connect, point_id
from app.rag.query import read_filters
from app.rag.sparse import query_vector
from app.rag.voyage import Voyage

PREFETCH_LIMIT = 50
# The reranker reads at most this much of each page document.
RERANK_DOCUMENT_CHARS = 6000
# A page with less text than this keeps its specs in the image.
IMAGE_ONLY_CHARS = 200
SCROLL_PAGE = 256
SimilarityReason = Literal["text", "shape", "both"]


@dataclass
class ScoredPage:
    page: Page
    score: float
    debug: dict = field(default_factory=dict)


@dataclass
class QueryVectors:
    text: list[float]
    image: list[float]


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
        self.catalog = load_catalog(settings.catalog_path)
        self._binders: tuple[str, list[IndexedBinder]] | None = None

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

    def binders(self) -> list[IndexedBinder]:
        """Every indexed binder. Read once per index build, since a build never changes."""
        collection = self.revision()
        cached = self._binders
        if cached and cached[0] == collection:
            return cached[1]
        pages: dict[str, list[dict]] = {}
        fields = ["source_id", "team", "year", "description.mechanism_types"]
        for payload in self._scroll(None, collection=collection, fields=fields):
            pages.setdefault(payload["source_id"], []).append(payload)
        binders = [
            IndexedBinder(
                source_id=source_id,
                team=payloads[0].get("team"),
                year=payloads[0].get("year"),
                mechanism_types=frozenset(
                    mechanism
                    for payload in payloads
                    for mechanism in (payload.get("description") or {}).get("mechanism_types", [])
                ),
            )
            for source_id, payloads in pages.items()
        ]
        self._binders = (collection, binders)
        return binders

    def rank(self, request: SearchRequest) -> list[ScoredPage]:
        """Hybrid retrieval plus rerank, best first, with no abstention threshold applied.

        Uses only the filters in the request. `search` is what reads them from the question.
        """
        query = request.query.strip()
        return self._rank(request, self._embed_query(query)) if query else []

    def _embed_query(self, query: str) -> QueryVectors:
        image = self.pool.submit(self.voyage.embed_image_query, query)
        return QueryVectors(self.voyage.embed_texts([query], "query")[0], image.result())

    def _rank(
        self, request: SearchRequest, vectors: QueryVectors, sides: Collection[list[str]] = ()
    ) -> list[ScoredPage]:
        """`sides` are the source ids of each robot in a comparison. They share the candidates."""
        query = request.query.strip()
        requests = [request.model_copy(update={"source_ids": side}) for side in sides] or [request]
        limit = max(1, self.settings.rerank_candidates // len(requests))
        responses = self.client.query_batch_points(
            self.alias, [self._fusion(item, vectors, limit) for item in requests]
        )
        fused = [point for response in responses for point in response.points]
        pages = [Page.model_validate(point.payload) for point in fused]
        scores = self.voyage.rerank(
            query, [page.document()[:RERANK_DOCUMENT_CHARS] for page in pages]
        )
        ranked = [
            ScoredPage(page, score, {"fusion_rank": rank, "fusion_score": point.score})
            for page, score, point, rank in zip(
                pages,
                scores,
                fused,
                (rank for response in responses for rank in range(1, len(response.points) + 1)),
                strict=True,
            )
        ]
        ranked.sort(key=lambda item: item.score, reverse=True)
        return ranked[: request.top_k]

    def _fusion(
        self, request: SearchRequest, vectors: QueryVectors, limit: int
    ) -> models.QueryRequest:
        """One hybrid query: dense text, page image, and BM25, fused by rank."""
        sparse = query_vector(request.query.strip())
        query_filter = _filter(request)
        prefetch = [
            models.Prefetch(
                query=vectors.text,
                using=TEXT_VECTOR,
                filter=query_filter,
                limit=PREFETCH_LIMIT,
            ),
            models.Prefetch(
                query=vectors.image, using=IMAGE_VECTOR, filter=query_filter, limit=PREFETCH_LIMIT
            ),
        ]
        if sparse.indices:
            prefetch.append(
                models.Prefetch(
                    query=sparse, using=SPARSE_VECTOR, filter=query_filter, limit=PREFETCH_LIMIT
                )
            )
        return models.QueryRequest(
            prefetch=prefetch,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
            with_payload=True,
        )

    def search(self, request: SearchRequest) -> SearchResponse:
        binders = self.binders()
        filters = _applied_filters(request, binders)
        matching = [binder for binder in binders if grounding.matches(binder, filters)]
        covered = grounding.coverage(filters, matching)
        response = SearchResponse(
            query=request.query,
            results=[],
            applied_filters=filters,
            coverage=covered,
            evidence_limits=grounding.evidence_limits(covered, matching),
        )
        if not request.query.strip():
            response.abstention_reason = "The query was empty."
            return response
        if not matching:
            response.abstention_reason = grounding.not_indexed(
                filters, binders
            ) + grounding.question_hint(filters)
            return response

        vectors = self._embed_query(request.query.strip())
        resolved = request.model_copy(
            update={
                "team_numbers": filters.team_numbers,
                "years": filters.years,
                "top_k": self.settings.rerank_candidates,
            }
        )
        sides = grounding.compared(filters, matching)
        ranked = self._rank(resolved, vectors, sides.values())
        floor = self.settings.search_min_score
        # A page about one robot answers only part of a comparison, so it can score under the cutoff
        # even when it holds that robot's answer. The best page of each side is kept regardless.
        leads: dict[str, ScoredPage] = {}
        if any(item.score >= floor for item in ranked):
            for item in ranked:
                side = next((s for s, ids in sides.items() if item.page.source_id in ids), None)
                if side:
                    leads.setdefault(side, item)
        lead_ids = {item.page.id for item in leads.values()}
        relevant = [item for item in ranked if item.score >= floor or item.page.id in lead_ids]
        weak = [side for side, item in leads.items() if item.score < floor]
        if weak:
            response.evidence_limits.append(grounding.weak_sides(weak))
        if request.sort == "newest":
            relevant.sort(key=lambda item: (item.page.year or 0, item.score), reverse=True)
        elif request.sort == "oldest":
            relevant.sort(key=lambda item: (item.page.year or 9999, -item.score))
        else:
            relevant.sort(key=lambda item: item.page.id not in lead_ids)
        returned = relevant[: request.top_k]
        response.results = [
            self.result(item.page, item.score, debug=item.debug if request.debug else {})
            for item in returned
        ]
        response.season_results = grounding.season_results(
            (item.page.team, item.page.year) for item in returned
        )
        covered.candidate_pages = len(ranked)
        covered.weak_pages_dropped = len(ranked) - len(relevant)
        covered.returned_pages = len(returned)
        if grounding.asks_about_results(vectors.text, *self._question_examples):
            response.unanswered = grounding.results_not_in_binders(response.season_results)
        if not returned:
            response.abstention_reason = (
                "No indexed page was relevant enough to this query and filter set."
                + grounding.question_hint(filters)
            )
        return response

    @cached_property
    def _question_examples(self) -> tuple[list[list[float]], list[list[float]]]:
        """Embedded once per process, on the first search."""
        results = grounding.RESULT_QUESTIONS
        vectors = self.voyage.embed_texts([*results, *grounding.DESIGN_QUESTIONS], "query")
        return vectors[: len(results)], vectors[len(results) :]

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
        request = SearchRequest(
            query="",
            team_numbers=team_numbers or [],
            years=years or [],
            source_ids=source_ids or [],
        )
        query_filter = _filter(request)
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
        binders = self.binders()
        filters = _applied_filters(request, binders)
        matching = [binder for binder in binders if grounding.matches(binder, filters)]
        covered = grounding.coverage(filters, matching)
        covered.candidate_pages = len(fused)
        covered.returned_pages = len(results)
        return SimilarPagesResponse(
            seed=self.view(seed),
            results=results,
            applied_filters=filters,
            coverage=covered,
            evidence_limits=grounding.evidence_limits(covered, matching),
            season_results=grounding.season_results((item.team, item.year) for item in results),
            abstention_reason=None if results else "No similar pages matched this filter set.",
        )

    def credit(self, source_id: str, source_version: str) -> SourceCredit:
        """Looked up when read, so a catalog correction needs no new index."""
        return grounding.source_credit(self.catalog.get(source_id), source_version)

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
                    credit=self.credit(first.source_id, first.source_version),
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
            components_in_image=(
                description.components
                if description and len(page.text.strip()) < IMAGE_ONLY_CHARS
                else []
            ),
            page_image_url=self.settings.artifact_url(page.page_image),
            figure_urls=[self.settings.artifact_url(figure.path) for figure in page.figures],
            page_context_url=context_url,
            page_text_url=f"{context_url}/text",
            credit=self.credit(page.source_id, page.source_version),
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
            # Similarity scores are on another scale, so the rerank bands do not apply to them.
            score_band="relevant" if similarity_reason else self.score_band(score),
            artifact_url=view.page_image_url,
            linked_artifact_urls=view.figure_urls,
            similarity_reason=similarity_reason,
            debug=debug or {},
        )

    def score_band(self, score: float) -> ScoreBand:
        floor = self.settings.search_min_score
        if score < floor:
            return "weak"
        if score >= floor + (1 - floor) * 0.5:
            return "strong"
        if score >= floor + (1 - floor) * 0.2:
            return "good"
        return "relevant"

    def _scroll(
        self,
        scroll_filter: models.Filter | None,
        *,
        collection: str | None = None,
        fields: list[str] | None = None,
    ) -> list[dict]:
        payloads: list[dict] = []
        offset = None
        while True:
            records, offset = self.client.scroll(
                collection or self.alias,
                scroll_filter=scroll_filter,
                limit=SCROLL_PAGE,
                offset=offset,
                with_payload=fields or True,
                with_vectors=False,
            )
            payloads.extend(record.payload for record in records if record.payload)
            if offset is None:
                return payloads


def _applied_filters(request: SearchRequest, binders: list[IndexedBinder]) -> AppliedFilters:
    """The request's filters, with empty teams and seasons filled in from the question."""
    filters = AppliedFilters(
        team_numbers=list(dict.fromkeys(request.team_numbers)),
        years=list(dict.fromkeys(request.years)),
        source_ids=list(dict.fromkeys(request.source_ids)),
        mechanism_types=list(dict.fromkeys(request.mechanism_types)),
        sort=request.sort,
    )
    names: tuple[FilterName, ...] = ("team_numbers", "years", "source_ids", "mechanism_types")
    filters.origins = {name: "caller" for name in names if getattr(filters, name)}
    if request.filters_from_question:
        teams = {binder.team for binder in binders if binder.team}
        named = read_filters(request.query, teams, datetime.now(UTC).year + 1)
        if named.teams and not filters.team_numbers:
            filters.team_numbers = named.teams
            filters.origins["team_numbers"] = "question"
        if named.seasons and not filters.years:
            filters.years = named.seasons
            filters.origins["years"] = "question"
    return filters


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
