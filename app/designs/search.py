"""Search design records built by `app.designs.ingest`.

    retriever = DesignRetriever(get_settings())
    retriever.search(DesignSearchRequest(query="254 elevator gear ratio"))

Clear teams and seasons in the query become filters. A mechanism is only a filter when the caller
passes `mechanisms`; in the query it is left to ranking, except that search abstains when no
matching record has any mechanism the query names. Dense text, BM25, and figure
retrieval run in one Qdrant call and are fused by rank, and a cross-encoder scores the result. A
robot's second record of a mechanism comes after every other robot's best one.
"""

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from typing import Annotated

from pydantic import BaseModel, Field
from qdrant_client import QdrantClient, models

from app.designs.models import Coverage, DesignRecord
from app.designs.query import read_filters
from app.rag.config import Settings
from app.rag.models import MechanismType, SeasonFilter, SourceIdFilter, TeamFilter
from app.rag.qdrant import FIGURE_VECTOR, SPARSE_VECTOR, TEXT_VECTOR, connect, point_id
from app.rag.sparse import query_vector
from app.rag.voyage import Voyage

PREFETCH_LIMIT = 50
SCROLL_PAGE = 256


class DesignSearchRequest(BaseModel):
    """Teams and seasons given here replace the ones the query names."""

    query: str = Field(max_length=8000)
    top_k: int = Field(default=10, ge=1, le=100)
    team_numbers: Annotated[list[TeamFilter], Field(max_length=50)] = Field(default_factory=list)
    seasons: Annotated[list[SeasonFilter], Field(max_length=35)] = Field(default_factory=list)
    mechanisms: Annotated[list[MechanismType], Field(max_length=14)] = Field(default_factory=list)
    source_ids: Annotated[list[SourceIdFilter], Field(max_length=50)] = Field(default_factory=list)


class DesignHit(BaseModel):
    record: DesignRecord
    score: float


class DesignSearchResponse(BaseModel):
    query: str
    hits: list[DesignHit]
    coverage: Coverage = Field(description="What the index holds for the filters that were used.")
    abstention_reason: str | None = None


class _Robot(BaseModel):
    """The payload fields that coverage and filters need."""

    source_id: str
    team: str
    season: int
    mechanism: MechanismType


class DesignRetriever:
    def __init__(
        self,
        settings: Settings,
        client: QdrantClient | None = None,
        voyage: Voyage | None = None,
    ) -> None:
        self.settings = settings
        self.client = client or connect(settings)
        self._voyage = voyage
        self.alias = settings.design_collection_alias
        self.pool = ThreadPoolExecutor(4)

    @property
    def voyage(self) -> Voyage:
        if self._voyage is None:
            self._voyage = Voyage(
                self.settings.model_copy(update={"rerank_model": self.settings.design_rerank_model})
            )
        return self._voyage

    def search(self, request: DesignSearchRequest) -> DesignSearchResponse:
        query = request.query.strip()
        indexed = self._scan(None)
        teams = sorted({item.team for item in indexed}, key=int)
        seasons = sorted({item.season for item in indexed})
        named = read_filters(query, set(teams), datetime.now(UTC).year + 1)
        wanted = request.model_copy(
            update={
                "team_numbers": request.team_numbers or named.teams,
                "seasons": request.seasons or named.seasons,
            }
        )
        matching = [item for item in indexed if _matches(item, wanted)]
        coverage = _coverage(matching)

        def abstain(reason: str) -> DesignSearchResponse:
            return DesignSearchResponse(
                query=request.query, hits=[], coverage=coverage, abstention_reason=reason
            )

        if not query:
            return abstain("The query is empty.")
        if wanted.team_numbers and not set(wanted.team_numbers) & set(teams):
            return abstain(
                f"No indexed binder is from team {_either(wanted.team_numbers)}. "
                f"Indexed teams: {', '.join(teams)}."
            )
        if wanted.seasons and not set(wanted.seasons) & set(seasons):
            return abstain(
                f"No indexed binder is from the {_either(wanted.seasons)} season. "
                f"Indexed seasons: {', '.join(map(str, seasons))}."
            )
        if not coverage.designs:
            return abstain(f"No indexed design matches {_filter_text(wanted)}.")
        # Ranking alone would answer "6459 climber" with that robot's elevator, because the team
        # matches. One named mechanism that does exist is enough to leave everything to ranking.
        present = {item.mechanism for item in matching}
        if not request.mechanisms and named.mechanisms and not present & set(named.mechanisms):
            asked = wanted.model_copy(update={"mechanisms": named.mechanisms})
            return abstain(
                f"No indexed design matches {_filter_text(asked)}. Mechanisms indexed there: "
                f"{', '.join(sorted(item.replace('_', ' ') for item in present))}."
            )

        ranked = self._rank(query, _filter(wanted))
        relevant = [hit for hit in ranked if hit.score >= self.settings.design_search_min_score]
        if not relevant:
            return abstain("No indexed design was relevant enough to this query.")
        return DesignSearchResponse(
            query=request.query,
            hits=_robots_first(relevant)[: request.top_k],
            coverage=coverage,
        )

    def get(self, record_id: str) -> DesignRecord | None:
        """A record by id. Ids from a replaced binder version are simply absent."""
        found = self.client.retrieve(self.alias, [point_id(record_id)], with_payload=True)
        return DesignRecord.model_validate(found[0].payload) if found else None

    def coverage(
        self,
        team_numbers: Sequence[str],
        seasons: Sequence[int],
        mechanisms: Sequence[MechanismType],
    ) -> Coverage:
        """What the index holds for these filters. An empty filter matches everything."""
        return _coverage(
            self._scan(_conditions(team=team_numbers, season=seasons, mechanism=mechanisms))
        )

    def _rank(self, query: str, query_filter: models.Filter | None) -> list[DesignHit]:
        """Hybrid retrieval plus rerank, best first, with no threshold applied."""
        dense = self.pool.submit(self.voyage.embed_texts, [query], "query")
        figure = self.pool.submit(self.voyage.embed_image_query, query)
        sparse = query_vector(query)
        searches: list[tuple[str, list[float] | list[list[float]] | models.SparseVector]] = [
            (TEXT_VECTOR, dense.result()[0]),
            (FIGURE_VECTOR, [figure.result()]),
        ]
        if sparse.indices:
            searches.append((SPARSE_VECTOR, sparse))
        fused = self.client.query_points(
            self.alias,
            prefetch=[
                models.Prefetch(query=vector, using=name, filter=query_filter, limit=PREFETCH_LIMIT)
                for name, vector in searches
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=self.settings.rerank_candidates,
            with_payload=True,
        ).points
        records = [DesignRecord.model_validate(point.payload) for point in fused]
        scores = self.voyage.rerank(query, [record.document(captions=True) for record in records])
        hits = [
            DesignHit(record=record, score=score)
            for record, score in zip(records, scores, strict=True)
        ]
        return sorted(hits, key=lambda hit: hit.score, reverse=True)

    def _scan(self, scroll_filter: models.Filter | None) -> list[_Robot]:
        found: list[_Robot] = []
        offset = None
        while True:
            points, offset = self.client.scroll(
                self.alias,
                scroll_filter=scroll_filter,
                limit=SCROLL_PAGE,
                offset=offset,
                with_payload=list(_Robot.model_fields),
                with_vectors=False,
            )
            found += [_Robot.model_validate(point.payload) for point in points]
            if offset is None:
                return found


def _robots_first(ranked: list[DesignHit]) -> list[DesignHit]:
    """Move a robot's further records of one mechanism to the end, so one binder cannot fill the
    top. They stay in the results because they can be different designs, such as climbing hooks and
    a separate partner lift."""
    best: dict[tuple[str, int, MechanismType], DesignHit] = {}
    further: list[DesignHit] = []
    for hit in ranked:
        key = (hit.record.team, hit.record.season, hit.record.mechanism)
        if best.setdefault(key, hit) is not hit:
            further.append(hit)
    return [*best.values(), *further]


def _coverage(items: list[_Robot]) -> Coverage:
    return Coverage(
        designs=len(items),
        robots=len({(item.team, item.season) for item in items}),
        teams=sorted({item.team for item in items}, key=int),
        seasons=sorted({item.season for item in items}),
        # Season results are joined by a later change.
        robots_with_results=0,
    )


def _matches(item: _Robot, request: DesignSearchRequest) -> bool:
    return (
        (not request.team_numbers or item.team in request.team_numbers)
        and (not request.seasons or item.season in request.seasons)
        and (not request.mechanisms or item.mechanism in request.mechanisms)
        and (not request.source_ids or item.source_id in request.source_ids)
    )


def _filter(request: DesignSearchRequest) -> models.Filter | None:
    return _conditions(
        team=request.team_numbers,
        season=request.seasons,
        mechanism=request.mechanisms,
        source_id=request.source_ids,
    )


def _conditions(**fields: Sequence[str] | Sequence[int]) -> models.Filter | None:
    conditions: list[models.Condition] = [
        models.FieldCondition(key=key, match=models.MatchAny(any=list(values)))
        for key, values in fields.items()
        if values
    ]
    return models.Filter(must=conditions) if conditions else None


def _filter_text(request: DesignSearchRequest) -> str:
    parts = [
        f"{label} {_either(values)}"
        for label, values in (
            ("team", request.team_numbers),
            ("season", request.seasons),
            ("mechanism", [item.replace("_", " ") for item in request.mechanisms]),
            ("binder", request.source_ids),
        )
        if values
    ]
    return ", ".join(parts)


def _either(values: Sequence[str] | Sequence[int]) -> str:
    return " or ".join(map(str, values))
