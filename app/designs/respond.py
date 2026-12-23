"""What a caller receives for a question: the one response the API, the MCP server, and the eval use.

    responder = DesignResponder(get_settings())
    responder.respond(DesignSearchRequest(query="254 elevator 2025"), max_characters=6000).text()
    responder.get(item.id)  # the full record behind any design in a response

A full record is long, and a caller's budget usually ends before its specs begin. So the response
puts the most useful text first and can stop anywhere:

1. Each design, best first: what it is, then the specs, lessons, prototypes, and figures that are
   relevant to the question. Binder pages that answer something no returned record quotes are merged
   in by the same relevance score, marked as pages.
2. The rest of each design, in the same order.

A smaller budget therefore returns the start of what a larger one returns. Every spec and lesson
keeps its page and quote, and is left out whole when it does not fit.
"""

from concurrent.futures import ThreadPoolExecutor
from typing import Literal

from pydantic import BaseModel, Field

from app.catalog.models import CadLink
from app.designs.models import Coverage, Credit, DesignRecord, Evidence, Spec
from app.designs.search import DesignHit, DesignRetriever, DesignSearchRequest
from app.rag.config import Settings
from app.rag.models import MechanismType, Page, SearchRequest
from app.rag.retrieval import Retriever

# About 4,000 tokens: this text runs at roughly three characters per token.
DEFAULT_CHARACTERS = 12_000
# How many claims a design leads with. The minimum shows what a design is like when the question
# names no detail. The maximum leaves room for the next design.
FIRST_CLAIMS = (3, 6)
MAX_PAGES = 3
PAGE_CANDIDATES = 20
# Prose shorter than this is not worth starting when the budget runs out.
MIN_PROSE_CHARACTERS = 200


class Passage(BaseModel):
    """Text to show, with the binder pages to cite for it."""

    text: str
    pages: list[int]


class ResponseItem(BaseModel):
    """One design, the rest of a design already shown, or one binder page."""

    kind: Literal["design", "design_details", "page"]
    id: str = Field(description="A record id for designs, a page id for pages.")
    source_id: str
    team: str
    season: int
    mechanism: MechanismType | None = None
    score: float = Field(description="Relevance from 0 to 1, comparable between all items.")
    passages: list[Passage]
    credit: Credit | None = None
    cad: list[CadLink] = Field(default_factory=list)


class DesignResponse(BaseModel):
    query: str
    items: list[ResponseItem]
    coverage: Coverage
    abstention_reason: str | None = None
    omitted: int = Field(description="Passages cut or left out because the budget ran out.")

    def text(self) -> str:
        """The response as a model reads it. This is what `max_characters` limits."""
        if self.abstention_reason:
            return self.abstention_reason
        return "\n\n".join(
            "\n".join(passage.text for passage in item.passages) for item in self.items
        )


class _Claim(BaseModel):
    """Statements that share one quote, or one prototype or figure."""

    text: str
    pages: list[int]
    score: float = 0


class DesignResponder:
    def __init__(self, settings: Settings, designs: DesignRetriever | None = None) -> None:
        self.designs = designs or DesignRetriever(settings)
        # Pages are scored by the design reranker, so their scores compare with the designs'.
        self.pages = Retriever(
            settings.model_copy(
                update={
                    "rerank_model": settings.design_rerank_model,
                    "search_min_score": settings.design_search_min_score,
                }
            ),
            client=self.designs.client,
        )
        self.pool = ThreadPoolExecutor(4)

    def get(self, record_id: str) -> DesignRecord | None:
        """The full record. Ids from a replaced binder version are simply absent."""
        return self.designs.get(record_id)

    def respond(
        self, request: DesignSearchRequest, max_characters: int = DEFAULT_CHARACTERS
    ) -> DesignResponse:
        found = self.designs.search(request)
        items: list[ResponseItem] = []
        if found.hits:
            pages = self.pool.submit(self._supporting_pages, request, found.hits)
            claims = self._claims(request.query, found.hits)
            floor = self.designs.settings.design_search_min_score
            leads = [_lead_count(mine, floor) for mine in claims]
            designs, details = [], []
            for hit, mine, count in zip(found.hits, claims, leads, strict=True):
                designs.append(_lead(hit, mine[:count]))
                details.append(_details(hit, mine[count:]))
            items = [*_merge(designs, pages.result()), *details]
        kept, omitted = _fit(items, max_characters)
        return DesignResponse(
            query=request.query,
            items=kept,
            coverage=found.coverage,
            abstention_reason=found.abstention_reason,
            omitted=omitted,
        )

    def _claims(self, query: str, hits: list[DesignHit]) -> list[list[_Claim]]:
        """Each design's claims, most relevant to the query first."""
        claims = [_record_claims(hit.record) for hit in hits]
        documents = [
            f"Team {hit.record.team} {hit.record.season} {hit.record.name}. {claim.text}"
            for hit, mine in zip(hits, claims, strict=True)
            for claim in mine
        ]
        scores = iter(self.designs.voyage.rerank(query, documents))
        return [
            sorted(
                (claim.model_copy(update={"score": next(scores)}) for claim in mine),
                key=lambda claim: claim.score,
                reverse=True,
            )
            for mine in claims
        ]

    def _supporting_pages(
        self, request: DesignSearchRequest, hits: list[DesignHit]
    ) -> list[ResponseItem]:
        """The best pages from the returned robots' binders that no returned record quotes.

        A page that a record only lists, such as a strategy page that mentions the mechanism, still
        counts as missing, because nothing it says has reached the caller.
        """
        records = [hit.record for hit in hits]
        robots = {(record.team, record.season) for record in records}
        quoted = {
            (record.source_id, evidence.page) for record in records for evidence in _quotes(record)
        }
        ranked = self.pages.rank(
            SearchRequest(
                query=request.query,
                top_k=PAGE_CANDIDATES,
                team_numbers=sorted({team for team, _ in robots}),
                years=sorted({season for _, season in robots}),
                source_ids=request.source_ids,
                mechanism_types=request.mechanisms,
            )
        )
        return [
            _page_item(found.page, found.score)
            for found in ranked
            if found.score >= self.pages.settings.search_min_score
            and (found.page.team, found.page.year) in robots
            and (found.page.source_id, found.page.page) not in quoted
        ][:MAX_PAGES]


def _quotes(record: DesignRecord) -> list[Evidence]:
    specs = [*record.specs, *(spec for item in record.prototypes for spec in item.specs)]
    return [claim.evidence for claim in [*specs, *record.lessons]]


def _record_claims(record: DesignRecord) -> list[_Claim]:
    """Everything in a record that can be relevant on its own. Specs read from the same quote are
    one claim, so the quote is not repeated."""
    by_quote: dict[tuple[int, str], list[str]] = {}

    def add(text: str, evidence: Evidence) -> None:
        by_quote.setdefault((evidence.page, " ".join(evidence.quote.split())), []).append(text)

    for spec in record.specs:
        add(_spec_text(spec), spec.evidence)
    for lesson in record.lessons:
        add(f"Lesson: {lesson.text}", lesson.evidence)
    for prototype in record.prototypes:
        for spec in prototype.specs:
            add(f"Prototype {prototype.name}, {_spec_text(spec)}", spec.evidence)
    claims = [
        _Claim(text=f'- {"; ".join(texts)} (page {page}: "{quote}")', pages=[page])
        for (page, quote), texts in by_quote.items()
    ]
    claims += [
        _Claim(
            text=f"- Prototype, not on the final robot: {item.name}. {item.summary} "
            f"({_page_list(item.pages)})",
            pages=item.pages,
        )
        for item in record.prototypes
    ]
    claims += [
        _Claim(
            text=f"- Figure ({figure.kind.replace('_', ' ')}, page {figure.page}): "
            f"{figure.caption}",
            pages=[figure.page],
        )
        for figure in record.figures
    ]
    return claims


def _lead(hit: DesignHit, claims: list[_Claim]) -> ResponseItem:
    """What a design is, then the claims that bear on the question."""
    record = hit.record
    lines = [f"Design: {_heading(record)}", f"{record.summary} ({_page_list(record.pages)})"]
    lines += [f"CAD: {link.label} {link.url}" for link in record.cad]
    return _design_item("design", hit, lines, claims)


def _details(hit: DesignHit, claims: list[_Claim]) -> ResponseItem:
    """The rest of a design whose lead was already given."""
    record = hit.record
    # Prose may repeat a number that no quoted spec backs, so it says that it is a summary.
    lines = [
        f"More on {_heading(record)}",
        f"How it works, summarized from {_page_list(record.pages)}: {record.how_it_works}",
    ]
    lines += [
        f"{label}: {', '.join(values)}"
        for label, values in (
            ("Components", record.components),
            ("Materials", record.materials),
            ("Game pieces", record.game_pieces),
        )
        if values
    ]
    return _design_item("design_details", hit, lines, claims)


def _design_item(
    kind: Literal["design", "design_details"],
    hit: DesignHit,
    lines: list[str],
    claims: list[_Claim],
) -> ResponseItem:
    record = hit.record
    return ResponseItem(
        kind=kind,
        id=record.id,
        source_id=record.source_id,
        team=record.team,
        season=record.season,
        mechanism=record.mechanism,
        score=hit.score,
        passages=[
            Passage(text="\n".join(lines), pages=record.pages),
            *(Passage(text=claim.text, pages=claim.pages) for claim in claims),
        ],
        credit=record.credit,
        cad=record.cad,
    )


def _lead_count(claims: list[_Claim], floor: float) -> int:
    fewest, most = FIRST_CLAIMS
    relevant = sum(claim.score >= floor for claim in claims)
    return min(max(relevant, fewest), most)


def _page_item(page: Page, score: float) -> ResponseItem:
    description = page.description
    title = f" · {description.title}" if description else ""
    season = f"{page.year} {page.game or ''}".strip()
    lines = [
        f"Binder page, not a design record: Team {page.team} · {season} · page {page.page}{title}"
    ]
    if description:
        lines.append(description.summary)
    if page.text:
        lines.append(f"Page text: {page.text}")
    return ResponseItem(
        kind="page",
        id=page.id,
        source_id=page.source_id,
        team=page.team or "",
        season=page.year or 0,
        score=score,
        passages=[Passage(text="\n".join(lines), pages=[page.page])],
    )


def _merge(designs: list[ResponseItem], pages: list[ResponseItem]) -> list[ResponseItem]:
    """Put each page before the first design it beats, but never before the best design. The
    designs keep their own order."""
    merged, waiting = designs[:1], list(pages)
    for design in designs[1:]:
        while waiting and waiting[0].score > design.score:
            merged.append(waiting.pop(0))
        merged.append(design)
    return merged + waiting


def _fit(items: list[ResponseItem], max_characters: int) -> tuple[list[ResponseItem], int]:
    """The items that fit, and how many passages were cut or left out. Stops at the first passage
    that does not fit. An item's opening prose may be cut between words, but a claim never is."""
    kept: list[ResponseItem] = []
    total = sum(len(item.passages) for item in items)
    whole = 0
    left = max_characters
    for item in items:
        passages: list[Passage] = []
        for index, passage in enumerate(item.passages):
            separator = 1 if passages else 2 if kept else 0
            room = left - separator
            if len(passage.text) > room:
                if index == 0 and room >= MIN_PROSE_CHARACTERS:
                    cut = passage.text[:room].rsplit(maxsplit=1)[0]
                    passages.append(passage.model_copy(update={"text": cut}))
                left = 0
                break
            passages.append(passage)
            whole += 1
            left = room - len(passage.text)
        if passages:
            kept.append(item.model_copy(update={"passages": passages}))
        if left <= 0:
            break
    return kept, total - whole


def _heading(record: DesignRecord) -> str:
    name = record.credit.team_name
    team = f"Team {record.team}" + ("" if name == f"Team {record.team}" else f" {name}")
    season = f"{record.season} {record.game or ''}".strip()
    return f"{team} · {season} · {record.mechanism.replace('_', ' ')} · {record.name}"


def _spec_text(spec: Spec) -> str:
    return f"{spec.name}: {spec.value}{f' {spec.unit}' if spec.unit else ''}"


def _page_list(pages: list[int]) -> str:
    return f"page{'s' if len(pages) > 1 else ''} {', '.join(map(str, pages))}"
