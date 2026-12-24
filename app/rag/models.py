from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, Field, HttpUrl, StringConstraints

from app.catalog.models import CadLink
from app.results.models import SeasonResult

SearchSort = Literal["relevance", "newest", "oldest"]
# `weak` is below the relevance cutoff. Only a comparison returns it, for a robot with nothing better.
ScoreBand = Literal["weak", "relevant", "good", "strong"]
PageKind = Literal[
    "mechanism",
    "robot_overview",
    "software_controls",
    "electrical",
    "strategy",
    "manufacturing",
    "team_info",
    "cover_or_contents",
    "other",
]
MechanismType = Literal[
    "drivetrain",
    "intake",
    "indexer",
    "shooter",
    "turret",
    "hood",
    "elevator",
    "arm",
    "wrist",
    "end_effector",
    "climber",
    "hopper",
    "vision",
    "bumpers",
]
TeamFilter = Annotated[str, StringConstraints(strip_whitespace=True, pattern=r"^\d{1,5}$")]
SeasonFilter = Annotated[int, Field(ge=1992, le=2100)]
SourceIdFilter = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=160)
]


class SourceDoc(BaseModel):
    """One binder PDF on disk. `source_version` is a content hash, so edits get new ids."""

    path: Path
    source_id: str
    source_version: str
    team: str | None
    year: int | None
    source_url: str | None = None


class PageDescription(BaseModel):
    """What a vision model saw on a page. Indexed alongside the PDF text."""

    title: str = Field(description="Short heading for the page, at most 8 words.")
    page_kind: PageKind
    mechanism_types: list[MechanismType] = Field(
        description="Mechanisms this page substantially shows or explains. Empty if none."
    )
    summary: str = Field(
        description=(
            "2 to 4 sentences on what the page shows and how the design works, including what "
            "is only visible in images or CAD renders."
        )
    )
    components: list[str] = Field(
        description="Specific motors, sensors, materials, gear ratios, and purchased parts."
    )
    game_pieces: list[str] = Field(description="Game pieces the page handles or mentions.")
    search_terms: list[str] = Field(
        description="Other words a student might search for this page, including synonyms."
    )


class Figure(BaseModel):
    path: str = Field(description="Path relative to ARTIFACT_DIR.")
    width: int
    height: int


class Page(BaseModel):
    """One binder page: the single unit that is indexed, searched, and returned."""

    id: str
    source_id: str
    source_version: str
    source_pdf: str
    source_url: str | None = None
    team: str | None = None
    year: int | None = None
    game: str | None = None
    page: int
    page_count: int
    section: str | None = None
    text: str = ""
    description: PageDescription | None = None
    page_image: str = Field(description="Path relative to ARTIFACT_DIR.")
    figures: list[Figure] = Field(default_factory=list)
    indexed_at: str

    def document(self) -> str:
        """The text that dense embedding, BM25, and the reranker all see for this page.

        A header with team, season, and game comes first because students search by them.
        """
        season = " ".join(str(part) for part in (self.year, self.game) if part)
        lines = [
            " · ".join(
                part
                for part in (
                    f"Team {self.team}" if self.team else None,
                    season or None,
                    f"page {self.page} of {self.page_count}",
                )
                if part
            )
        ]
        if self.section:
            lines.append(f"Section: {self.section}")
        if self.description:
            description = self.description
            lines.append(f"Title: {description.title}")
            mechanisms = ", ".join(description.mechanism_types) or "none"
            lines.append(f"Page type: {description.page_kind}. Mechanisms: {mechanisms}.")
            lines.append(f"Summary: {description.summary}")
            for label, values in (
                ("Components", description.components),
                ("Game pieces", description.game_pieces),
                ("Search terms", description.search_terms),
            ):
                if values:
                    lines.append(f"{label}: {', '.join(values)}")
        if self.text:
            lines.append(f"Page text:\n{self.text}")
        return "\n".join(lines)


class SearchRequest(BaseModel):
    """`team_numbers` and `years` left empty are read from the query when it clearly names them.

    Values given here replace the ones the query names. `filters_from_question=False` turns the
    reading off, so a caller can undo a wrong guess.
    """

    query: str = Field(max_length=8000)
    top_k: int = Field(default=10, ge=1, le=100)
    team_numbers: Annotated[list[TeamFilter], Field(max_length=50)] = Field(default_factory=list)
    years: Annotated[list[SeasonFilter], Field(max_length=35)] = Field(default_factory=list)
    source_ids: Annotated[list[SourceIdFilter], Field(max_length=50)] = Field(default_factory=list)
    mechanism_types: Annotated[list[MechanismType], Field(max_length=14)] = Field(
        default_factory=list
    )
    sort: SearchSort = "relevance"
    filters_from_question: bool = True
    debug: bool = False


FilterName = Literal["team_numbers", "years", "source_ids", "mechanism_types"]


class AppliedFilters(BaseModel):
    team_numbers: list[str] = Field(default_factory=list)
    years: list[int] = Field(default_factory=list)
    source_ids: list[str] = Field(default_factory=list)
    mechanism_types: list[MechanismType] = Field(default_factory=list)
    sort: SearchSort = "relevance"
    origins: dict[FilterName, Literal["caller", "question"]] = Field(
        default_factory=dict,
        description=(
            "Where each filter in use came from. `question` means it was read from the query text "
            "and may be wrong: pass the right value, or filters_from_question=false."
        ),
    )


class SearchCoverage(BaseModel):
    """What was searched, then what the index holds for the filters that were applied."""

    candidate_pages: int = 0
    weak_pages_dropped: int = 0
    returned_pages: int = 0
    binders: int = 0
    robots: int = 0
    robots_with_results: int = 0
    teams: list[str] = Field(default_factory=list)
    years: list[int] = Field(default_factory=list)
    missing_teams: list[str] = Field(
        default_factory=list, description="Requested teams with no binder under these filters."
    )
    missing_years: list[int] = Field(
        default_factory=list, description="Requested seasons with no binder under these filters."
    )


class SourceCredit(BaseModel):
    """Who published the binder and where. Copied from the binder catalog, never from a page."""

    team_name: str | None = None
    binder_title: str | None = None
    release_url: HttpUrl | None = Field(
        default=None, description="Page where the team released the binder. Link this as credit."
    )
    pdf_url: HttpUrl | None = Field(default=None, description="The team's original PDF.")
    cad: list[CadLink] = Field(
        default_factory=list, description="CAD the team shared for this robot. Links only."
    )
    note: str | None = Field(default=None, description="Set when the original source is unknown.")


class SeasonResultGap(BaseModel):
    season: int
    teams_without_results: list[str]
    note: str


class SeasonResults(BaseModel):
    """How the robots in a response did. Whole robot and drive team, never one mechanism."""

    robots: list[SeasonResult] = Field(default_factory=list)
    notes: list[SeasonResultGap] = Field(
        default_factory=list, description="Why a robot has no result, or what a season's lack."
    )


class PageView(BaseModel):
    """A page as returned over HTTP, with public URLs instead of artifact paths."""

    id: str
    source_id: str
    source_version: str
    source_pdf: str
    source_url: str | None = None
    team: str | None = None
    year: int | None = None
    game: str | None = None
    page: int
    page_count: int
    section: str | None = None
    title: str | None = None
    summary: str | None = None
    mechanism_types: list[MechanismType] = Field(default_factory=list)
    text: str
    components_in_image: list[str] = Field(
        default_factory=list,
        description=(
            "Parts and ratios a model read from the page image. Filled only when the page has "
            "almost no text. Check the image before quoting a number."
        ),
    )
    page_image_url: str
    figure_urls: list[str] = Field(default_factory=list)
    page_context_url: str
    page_text_url: str
    credit: SourceCredit


class SearchResult(PageView):
    score: float
    score_band: ScoreBand
    # Aliases kept for the web frontend, which renders these two fields.
    artifact_url: str
    linked_artifact_urls: list[str] = Field(default_factory=list)
    similarity_reason: Literal["text", "shape", "both"] | None = None
    debug: dict = Field(default_factory=dict)


class Grounding(BaseModel):
    """What a list of pages can and cannot support. Declared first so readers meet it first."""

    unanswered: str | None = Field(
        default=None, description="The part of the question that binders cannot answer, if any."
    )
    abstention_reason: str | None = None
    evidence_limits: list[str] = Field(default_factory=list)
    applied_filters: AppliedFilters = Field(default_factory=AppliedFilters)
    coverage: SearchCoverage = Field(default_factory=SearchCoverage)


class SearchResponse(Grounding):
    query: str
    results: list[SearchResult]
    season_results: SeasonResults = Field(default_factory=SeasonResults)


class SimilarPagesResponse(Grounding):
    seed: PageView
    results: list[SearchResult]
    season_results: SeasonResults = Field(default_factory=SeasonResults)


class PageTextResponse(BaseModel):
    source_pdf: str
    page: int
    text: str


class SourceSummary(BaseModel):
    source_id: str
    source_version: str
    source_pdf: str
    source_url: str | None = None
    team: str | None = None
    year: int | None = None
    game: str | None = None
    page_count: int
    figure_count: int
    sample_image_urls: list[str] = Field(default_factory=list)
    indexed_at: str
    credit: SourceCredit


class SourceListResponse(BaseModel):
    sources: list[SourceSummary]
