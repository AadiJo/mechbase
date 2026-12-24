"""The design record: the unit that design search indexes and returns.

A record is one mechanism on one robot, gathered from every binder page that covers it. Every
spec carries the quote it came from, so a caller can check a number instead of trusting it.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, Field

from app.catalog.models import CadLink
from app.rag.models import MechanismType

FigureKind = Literal["cad_render", "photo", "drawing", "chart", "diagram", "other"]


class Evidence(BaseModel):
    page: Annotated[int, Field(ge=1)]
    quote: str = Field(description="Exact text from the page, or from a label in its image.")


class Spec(BaseModel):
    """One number or choice a designer would copy, such as a ratio, speed, or roller diameter."""

    name: str
    value: str
    unit: str | None = Field(description="Unit as printed. Null for ratios, counts, and names.")
    evidence: Evidence


class Lesson(BaseModel):
    """Something the team says failed, changed, or would do differently."""

    text: str
    evidence: Evidence


class DesignFigure(BaseModel):
    page: Annotated[int, Field(ge=1)]
    path: str = Field(description="Path relative to ARTIFACT_DIR.")
    kind: FigureKind
    caption: str


class Credit(BaseModel):
    """Attribution shown with every record. Copied from the binder catalog."""

    team: str
    team_name: str
    title: str
    published_at: str | None
    pdf_url: str | None


class SeasonResult(BaseModel):
    """How the whole robot did that season. Never evidence that one mechanism caused it."""

    team: str
    season: int
    wins: int | None = Field(
        default=None, description="Official qualification and playoff matches. Offseason excluded."
    )
    losses: int | None = None
    ties: int | None = None
    epa: float | None = Field(default=None, description="Statbotics expected points added.")
    epa_percentile: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description=(
            "1 - rank / teams, where rank 1 is the highest EPA among all teams that season. "
            "0.99 is the top 1%, 0 is last place."
        ),
    )
    awards: list[str] | None = Field(
        default=None, description="Null when the source has no awards. Empty means none were won."
    )
    data_source: str
    source_url: str


class DesignRecord(BaseModel):
    id: str = Field(description="`<source_id>:<source_version>:<mechanism>:<n>`")
    source_id: str
    source_version: str
    team: str
    season: int
    game: str | None
    mechanism: MechanismType
    name: str
    summary: str
    how_it_works: str
    game_pieces: list[str]
    specs: list[Spec]
    components: list[str]
    materials: list[str]
    lessons: list[Lesson]
    pages: Annotated[list[int], Field(min_length=1)]
    figures: list[DesignFigure]
    cad: list[CadLink]
    credit: Credit


class Coverage(BaseModel):
    """What the index holds for a filter set, so a caller knows what an answer can support."""

    designs: int
    robots: int
    teams: list[str]
    seasons: list[int]
    robots_with_results: int
