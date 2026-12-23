"""The design record: the unit that design search indexes and returns.

A record is one mechanism on one robot, gathered from every binder page that covers it. Every
spec carries the quote it came from, so a caller can check a number instead of trusting it.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, Field

from app.catalog.models import CadLink
from app.rag.models import MechanismType

# How code confirmed a quote: found in the PDF's own text, or read again from the page image by OCR.
# OCR never sees the model's answer, but it is still a reading of pixels, so callers can tell.
Verification = Literal["text_layer", "ocr"]
FigureKind = Literal["cad_render", "photo", "drawing", "chart", "diagram", "other"]


class Evidence(BaseModel):
    page: Annotated[int, Field(ge=1)]
    quote: str = Field(description="Exact text from the page, or from a label in its image.")
    verified_by: Verification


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


class Prototype(BaseModel):
    """An earlier or rejected version of a mechanism. None of this is on the final robot."""

    name: str
    summary: str
    specs: list[Spec]
    pages: Annotated[list[int], Field(min_length=1)]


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
    wins: int | None = None
    losses: int | None = None
    ties: int | None = None
    epa: float | None = Field(default=None, description="Statbotics expected points added.")
    epa_percentile: float | None = Field(default=None, ge=0, le=1)
    awards: list[str] = Field(default_factory=list)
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
    prototypes: list[Prototype] = Field(default_factory=list)
    pages: Annotated[list[int], Field(min_length=1)]
    figures: list[DesignFigure]
    cad: list[CadLink]
    credit: Credit

    def document(self, *, captions: bool = False) -> str:
        """The text that dense embedding and BM25 see for this record.

        Figure captions stay out, because figures have their own vectors. The reranker asks for
        them, so a record found through a figure is judged on what that figure shows.
        """
        season = " ".join(str(part) for part in (self.season, self.game) if part)
        lines = [
            f"Team {self.team} · {season} · {self.mechanism.replace('_', ' ')}",
            f"Name: {self.name}",
            f"Summary: {self.summary}",
            f"How it works: {self.how_it_works}",
        ]
        if self.specs:
            lines.append(f"Specs: {_spec_list(self.specs)}")
        for label, values in (
            ("Components", self.components),
            ("Materials", self.materials),
            ("Game pieces", self.game_pieces),
            ("Lessons", [lesson.text for lesson in self.lessons]),
        ):
            if values:
                lines.append(f"{label}: {'; '.join(values)}")
        for prototype in self.prototypes:
            line = f"Prototype, not on the final robot: {prototype.name}. {prototype.summary}"
            if prototype.specs:
                line += f" Specs: {_spec_list(prototype.specs)}"
            lines.append(line)
        if captions and self.figures:
            lines.append(f"Figures: {' '.join(figure.caption for figure in self.figures)}")
        return "\n".join(lines)


def _spec_list(specs: list[Spec]) -> str:
    return "; ".join(
        f"{spec.name}: {spec.value}{f' {spec.unit}' if spec.unit else ''}" for spec in specs
    )


class Coverage(BaseModel):
    """What the index holds for a filter set, so a caller knows what an answer can support."""

    designs: int
    robots: int
    teams: list[str]
    seasons: list[int]
    robots_with_results: int
