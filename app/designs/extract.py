"""Turn one binder's described pages into design records, in two model steps.

1. Plan: read every page description at once and list the robot's mechanisms with the pages that
   cover each one. Only a view of the whole binder can tell that pages 4 and 19 show one elevator.
2. Record: for each mechanism, read the images of its pages and fill in the record, with a quote
   for every spec and lesson.

Code then drops whatever the pages do not support and reports each drop. See `evidence.py`.
"""

import base64
import re
import sys
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypeVar

import anthropic
from anthropic.types import ContentBlockParam
from pydantic import BaseModel, Field, ValidationError

from app.designs.credit import attribution
from app.designs.evidence import PageEvidence, PageReader, numbers, value_in_quote
from app.designs.models import (
    DesignFigure,
    DesignRecord,
    Evidence,
    FigureKind,
    Lesson,
    Prototype,
    Spec,
)
from app.rag.cache import DiskCache, cache_key, file_digest
from app.rag.config import Settings
from app.rag.image_cache import cached_resized_image
from app.rag.models import MechanismType, Page

PROMPT_VERSION = "1"
MAX_PAGE_SIDE = 1568
# Enough to tell figures apart and caption them. The page image carries the detail.
MAX_FIGURE_SIDE = 512
MAX_PAGES_PER_RECORD = 16
MAX_FIGURES_PER_RECORD = 24
# The same picture on this many pages is a logo or page template, not a figure.
TEMPLATE_PAGE_COUNT = 3
ATTEMPTS = 2

ModelT = TypeVar("ModelT", bound=BaseModel)
DropKind = Literal["spec", "lesson", "sentence", "component", "material", "game_piece", "figure"]


class PlannedMechanism(BaseModel):
    mechanism: MechanismType
    name: str = Field(description="What the team calls it, such as 'Roller Claw Intake'.")
    pages: list[int] = Field(
        description="Every page that shows or explains this mechanism on the final robot."
    )
    prototype_pages: list[int] = Field(
        description="Pages on earlier, alternative, or rejected versions of it. Often empty."
    )


class MechanismPlan(BaseModel):
    mechanisms: list[PlannedMechanism]


class QuotedSpec(BaseModel):
    name: str = Field(
        description="What was measured or chosen, and on which part or stage, so the value makes "
        "sense alone: 'Second stage pulley reduction', not 'Ratio'."
    )
    value: str = Field(description="Copied from the quote, without the unit.")
    unit: str | None = Field(
        description="Copied from the quote. Null for ratios, counts, part names, and materials."
    )
    page: int
    quote: str


class QuotedLesson(BaseModel):
    text: str = Field(description="One sentence: what happened and what the team did about it.")
    page: int
    quote: str


class DescribedPrototype(BaseModel):
    name: str
    summary: str = Field(description="What was tried and, if the page says so, why it changed.")
    specs: list[QuotedSpec]
    pages: list[int]


class ChosenFigure(BaseModel):
    id: str = Field(description="The figure id given with the image.")
    kind: FigureKind
    caption: str = Field(
        description="One or two sentences on what this figure visibly shows: parts, shapes, "
        "colors, layout, and labels."
    )


class MechanismOutput(BaseModel):
    """What the model returns for one mechanism, before anything is checked."""

    name: str
    summary: str = Field(description="1 to 3 sentences: what it is and what it does.")
    how_it_works: str = Field(
        description="A paragraph on how power and game pieces move through it, for a student who "
        "wants to build one."
    )
    game_pieces: list[str]
    specs: list[QuotedSpec]
    components: list[str] = Field(
        description="Motors, sensors, gearboxes, and purchased parts named on the pages."
    )
    materials: list[str]
    lessons: list[QuotedLesson]
    prototypes: list[DescribedPrototype]
    pages: list[int] = Field(
        description="The given pages that really show or describe this mechanism."
    )
    figures: list[ChosenFigure]


class Dropped(BaseModel):
    """Something the model wrote that its pages do not support."""

    record_id: str
    kind: DropKind
    text: str
    page: int | None = None
    quote: str | None = None
    reason: str


class BinderDesigns(BaseModel):
    """One binder's result, saved as readable JSON so a person can check it."""

    source_id: str
    records: list[DesignRecord]
    quotes_checked: int
    dropped: list[Dropped]
    pages_without_record: list[int] = Field(
        description="Pages described as mechanism pages that no record covers."
    )


PLAN_PROMPT = """These are descriptions of every page in FRC team {team}'s {season} technical \
binder.

List each distinct mechanism on the robot once, with all of its pages. One record will be written \
per entry, and a student will search those records to find designs to learn from.

- Group by mechanism, not by page. A mechanism is often covered on several pages that are far \
apart, such as a design page, a gearbox page, and a testing page. Those make one entry.
- A page can belong to several entries. Give an overview page to a mechanism only if it says or \
shows something specific about that mechanism, not because it lists or labels it.
- If the robot has two separate mechanisms of one type, such as a ground intake and a station \
intake, list both.
- A gearbox, sensor, or stage that serves one mechanism belongs to that mechanism.
- Prototypes, earlier versions, and rejected ideas go in prototype_pages of the final mechanism \
they led to. Give them their own entry only if nothing on the final robot replaced them. Leave out \
a rejected layout of the whole robot unless the page explains what it meant for that mechanism.
- Skip a mechanism that the binder names but never describes. Skip software, electrical, and \
strategy content unless it explains one mechanism. Use the vision type for cameras and their mounts.

<pages>
{pages}
</pages>"""

RECORD_PROMPT = """These are pages from FRC team {team}'s {season} technical binder. Write the \
design record for one mechanism: {name} ({mechanism}).

Pages on the final design: {pages}. Pages on prototypes or earlier versions: {prototype_pages}. \
The pages may also cover other mechanisms. Leave those out. These have records of their own, so \
their specs, components, and lessons belong there and not here: {others}.

Use only what these pages say or show. Do not add typical values, part numbers, or reasons from \
general knowledge. If the pages do not say, leave it out; an empty list is a good answer.

Specs: every number or choice a designer would copy, such as ratios, speeds, travel, times, \
dimensions, tube and wheel sizes, motor counts, belt types, and compression.
- Each quote is one unbroken run of words copied character for character from one page, from its \
text or a label in an image. Quote enough words to show what the value belongs to. Do not join \
separate pieces, fix spelling, or add an ellipsis.
- The value and unit must be readable in the quote. Do not convert units, compute values, or \
combine two numbers from different places. Keep qualifiers such as ~ or < in the value.
- If a value holds only for one stage, position, or version, say so in the name.

Lessons: only what the team itself says failed, changed, or would be done differently. Same quote \
rules.

Everything outside prototypes describes the final robot. Put earlier, alternative, and rejected \
versions, and their numbers, in prototypes only.

Figures: list the figures that show this mechanism or its prototypes. Leave out logos, other \
mechanisms, and people. Each whole page is also a figure, with the id p<page>-page. Choose it only \
if the page has no separate figure of the mechanism, or if the separate ones are strips or \
fragments of one picture; then leave the fragments out. The caption describes only what is visible \
in that figure.

PDF text layer of each page (may be empty, partial, or out of order):
{texts}"""


@dataclass(frozen=True)
class FigureCandidate:
    id: str
    page: int
    path: str


class DesignExtractor:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.client = anthropic.Anthropic()
        self.plans = DiskCache(settings.rag_state_dir, "design-plan")
        self.outputs = DiskCache(settings.rag_state_dir, "design-record")
        self.reader = PageReader(settings.rag_state_dir)

    def extract_all(self, binders: list[list[Page]]) -> list[BinderDesigns]:
        """Records for each binder, given its described pages in order. Raises after every binder
        was tried if any failed, so a rerun pays only for the failures."""
        with ThreadPoolExecutor(8) as pool:
            plans = _settle(pool, self.plan, binders)
            jobs = [
                (pages, plan, planned)
                for pages, plan in zip(binders, plans, strict=True)
                for planned in plan.mechanisms
                # A record is a mechanism on the robot. An idea that was only ever a prototype stays
                # in the plan, so that no other record claims it, but gets no record.
                if planned.pages
            ]
            outputs = _settle(pool, lambda job: self.describe(*job), jobs)
        results = []
        for pages, plan in zip(binders, plans, strict=True):
            mine = [
                (planned, output)
                for (job_pages, _, planned), output in zip(jobs, outputs, strict=True)
                if job_pages is pages
            ]
            print(f"checking {pages[0].source_id}: {len(mine)} records", file=sys.stderr)
            results.append(self._check(pages, mine))
        return results

    def plan(self, pages: list[Page]) -> MechanismPlan:
        """Which mechanisms the binder covers, and where."""
        prompt = PLAN_PROMPT.format(
            team=pages[0].team,
            season=_season(pages[0]),
            pages="\n\n".join(f"[page {page.page}]\n{page.document()}" for page in pages),
        )
        key = cache_key(PROMPT_VERSION, self.settings.design_model, prompt)
        plan = self._ask(self.plans, key, MechanismPlan, [{"type": "text", "text": prompt}])
        known = {page.page for page in pages}
        mechanisms = []
        for planned in plan.mechanisms:
            prototype_pages = sorted(known & set(planned.prototype_pages))
            final_pages = sorted(known & set(planned.pages))
            if final_pages or prototype_pages:
                mechanisms.append(
                    planned.model_copy(
                        update={"pages": final_pages, "prototype_pages": prototype_pages}
                    )
                )
        return MechanismPlan(mechanisms=mechanisms)

    def describe(
        self, pages: list[Page], plan: MechanismPlan, planned: PlannedMechanism
    ) -> MechanismOutput:
        """The unchecked record for one planned mechanism. The rest of the plan tells the model
        which facts on a shared page belong to another record."""
        chosen = _record_pages(pages, planned)
        figures = self._figures(pages, chosen)
        whole_page = {page.page: page.page_image for page in chosen}
        prompt = RECORD_PROMPT.format(
            team=pages[0].team,
            season=_season(pages[0]),
            name=planned.name,
            mechanism=planned.mechanism.replace("_", " "),
            pages=_page_list(planned.pages),
            prototype_pages=_page_list(planned.prototype_pages),
            others="; ".join(other.name for other in plan.mechanisms if other is not planned)
            or "none",
            texts="\n".join(
                f'<page number="{page.page}">\n{page.text or "[empty]"}\n</page>' for page in chosen
            ),
        )
        images: list[tuple[str, Path, int]] = [
            (f"Page {page.page}:", self._artifact(page.page_image), MAX_PAGE_SIDE)
            for page in chosen
        ] + [
            (
                f"Figure {figure.id} from page {figure.page}:",
                self._artifact(figure.path),
                MAX_FIGURE_SIDE,
            )
            for figure in figures
            if figure.path != whole_page[figure.page]
        ]
        key = cache_key(
            PROMPT_VERSION,
            self.settings.design_model,
            prompt,
            [(label, file_digest(path), side) for label, path, side in images],
        )
        content: list[ContentBlockParam] = []
        for label, path, side in images:
            content += [{"type": "text", "text": label}, self._image(path, side)]
        content.append({"type": "text", "text": prompt})
        return self._ask(self.outputs, key, MechanismOutput, content)

    def _check(
        self, pages: list[Page], found: list[tuple[PlannedMechanism, MechanismOutput]]
    ) -> BinderDesigns:
        """Build the final records from what survives the evidence checks."""
        used = {page.page for planned, _ in found for page in _record_pages(pages, planned)}
        evidence = {
            page.page: PageEvidence(
                text=page.text, ocr=self.reader.read(self._artifact(page.page_image))
            )
            for page in pages
            if page.page in used
        }
        counts: Counter[str] = Counter()
        records: list[DesignRecord] = []
        dropped: list[Dropped] = []
        quotes = 0
        for planned, output in found:
            counts[planned.mechanism] += 1
            first = pages[0]
            record_id = ":".join(
                (
                    first.source_id,
                    first.source_version,
                    planned.mechanism,
                    str(counts[planned.mechanism]),
                )
            )
            chosen = _record_pages(pages, planned)
            check = _Check(
                record_id,
                {page.page: evidence[page.page] for page in chosen},
                known={str(first.team), str(first.year)},
            )
            figures = {figure.id: figure for figure in self._figures(pages, chosen)}
            records.append(_build(first, planned, output, figures, check))
            dropped += check.dropped
            quotes += check.quotes
        covered = {page for record in records for page in record.pages}
        return BinderDesigns(
            source_id=pages[0].source_id,
            records=records,
            quotes_checked=quotes,
            dropped=dropped,
            pages_without_record=[
                page.page
                for page in pages
                if page.description
                and page.description.page_kind == "mechanism"
                and page.page not in covered
            ],
        )

    def _figures(self, pages: list[Page], chosen: list[Page]) -> list[FigureCandidate]:
        """Figures the model may pick from: the PDF's own images, then each whole page, because
        some PDFs flatten a picture into the page or cut it into strips."""
        seen_on: dict[str, set[int]] = {}
        for page in pages:
            for figure in page.figures:
                digest = file_digest(self._artifact(figure.path))
                seen_on.setdefault(digest, set()).add(page.page)
        separate = [
            FigureCandidate(f"p{page.page}-{index}", page.page, figure.path)
            for page in chosen
            for index, figure in enumerate(page.figures)
            if len(seen_on[file_digest(self._artifact(figure.path))]) < TEMPLATE_PAGE_COUNT
        ]
        return separate[:MAX_FIGURES_PER_RECORD] + [
            FigureCandidate(f"p{page.page}-page", page.page, page.page_image) for page in chosen
        ]

    def _ask(
        self,
        cache: DiskCache,
        key: str,
        output_format: type[ModelT],
        content: list[ContentBlockParam],
    ) -> ModelT:
        cached = cache.get_model(key, output_format)
        if cached is not None:
            return cached
        problem = ""
        for _ in range(ATTEMPTS):
            try:
                response = self.client.messages.parse(
                    model=self.settings.design_model,
                    max_tokens=16000,
                    output_config={"effort": "medium"},
                    messages=[{"role": "user", "content": content}],
                    output_format=output_format,
                )
            except ValidationError as error:
                # The API can stop before the output fits the schema. Asking again usually works.
                problem = str(error)
                continue
            if response.stop_reason == "end_turn" and response.parsed_output is not None:
                cache.put(key, response.parsed_output)
                return response.parsed_output
            problem = f"stop_reason={response.stop_reason}"
        raise RuntimeError(f"no usable {output_format.__name__}: {problem}")

    def _image(self, path: Path, max_side: int) -> ContentBlockParam:
        resized = cached_resized_image(
            path, max_side, self.settings.rag_state_dir / "cache" / "resized"
        )
        return {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/jpeg",
                "data": base64.b64encode(resized.read_bytes()).decode(),
            },
        }

    def _artifact(self, relative_path: str) -> Path:
        return self.settings.artifact_dir / relative_path


class _Check:
    """Applies the evidence rules to one record and remembers everything it drops."""

    def __init__(self, record_id: str, evidence: dict[int, PageEvidence], known: set[str]) -> None:
        """`known` holds numbers that need no page, because they come from the filename."""
        self.record_id = record_id
        self.evidence = evidence
        self.numbers = known.union(*(page.numbers for page in evidence.values()))
        self.dropped: list[Dropped] = []
        self.quotes = 0

    def spec(self, item: QuotedSpec) -> Spec | None:
        evidence = self._quote("spec", item.name, item.page, item.quote)
        if evidence is None:
            return None
        if not value_in_quote(item.value, item.unit, item.quote):
            self._drop("spec", item.name, "quote does not state the value", item.page, item.quote)
            return None
        # "+10° to +50°" already carries its unit.
        unit = None if not item.unit or item.value.endswith(item.unit) else item.unit
        return Spec(name=item.name, value=item.value, unit=unit, evidence=evidence)

    def lesson(self, item: QuotedLesson) -> Lesson | None:
        evidence = self._quote("lesson", item.text, item.page, item.quote)
        if evidence is None or not self.supported("lesson", item.text):
            return None
        return Lesson(text=item.text, evidence=evidence)

    def prose(self, text: str) -> str:
        """The text without any sentence that has a number its pages do not print."""
        sentences = re.split(r"(?<=[.!?])\s+", text.strip())
        return " ".join(part for part in sentences if self.supported("sentence", part))

    def supported(self, kind: DropKind, text: str) -> bool:
        missing = [number for number in numbers(text) if number not in self.numbers]
        if missing:
            self._drop(kind, text, f"number not on its pages: {', '.join(missing)}")
        return not missing

    def figure(self, item: ChosenFigure, figures: dict[str, FigureCandidate]) -> bool:
        if item.id not in figures:
            self._drop("figure", item.id, "no such figure")
        return item.id in figures

    def _quote(self, kind: DropKind, text: str, page: int, quote: str) -> Evidence | None:
        self.quotes += 1
        source = self.evidence.get(page)
        verified_by = source.verify(quote) if source else None
        if verified_by is None:
            self._drop(kind, text, "quote not found on the page", page, quote)
            return None
        return Evidence(page=page, quote=quote, verified_by=verified_by)

    def _drop(
        self,
        kind: DropKind,
        text: str,
        reason: str,
        page: int | None = None,
        quote: str | None = None,
    ) -> None:
        self.dropped.append(
            Dropped(
                record_id=self.record_id,
                kind=kind,
                text=text,
                page=page,
                quote=quote,
                reason=reason,
            )
        )


def _build(
    first: Page,
    planned: PlannedMechanism,
    output: MechanismOutput,
    figures: dict[str, FigureCandidate],
    check: _Check,
) -> DesignRecord:
    if first.team is None or first.year is None:
        raise ValueError(f"{first.source_pdf} needs a team and season in its filename.")
    specs = [spec for item in output.specs if (spec := check.spec(item))]
    lessons = [lesson for item in output.lessons if (lesson := check.lesson(item))]
    given = set(check.evidence)
    prototypes = [
        Prototype(
            name=item.name,
            summary=check.prose(item.summary),
            specs=[spec for quoted in item.specs if (spec := check.spec(quoted))],
            pages=pages,
        )
        for item in output.prototypes
        if (pages := sorted(given & set(item.pages)))
    ]
    chosen = [
        DesignFigure(
            page=figures[item.id].page,
            path=figures[item.id].path,
            kind=item.kind,
            caption=check.prose(item.caption),
        )
        for item in output.figures
        if check.figure(item, figures)
    ]
    pages = given & set(output.pages)
    pages |= {item.evidence.page for item in [*specs, *lessons]}
    pages |= {page for prototype in prototypes for page in prototype.pages}
    pages |= {figure.page for figure in chosen}
    credit, cad = attribution(first)
    return DesignRecord(
        id=check.record_id,
        source_id=first.source_id,
        source_version=first.source_version,
        team=first.team,
        season=first.year,
        game=first.game,
        mechanism=planned.mechanism,
        name=output.name,
        summary=check.prose(output.summary),
        how_it_works=check.prose(output.how_it_works),
        game_pieces=[item for item in output.game_pieces if check.supported("game_piece", item)],
        specs=specs,
        components=[item for item in output.components if check.supported("component", item)],
        materials=[item for item in output.materials if check.supported("material", item)],
        lessons=lessons,
        prototypes=prototypes,
        pages=sorted(pages or given),
        figures=chosen,
        cad=cad,
        credit=credit,
    )


def _record_pages(pages: list[Page], planned: PlannedMechanism) -> list[Page]:
    """The pages one record is written from. Final design pages win if there are too many."""
    numbers_in_order = [*planned.pages, *planned.prototype_pages]
    kept = set(list(dict.fromkeys(numbers_in_order))[:MAX_PAGES_PER_RECORD])
    return [page for page in pages if page.page in kept]


def _season(page: Page) -> str:
    return " ".join(str(part) for part in (page.year, page.game) if part) or "unknown"


def _page_list(pages: list[int]) -> str:
    return ", ".join(map(str, pages)) or "none"


ItemT = TypeVar("ItemT")
ResultT = TypeVar("ResultT")


def _settle(
    pool: ThreadPoolExecutor, work: Callable[[ItemT], ResultT], items: list[ItemT]
) -> list[ResultT]:
    """Run every item before raising, so finished work reaches the cache."""
    futures = [pool.submit(work, item) for item in items]
    errors = [error for future in futures if (error := future.exception())]
    for error in errors[:10]:
        print(f"design extraction failed: {error}", file=sys.stderr)
    if errors:
        raise RuntimeError(f"{len(errors)} of {len(items)} design steps failed; rerun to retry.")
    return [future.result() for future in futures]
