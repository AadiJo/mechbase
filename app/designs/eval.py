"""Compare page search with design records on what a caller receives.

    python -m app.designs.eval check                                  # labels agree with the PDFs
    python -m app.designs.eval run --system pages --name my-run       # development questions
    python -m app.designs.eval run --system records --name my-run --split held_out
    python -m app.designs.eval compare pages-run records-run          # apply the decision rule
    python -m app.designs.eval agreement                              # model judge vs hand labels

The two systems return different units, so neither ranks nor result counts are compared. Each
response is written out as text, cut at the same token budgets, and checked for the facts a person
read off the binder pages. `evals/designs/README.md` holds the decision rule and the split policy.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import sys
import threading
import time
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from typing import Literal

import anthropic
import pymupdf
from pydantic import BaseModel, Field, model_validator

from app.designs.models import DesignRecord
from app.rag.cache import DiskCache, cache_key
from app.rag.config import Settings, get_settings
from app.rag.models import SearchRequest, SearchResult
from app.rag.retrieval import Retriever

EVAL_DIR = Path(__file__).resolve().parents[2] / "evals" / "designs"
RUNS_DIR = EVAL_DIR / "runs"
LABELS_FILE = EVAL_DIR / "judge_labels.jsonl"
PILOT_SOURCES = [
    "254-2018",
    "7461-2018",
    "254-2023",
    "2056-2023",
    "972-2023",
    "254-2024",
    "2056-2024",
    "254-2025",
    "6459-2025",
    "1323-2025",
]
# Every page of this binder is an image, so page search has no page text to return for it.
IMAGE_ONLY_SOURCE = "254-2023"

# The score is the mean over these. The largest alone barely separates systems on 10 binders.
TOKEN_BUDGETS = (1000, 2000, 6000)
# More hits than fit in a budget, so the budget decides what a caller sees, not the result count.
TOP_K = 20
JUDGE_MODEL = "claude-opus-5-6"
JUDGE_DOLLARS_PER_TOKEN = (4e-6, 20e-6)
MAX_JUDGE_DOLLARS = 3.0

# The decision rule. README.md explains each number. Fixed before any record result existed.
MARGIN = 0.05
BOOTSTRAP_SAMPLES = 10_000
MIN_CITATION = 0.9
MAX_EXTRA_WRONG_CONTEXT = 0.05

Split = Literal["dev", "held_out"]
QuestionType = Literal[
    "lookup", "visual", "spec", "best", "comparison", "iteration", "cad", "unanswerable"
]


class Fact(BaseModel):
    """Something a good response must contain, read off the binder page by a person.

    `text` facts need one literal from every group in `match`. `page` facts only need the design's
    page to be returned, for questions about how something looks. `meaning` facts are prose, so a
    model judges whether the returned text supports them.
    """

    source_id: str
    pages: list[int] = Field(min_length=1, description="Every PDF page that shows the fact.")
    fact: str
    check: Literal["text", "page", "meaning"]
    match: list[list[str]] = Field(default_factory=list)

    @model_validator(mode="after")
    def _match_only_for_text(self) -> Fact:
        if (self.check == "text") != bool(self.match):
            raise ValueError(f"{self.fact!r}: `match` is for text facts, and they need it.")
        return self


class Question(BaseModel):
    id: str
    type: QuestionType
    question: str
    # Teams and seasons the question names. Anything else returned is wrong context.
    teams: list[str] = Field(default_factory=list)
    seasons: list[int] = Field(default_factory=list)
    facts: list[Fact] = Field(default_factory=list)
    # Facts needed for full credit, when several robots would each be a fine answer.
    need: int | None = None

    @model_validator(mode="after")
    def _facts_unless_unanswerable(self) -> Question:
        if (self.type == "unanswerable") == bool(self.facts):
            raise ValueError(f"{self.id}: only unanswerable questions have no facts.")
        return self


class Passage(BaseModel):
    """Part of a hit, with the pages a caller would cite for it."""

    text: str
    pages: list[int]


class Hit(BaseModel):
    source_id: str
    team: str | None
    season: int | None
    passages: list[Passage]


class Answer(BaseModel):
    """One system's response to one question, in the only form the scorer sees."""

    hits: list[Hit]
    abstained: bool = False
    latency_ms: float = 0


class FactScore(BaseModel):
    source_id: str
    fact: str
    found: bool
    # Share of the cited pages that show the fact. None when it was not found.
    citation: float | None


class HitScore(BaseModel):
    source_id: str
    pages: list[int]
    tokens: int


class QuestionScore(BaseModel):
    id: str
    type: QuestionType
    question: str
    score: float
    score_by_budget: dict[int, float]
    abstained: bool
    # Everything below is measured at the largest budget.
    facts: list[FactScore]
    # Share of delivered hits from a team or season the question did not ask about.
    wrong_context: float | None
    right_robots: int
    robots: int
    uses_image_only_binder: bool
    delivered: list[HitScore]
    latency_ms: float


System = Callable[[Question, bool], Answer]


# --- The two systems -----------------------------------------------------------------------------


def page_system(
    settings: Settings, retriever: Retriever | None = None, sources: list[str] | None = None
) -> System:
    """Today's page search, limited to the pilot binders."""
    retriever = retriever or Retriever(settings)

    def search(question: Question, use_filters: bool) -> Answer:
        response = retriever.search(
            SearchRequest(
                query=question.question,
                top_k=TOP_K,
                source_ids=sources or PILOT_SOURCES,
                team_numbers=question.teams if use_filters else [],
                years=question.seasons if use_filters else [],
            )
        )
        return Answer(
            hits=[page_hit(result) for result in response.results],
            abstained=response.abstention_reason is not None,
        )

    return search


def record_system(settings: Settings, sources: list[str] | None = None) -> System:
    """Design records, limited to the pilot binders. Imported here so pages run without it."""
    try:
        from app.designs.search import DesignRetriever, DesignSearchRequest
    except ModuleNotFoundError as error:
        raise SystemExit(f"Design record search is not in this checkout yet: {error}") from error
    retriever = DesignRetriever(settings)

    def search(question: Question, use_filters: bool) -> Answer:
        response = retriever.search(
            DesignSearchRequest(
                query=question.question,
                top_k=TOP_K,
                source_ids=sources or PILOT_SOURCES,
                team_numbers=question.teams if use_filters else [],
                seasons=question.seasons if use_filters else [],
            )
        )
        return Answer(
            hits=[record_hit(hit.record) for hit in response.hits],
            abstained=response.abstention_reason is not None,
        )

    return search


# Both writers below keep every field that carries meaning and drop ids, scores, hashes, and URLs.


def page_hit(result: SearchResult) -> Hit:
    season = f"{result.year} {result.game or ''}"
    lines = [
        f"Team {result.team} · {season} · page {result.page} of {result.page_count}",
        _line("Section", result.section),
        _line("Title", result.title),
        _line("Mechanisms", ", ".join(result.mechanism_types)),
        _line("Summary", result.summary),
        _line("Page text", result.text),
    ]
    return Hit(
        source_id=result.source_id,
        team=result.team,
        season=result.year,
        passages=[Passage(text="\n".join(filter(None, lines)), pages=[result.page])],
    )


def record_hit(record: DesignRecord) -> Hit:
    """Prose cites all of the record's pages, and a prototype cites its own pages. A spec, lesson,
    or figure cites its own page."""
    robot = f"Team {record.team} {record.credit.team_name} · {record.season} {record.game or ''}"
    prose = [
        f"{robot} · {record.mechanism}: {record.name}",
        _line("Binder", record.credit.title),
        _line("Pages", ", ".join(map(str, record.pages))),
        _line("Summary", record.summary),
        _line("How it works", record.how_it_works),
        _line("Game pieces", ", ".join(record.game_pieces)),
        _line("Components", ", ".join(record.components)),
        _line("Materials", ", ".join(record.materials)),
        _line("CAD", ", ".join(link.label for link in record.cad)),
    ]
    claims = [
        (f"{spec.name}: {spec.value} {spec.unit or ''}", spec.evidence) for spec in record.specs
    ]
    claims += [(f"Lesson: {lesson.text}", lesson.evidence) for lesson in record.lessons]
    claims += [
        (f"Prototype {prototype.name}, {spec.name}: {spec.value} {spec.unit or ''}", spec.evidence)
        for prototype in record.prototypes
        for spec in prototype.specs
    ]
    cited = [
        (f'{claim} (page {evidence.page}: "{evidence.quote}")', evidence.page)
        for claim, evidence in claims
    ]
    cited += [
        (f"Figure ({figure.kind}, page {figure.page}): {figure.caption}", figure.page)
        for figure in record.figures
    ]
    return Hit(
        source_id=record.source_id,
        team=record.team,
        season=record.season,
        passages=[
            Passage(text="\n".join(filter(None, prose)), pages=record.pages),
            *(
                Passage(
                    text=f"Prototype, not on the final robot: {item.name}. {item.summary}",
                    pages=item.pages,
                )
                for item in record.prototypes
            ),
            *(Passage(text=text, pages=[page]) for text, page in cited),
        ],
    )


def _line(label: str, value: str | None) -> str:
    return f"{label}: {value}" if value else ""


# --- Text matching -------------------------------------------------------------------------------


def normalize(text: str) -> str:
    """Fold the ways binders and models write the same measurement.

    `2” x 1” x ⅛”`, `2 in x 1 in x 1/8 in`, and `2x1x1/8` all become `2x1x1/8`.
    """
    text = re.sub(r"(?<=\d)(?=[¼-¾⅐-⅞])", "-", text)
    text = unicodedata.normalize("NFKC", text).lower().replace("\u2044", "/")
    # Before quotes go, so `page 17: "1:224"` does not turn into the ratio 17:1.
    text = re.sub(r"(?<=\d)\s*:\s*(?=\d)", ":", text)
    text = re.sub(r"[\"'`“”‘’″′~]", "", text)
    text = re.sub(r"[‐‑‒–—−]", "-", text).replace("×", "x")
    text = re.sub(r"(?<=\d)[\s-]*(?:inches|inch|in)\b\.?", "", text)
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)
    text = re.sub(r"(?<=\d),(?=\d{1,2}(?!\d))", ".", text)
    text = re.sub(r"(?<![\d.])\.(?=\d)", "0.", text)
    text = re.sub(r"(?:ft|feet|foot)\s*(?:/|per)\s*(?:seconds?|sec|s)\b|\bfps\b", "ft/s", text)
    text = re.sub(r"(?<=\d)t\b", "", text)
    text = re.sub(r"(?<=\d)\s+(?=mm\b)", "", text)
    text = re.sub(r"(?<=\d)(?=ft/s)", " ", text)
    text = re.sub(r"(?<=\d)\s+(?=\d+/\d)", "-", text)
    text = re.sub(r"(?<=\d)\s*(?:x|by)\s*(?=\d)|(?<=\dmm)\s*(?:x|by)\s*(?=\d)", "x", text)
    text = re.sub(r"(?<=[a-z0-9])-(?=[a-z])", " ", text)
    return re.sub(r"\s+", " ", text)


def contains(normalized_text: str, literal: str) -> bool:
    """Whole-token search: `5:1` is not in `15:1` or `5:12`, and `1/8` is not in `1-1/8`."""
    literal = normalize(literal).strip()
    before = r"(?<![\d./])(?<!\d[-:])" if literal[0].isdigit() else r"(?<![a-z0-9])"
    after = r"(?![\d/]|\.\d)" if literal[-1].isdigit() else r"(?:s\b|(?![a-z0-9]))"
    return re.search(before + re.escape(literal) + after, normalized_text) is not None


def matches(text: str, match: list[list[str]]) -> bool:
    normalized = normalize(text)
    return all(any(contains(normalized, literal) for literal in group) for group in match)


# --- Scoring -------------------------------------------------------------------------------------


class Support(BaseModel):
    fact: int
    passage: int = Field(description="Number of the passage that supports the fact, or 0 if none.")


class Supports(BaseModel):
    supports: list[Support]


JUDGE_PROMPT = """You check whether search results for FRC robot designs contain specific facts.

Below are numbered passages about one robot from team {team}, season {season}, then numbered \
facts. For each fact, give the number of the passage that states it, or 0 if no passage does.

A passage supports a fact when a reader who sees only that passage would learn the whole fact. \
Different wording is fine. A passage that covers the same topic but leaves out or contradicts \
part of the fact does not support it. Do not use outside knowledge. If several passages support a \
fact, give the most direct one.

<passages>
{passages}
</passages>

<facts>
{facts}
</facts>"""


class Judge:
    """Decides `meaning` facts. Verdicts are cached on disk, so rescoring a run is free."""

    def __init__(self, settings: Settings) -> None:
        self.client = anthropic.Anthropic()
        self.cache = DiskCache(settings.rag_state_dir, "design-judge")
        self.dollars = 0.0
        self.lock = threading.Lock()

    def supporting_passages(self, hit: Hit, facts: list[str]) -> list[Passage | None]:
        """The passage of `hit` that states each fact, or None."""
        prompt = JUDGE_PROMPT.format(
            team=hit.team,
            season=hit.season,
            passages="\n".join(
                f'<passage number="{number}">\n{passage.text}\n</passage>'
                for number, passage in enumerate(hit.passages, start=1)
            ),
            facts="\n".join(f"{number}. {fact}" for number, fact in enumerate(facts, start=1)),
        )
        key = cache_key(JUDGE_MODEL, prompt)
        verdict = self.cache.get_model(key, Supports) or self._ask(key, prompt)
        chosen = {item.fact: item.passage for item in verdict.supports}
        if set(chosen) != set(range(1, len(facts) + 1)):
            raise RuntimeError(f"The judge skipped a fact: {chosen} for {facts}")
        return [
            hit.passages[chosen[number] - 1] if 0 < chosen[number] <= len(hit.passages) else None
            for number in range(1, len(facts) + 1)
        ]

    def _ask(self, key: str, prompt: str) -> Supports:
        if self.dollars > MAX_JUDGE_DOLLARS:
            raise RuntimeError(f"The judge spent over ${MAX_JUDGE_DOLLARS} in one run.")
        response = self.client.messages.parse(
            model=JUDGE_MODEL,
            max_tokens=8000,
            output_config={"effort": "low"},
            messages=[{"role": "user", "content": prompt}],
            output_format=Supports,
        )
        cost_in, cost_out = JUDGE_DOLLARS_PER_TOKEN
        with self.lock:
            self.dollars += (
                response.usage.input_tokens * cost_in + response.usage.output_tokens * cost_out
            )
        if response.parsed_output is None:
            raise RuntimeError(f"The judge gave no verdict (stop_reason={response.stop_reason}).")
        self.cache.put(key, response.parsed_output)
        return response.parsed_output


class Scorer:
    def __init__(self, settings: Settings, budgets: tuple[int, ...] = TOKEN_BUDGETS) -> None:
        self.budgets = sorted(budgets)
        self.judge = Judge(settings)
        self.token_cache = DiskCache(settings.rag_state_dir, "design-tokens")

    def score(self, question: Question, answer: Answer) -> QuestionScore:
        abstained = answer.abstained or not answer.hits
        by_budget: dict[int, float] = {}
        for budget in self.budgets:
            delivered, sizes = self._within_budget(answer.hits, budget)
            facts = self._score_facts(question.facts, delivered)
            found = sum(fact.found for fact in facts)
            by_budget[budget] = (
                min(1.0, found / (question.need or len(facts))) if facts else float(abstained)
            )
        wrong = [
            (bool(question.teams) and hit.team not in question.teams)
            or (bool(question.seasons) and hit.season not in question.seasons)
            for hit in delivered
        ]
        robots = {fact.source_id for fact in question.facts}
        return QuestionScore(
            id=question.id,
            type=question.type,
            question=question.question,
            score=statistics.mean(by_budget.values()),
            score_by_budget=by_budget,
            abstained=abstained,
            facts=facts,
            wrong_context=(
                statistics.mean(wrong)
                if wrong and facts and (question.teams or question.seasons)
                else None
            ),
            right_robots=len({fact.source_id for fact in facts if fact.found}),
            robots=len(robots),
            uses_image_only_binder=IMAGE_ONLY_SOURCE in robots,
            delivered=[
                HitScore(
                    source_id=hit.source_id,
                    pages=sorted({page for passage in hit.passages for page in passage.pages}),
                    tokens=size,
                )
                for hit, size in zip(delivered, sizes, strict=True)
            ],
            latency_ms=round(answer.latency_ms, 1),
        )

    def _within_budget(self, hits: list[Hit], budget: int) -> tuple[list[Hit], list[int]]:
        """What fits in the budget, best hit first. The last hit is cut mid-text."""
        delivered: list[Hit] = []
        sizes: list[int] = []
        left = budget
        for hit in hits:
            if left <= 0:
                break
            text = "\n".join(passage.text for passage in hit.passages)
            size = self._count_tokens(text)
            if size > left:
                hit = _cut(hit, int(len(text) * left / size))
            delivered.append(hit)
            sizes.append(min(size, left))
            left -= size
        return delivered, sizes

    def _count_tokens(self, text: str) -> int:
        key = cache_key(JUDGE_MODEL, text)
        cached = self.token_cache.get(key)
        if isinstance(cached, int):
            return cached
        count = self.judge.client.messages.count_tokens(
            model=JUDGE_MODEL, messages=[{"role": "user", "content": text}]
        ).input_tokens
        self.token_cache.put(key, count)
        return count

    def _score_facts(self, facts: list[Fact], delivered: list[Hit]) -> list[FactScore]:
        """Credit a fact only from its own binder, in a hit that covers a page showing it."""
        best: dict[int, float] = {}
        for hit in delivered:
            covered = {page for passage in hit.passages for page in passage.pages}
            here = [
                (index, fact)
                for index, fact in enumerate(facts)
                if fact.source_id == hit.source_id and covered & set(fact.pages)
            ]
            meaning = [(index, fact) for index, fact in here if fact.check == "meaning"]
            sources: dict[int, list[Passage]] = {
                index: _deterministic_passages(hit, fact)
                for index, fact in here
                if fact.check != "meaning"
            }
            if meaning:
                supporting = self.judge.supporting_passages(hit, [fact.fact for _, fact in meaning])
                for (index, _), passage in zip(meaning, supporting, strict=True):
                    sources[index] = [passage] if passage else []
            for index, fact in here:
                for passage in sources[index]:
                    precision = len(set(passage.pages) & set(fact.pages)) / len(set(passage.pages))
                    best[index] = max(best.get(index, 0.0), precision)
        return [
            FactScore(
                source_id=fact.source_id,
                fact=fact.fact,
                found=index in best,
                citation=best.get(index),
            )
            for index, fact in enumerate(facts)
        ]


def _deterministic_passages(hit: Hit, fact: Fact) -> list[Passage]:
    """Passages that show the fact. If it is spread over several, the whole hit's pages count."""
    if fact.check == "page":
        return hit.passages
    single = [passage for passage in hit.passages if matches(passage.text, fact.match)]
    if single:
        return single
    whole = Passage(
        text="\n".join(passage.text for passage in hit.passages),
        pages=sorted({page for passage in hit.passages for page in passage.pages}),
    )
    return [whole] if matches(whole.text, fact.match) else []


def _cut(hit: Hit, characters: int) -> Hit:
    passages = []
    for passage in hit.passages:
        if characters <= 0:
            break
        passages.append(passage.model_copy(update={"text": passage.text[:characters]}))
        characters -= len(passage.text) + 1
    return hit.model_copy(update={"passages": passages})


# --- Decision ------------------------------------------------------------------------------------


def _mean(values: list[float]) -> float | None:
    return round(statistics.mean(values), 4) if values else None


def summarize(rows: list[QuestionScore]) -> dict:
    answerable = [row for row in rows if row.type != "unanswerable"]
    by_type: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        by_type[row.type].append(row.score)
    return {
        "questions": len(rows),
        "score": _mean([row.score for row in rows]),
        "score_by_budget": {
            budget: _mean([row.score_by_budget[budget] for row in rows])
            for budget in rows[0].score_by_budget
        },
        "answerable": _mean([row.score for row in answerable]),
        "unanswerable": _mean([row.score for row in rows if row.type == "unanswerable"]),
        "false_abstentions": sum(row.abstained for row in answerable),
        "citation": _mean(
            [fact.citation for row in rows for fact in row.facts if fact.citation is not None]
        ),
        "wrong_context": _mean([r.wrong_context for r in rows if r.wrong_context is not None]),
        "robots_covered": _mean([r.right_robots / r.robots for r in rows if r.robots > 1]),
        "hits_delivered": _mean([len(row.delivered) for row in answerable]),
        "tokens_delivered": _mean([sum(hit.tokens for hit in r.delivered) for r in answerable]),
        "latency_p50_ms": round(statistics.median(row.latency_ms for row in rows), 1),
        "by_type": {kind: _mean(scores) for kind, scores in by_type.items()},
    }


def paired_interval(differences: list[tuple[str, float]]) -> tuple[float, float]:
    """95% percentile bootstrap of the mean difference, resampling questions within each type."""
    strata: dict[str, list[float]] = defaultdict(list)
    for kind, difference in differences:
        strata[kind].append(difference)
    rng = random.Random(0)
    means = sorted(
        sum(sum(rng.choices(values, k=len(values))) for values in strata.values())
        / len(differences)
        for _ in range(BOOTSTRAP_SAMPLES)
    )
    return means[int(0.025 * BOOTSTRAP_SAMPLES)], means[int(0.975 * BOOTSTRAP_SAMPLES) - 1]


def decide(pages: list[QuestionScore], records: list[QuestionScore]) -> dict:
    """Apply the decision rule in README.md to two runs over the same questions."""
    other = {row.id: row for row in records}
    if len(other) != len(pages) or any(row.id not in other for row in pages):
        raise ValueError("The two runs cover different questions.")

    def gain(rows: list[QuestionScore]) -> float:
        return statistics.mean(other[r.id].score - r.score for r in rows) if rows else 0.0

    low, high = paired_interval([(r.type, other[r.id].score - r.score) for r in pages])
    before, after = summarize(pages), summarize(records)
    guardrails = {
        "answerable score is not lower": gain([r for r in pages if r.type != "unanswerable"]) >= 0,
        "abstention is not worse": gain([r for r in pages if r.type == "unanswerable"]) >= 0,
        "still ahead without the image-only binder": (
            gain([r for r in pages if not r.uses_image_only_binder]) > 0
        ),
        f"citation precision is at least {MIN_CITATION}": (
            (after["citation"] or 0) >= MIN_CITATION
        ),
        f"wrong context rises by at most {MAX_EXTRA_WRONG_CONTEXT}": (
            (after["wrong_context"] or 0) - (before["wrong_context"] or 0)
            <= MAX_EXTRA_WRONG_CONTEXT
        ),
    }
    difference = gain(pages)
    better = difference >= MARGIN and low > 0
    if better and all(guardrails.values()):
        verdict = "records"
    elif better or high < MARGIN:
        verdict = "pages"
    else:
        verdict = "undecided"
    return {
        "verdict": verdict,
        "difference": round(difference, 4),
        "interval_95": [round(low, 4), round(high, 4)],
        "failed_guardrails": [name for name, passed in guardrails.items() if not passed],
        "pages": before,
        "records": after,
    }


# --- Commands ------------------------------------------------------------------------------------


def load_questions(split: Split) -> list[Question]:
    rows = json.loads((EVAL_DIR / f"{split}.json").read_text())
    return [Question.model_validate(row) for row in rows]


class Run(BaseModel):
    name: str
    system: Literal["pages", "records"]
    split: Split
    filters: bool
    index: str
    budgets: list[int]
    judge_model: str
    # New spend only. Verdicts already in the cache cost nothing.
    judge_dollars: float
    # Runs are comparable only when they used the same questions and labels.
    questions_sha256: str
    summary: dict
    rows: list[QuestionScore]


def questions_digest(split: Split) -> str:
    return sha256((EVAL_DIR / f"{split}.json").read_bytes()).hexdigest()


def run(system_name: Literal["pages", "records"], name: str, split: Split, filters: bool) -> Run:
    settings = get_settings()
    system = page_system(settings) if system_name == "pages" else record_system(settings)
    scorer = Scorer(settings)
    questions = load_questions(split)
    answers = []
    for question in questions:
        started = time.perf_counter()
        answer = system(question, filters)
        answer.latency_ms = (time.perf_counter() - started) * 1000
        answers.append(answer)
    # The full responses hold binder text, so they stay in private state. Scores are committed.
    DiskCache(settings.rag_state_dir, "design-answers").put(
        cache_key(name), {q.id: a.model_dump() for q, a in zip(questions, answers, strict=True)}
    )
    with ThreadPoolExecutor(8) as pool:
        rows = list(pool.map(scorer.score, questions, answers))
    return Run(
        name=name,
        system=system_name,
        split=split,
        filters=filters,
        index=Retriever(settings).revision() if system_name == "pages" else "records",
        budgets=scorer.budgets,
        judge_model=JUDGE_MODEL,
        judge_dollars=round(scorer.judge.dollars, 4),
        questions_sha256=questions_digest(split),
        summary=summarize(rows),
        rows=rows,
    )


def load_run(name: str) -> Run:
    return Run.model_validate_json((RUNS_DIR / f"{name}.json").read_text())


def compare(pages_name: str, records_name: str) -> dict:
    pages, records = load_run(pages_name), load_run(records_name)
    if (pages.system, records.system) != ("pages", "records"):
        raise SystemExit("Give the page run first and the record run second.")
    for field in ("split", "filters", "budgets", "judge_model", "questions_sha256"):
        if getattr(pages, field) != getattr(records, field):
            raise SystemExit(f"The runs differ in {field}, so they cannot be compared.")
    result = decide(pages.rows, records.rows)
    if pages.split != "held_out" or pages.filters:
        result["note"] = "Not the deciding comparison: that one is held-out without filters."
    return result


def check_labels(data_dir: Path) -> tuple[list[str], list[str]]:
    """Problems, then notes, from checking the labels against the PDF text.

    A note says the same words are on another page too, so a person should confirm that page is
    about something else. Image-only pages were checked by eye instead.
    """
    problems: list[str] = []
    notes: list[str] = []
    ids: Counter[str] = Counter()
    pages_by_source: dict[str, list[str]] = {}
    for split in ("dev", "held_out"):
        for question in load_questions(split):
            ids[question.id] += 1
            for fact in question.facts:
                if fact.source_id not in PILOT_SOURCES:
                    problems.append(f"{question.id}: {fact.source_id} is not a pilot binder")
                    continue
                if fact.source_id not in pages_by_source:
                    with pymupdf.open(data_dir / f"{fact.source_id}.pdf") as pdf:
                        pages_by_source[fact.source_id] = [page.get_text() for page in pdf]
                texts = pages_by_source[fact.source_id]
                if max(fact.pages) > len(texts):
                    problems.append(f"{question.id}: {fact.source_id} has {len(texts)} pages")
                    continue
                if fact.check != "text" or fact.source_id == IMAGE_ONLY_SOURCE:
                    continue
                found = {n for n, text in enumerate(texts, start=1) if matches(text, fact.match)}
                where = f"{question.id}: {fact.source_id} {fact.fact!r}"
                if missing := set(fact.pages) - found:
                    problems.append(f"{where} is not in the text of pages {sorted(missing)}")
                if extra := found - set(fact.pages):
                    notes.append(f"{where} also matches pages {sorted(extra)}")
    problems += [f"{key}: used {count} times" for key, count in ids.items() if count > 1]
    return problems, notes


class JudgeLabel(BaseModel):
    """A person's verdict on whether `text` supports `fact`, written before the judge ran."""

    source_id: str
    origin: Literal["page_search", "written"]
    fact: str
    text: str
    supported: bool


def judge_agreement(settings: Settings) -> dict:
    labels = [
        JudgeLabel.model_validate_json(line)
        for line in LABELS_FILE.read_text().splitlines()
        if line.strip()
    ]
    judge = Judge(settings)

    def ask(label: JudgeLabel) -> bool:
        team, season = label.source_id.split("-")
        hit = Hit(
            source_id=label.source_id,
            team=team,
            season=int(season),
            passages=[Passage(text=label.text, pages=[1])],
        )
        return judge.supporting_passages(hit, [label.fact])[0] is not None

    with ThreadPoolExecutor(8) as pool:
        verdicts = list(pool.map(ask, labels))
    pairs = Counter((label.supported, verdict) for label, verdict in zip(labels, verdicts))
    agreed = (pairs[True, True] + pairs[False, False]) / len(labels)
    person_yes = (pairs[True, True] + pairs[True, False]) / len(labels)
    judge_yes = (pairs[True, True] + pairs[False, True]) / len(labels)
    chance = person_yes * judge_yes + (1 - person_yes) * (1 - judge_yes)
    return {
        "labels": len(labels),
        "agreement": round(agreed, 4),
        "cohens_kappa": round((agreed - chance) / (1 - chance), 4) if chance < 1 else None,
        "judge_too_strict": pairs[True, False],
        "judge_too_lenient": pairs[False, True],
        "disagreements": [
            {"source_id": label.source_id, "fact": label.fact, "person": label.supported}
            for label, verdict in zip(labels, verdicts, strict=True)
            if label.supported != verdict
        ],
        "dollars": round(judge.dollars, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run_parser = sub.add_parser("run", help="Ask one system every question in a split and score.")
    run_parser.add_argument("--system", choices=("pages", "records"), required=True)
    run_parser.add_argument("--name", required=True)
    run_parser.add_argument("--split", choices=("dev", "held_out"), default="dev")
    run_parser.add_argument(
        "--filters", action="store_true", help="Pass the teams and seasons the question names."
    )
    compare_parser = sub.add_parser("compare", help="Apply the decision rule to two runs.")
    compare_parser.add_argument("pages_run")
    compare_parser.add_argument("records_run")
    sub.add_parser("check", help="Check the labels against the binder PDFs.")
    sub.add_parser("agreement", help="Compare the model judge with hand labels.")
    args = parser.parse_args()

    if args.command == "run":
        result = run(args.system, args.name, args.split, args.filters)
        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        path = RUNS_DIR / f"{args.name}.json"
        path.write_text(result.model_dump_json(indent=1) + "\n")
        print(json.dumps(result.summary, indent=1))
        print(f"wrote {path}", file=sys.stderr)
    elif args.command == "compare":
        print(json.dumps(compare(args.pages_run, args.records_run), indent=1))
    elif args.command == "agreement":
        print(json.dumps(judge_agreement(get_settings()), indent=1))
    else:
        problems, notes = check_labels(get_settings().data_dir)
        print("\n".join(f"note: {note}" for note in notes))
        print("\n".join(problems) or "Labels agree with the PDFs.")
        sys.exit(bool(problems))


if __name__ == "__main__":
    main()
