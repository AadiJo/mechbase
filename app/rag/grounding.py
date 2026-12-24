"""What a set of binder pages can support, and who to credit for it.

Search ranks pages. This module adds what a caller needs to use them honestly: which binders the
filters cover, how those robots did, what the pages cannot show, and where each binder came from.
"""

from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass

from app.catalog.models import BinderEntry
from app.rag.models import (
    AppliedFilters,
    MechanismType,
    SearchCoverage,
    SeasonResultGap,
    SeasonResults,
    SourceCredit,
)
from app.results.lookup import season_coverage, season_result

UNKNOWN_SOURCE = (
    "Original source unknown: this exact PDF is not in the binder catalog, so there is no release "
    "page to link. Say so instead of guessing one."
)
EVIDENCE_LIMITS = [
    (
        "Binders describe how robots were designed. They do not show who won or whose design was "
        "best, and search order is relevance, not quality."
    ),
    (
        "Season results describe the whole robot and its drive team. They never show that one "
        "mechanism caused a result."
    ),
]
# Listing more binders than this in a sentence stops helping. `coverage` always has every team.
MAX_LISTED_ROBOTS = 8

# A question naming more robots or seasons than this reads as a survey, not a comparison.
MAX_COMPARED = 8

# A question is about results when it is closer to one of the first list than to any of the second.
# Comparing meanings catches "made it to Einstein" or "undefeated", which no word list would.
RESULT_QUESTIONS = [
    "Which teams won an event?",
    "Who won the championship?",
    "What was the team's win-loss record?",
    "Which robot had the highest OPR or EPA?",
    "Which robots ranked highest in the season?",
    "What awards did the team win?",
    "Which robots made it to the finals or to Einstein?",
    "Which teams were alliance captains or picked in alliance selection?",
    "How well did the robot perform at competition?",
    "How many matches did the robot win or lose?",
]
DESIGN_QUESTIONS = [
    "How does the mechanism work?",
    "What gear ratio and motors does it use?",
    "What are good designs for this mechanism?",
    "Which materials and dimensions were used?",
    "How did the team build and iterate on the robot?",
    "What was the team's match strategy and scoring approach?",
    "Which robots used this kind of mechanism?",
    "What is the best way to build this part?",
    "How fast or strong is the mechanism?",
]
RESULT_MARGIN = 0.07


@dataclass(frozen=True)
class IndexedBinder:
    """The payload fields that filters and coverage need, gathered over a binder's pages."""

    source_id: str
    team: str | None
    year: int | None
    mechanism_types: frozenset[MechanismType]


def matches(binder: IndexedBinder, filters: AppliedFilters) -> bool:
    return (
        (not filters.team_numbers or binder.team in filters.team_numbers)
        and (not filters.years or binder.year in filters.years)
        and (not filters.source_ids or binder.source_id in filters.source_ids)
        and (
            not filters.mechanism_types
            or not binder.mechanism_types.isdisjoint(filters.mechanism_types)
        )
    )


def compared(filters: AppliedFilters, binders: Sequence[IndexedBinder]) -> dict[str, list[str]]:
    """Source ids of each robot or season being compared, by name. Empty when it is not a comparison.

    `binders` are the ones that match the filters. Naming two teams compares teams, naming two
    seasons compares seasons, and passing two source ids compares binders.
    """
    by_team, by_year = len(filters.team_numbers) > 1, len(filters.years) > 1
    by_binder = len(filters.source_ids) > 1
    sides: dict[str, list[str]] = {}
    for binder in binders:
        parts = [
            f"team {binder.team}" if by_team else "",
            str(binder.year) if by_year else "",
            binder.source_id if by_binder else "",
        ]
        sides.setdefault(" ".join(filter(None, parts)), []).append(binder.source_id)
    return sides if 1 < len(sides) <= MAX_COMPARED else {}


def weak_sides(names: Sequence[str]) -> str:
    """For a comparison where some robot or season only has a page below the relevance cutoff."""
    return (
        f"No page was clearly relevant for {' or '.join(names)}, so the closest one is included "
        "with score_band weak. Check that it answers the question before using it."
    )


def coverage(filters: AppliedFilters, binders: Sequence[IndexedBinder]) -> SearchCoverage:
    """What the index holds for these filters. `binders` are the ones that match them."""
    robots = {(b.team, b.year) for b in binders if b.team and b.year}
    teams, years = _teams(binders), _years(binders)
    return SearchCoverage(
        binders=len(binders),
        robots=len(robots),
        robots_with_results=sum(season_result(team, year) is not None for team, year in robots),
        teams=teams,
        years=years,
        missing_teams=[team for team in filters.team_numbers if team not in teams],
        missing_years=[year for year in filters.years if year not in years],
    )


def evidence_limits(covered: SearchCoverage, binders: Sequence[IndexedBinder]) -> list[str]:
    limits = [*EVIDENCE_LIMITS, _scope(covered, binders)]
    missing = [
        *(f"team {team}" for team in covered.missing_teams),
        *(f"the {year} season" for year in covered.missing_years),
    ]
    if missing and binders:
        limits.append(
            f"No binder under these filters is from {' or '.join(missing)}, so nothing here "
            "describes that."
        )
    return limits


def not_indexed(filters: AppliedFilters, binders: Sequence[IndexedBinder]) -> str:
    """Why no binder matches, and the nearest thing that is indexed. `binders` is the whole index."""
    in_team = [b for b in binders if b.team in filters.team_numbers]
    in_years = [b for b in binders if b.year in filters.years]
    known = [b.source_id for b in binders if b.source_id in filters.source_ids]
    asked = [
        f"{label} {' or '.join(map(str, values))}"
        for label, values in (
            ("team", filters.team_numbers),
            ("season", filters.years),
            ("source_ids", filters.source_ids),
            ("mechanism_types", filters.mechanism_types),
        )
        if values
    ]
    sentences = [f"No indexed binder matches {', '.join(asked)}."]
    if filters.team_numbers and not in_team:
        near = in_years or binders
        season = f" for {' or '.join(map(str, filters.years))}" if in_years else ""
        sentences.append(f"Indexed teams{season}: {', '.join(_teams(near))}.")
    elif filters.team_numbers and filters.years:
        sentences.append(
            f"Indexed seasons for team {' or '.join(filters.team_numbers)}: "
            f"{', '.join(map(str, _years(in_team)))}."
        )
        if in_years:
            sentences.append(
                f"Indexed teams for {' or '.join(map(str, filters.years))}: "
                f"{', '.join(_teams(in_years))}."
            )
    if filters.years and not in_years:
        sentences.append(f"Indexed seasons: {', '.join(map(str, _years(binders)))}.")
    if filters.source_ids and not known:
        sentences.append("Use list_sources or GET /sources for valid source ids.")
    return " ".join(sentences)


def question_hint(filters: AppliedFilters) -> str:
    """How to undo filters that were guessed from the question. Empty when there are none."""
    guessed = [name for name, origin in filters.origins.items() if origin == "question"]
    if not guessed:
        return ""
    return (
        f" {' and '.join(guessed)} came from the question. If that reading is wrong, pass the "
        "right value or filters_from_question=false."
    )


def season_results(robots: Iterable[tuple[str | None, int | None]]) -> SeasonResults:
    """One result per robot, plus a note for each season that lacks some or needs a caveat."""
    found = SeasonResults()
    by_season: dict[int, list[str]] = {}
    for team, year in dict.fromkeys(robots):
        if team is None or year is None:
            continue
        missing = by_season.setdefault(year, [])
        result = season_result(team, year)
        if result:
            found.robots.append(result)
        else:
            missing.append(team)
    for season, teams in by_season.items():
        source = season_coverage(season)
        notes = [source.note] if source and source.note else []
        if teams and not notes:
            notes = [f"No {season} result is available for these teams."]
        if notes:
            found.notes.append(
                SeasonResultGap(season=season, teams_without_results=teams, note=" ".join(notes))
            )
    return found


def results_not_in_binders(found: SeasonResults) -> str:
    """The answer to a question about results: what binders lack, and what is known instead."""
    if found.robots:
        known = (
            "season_results has the season record or EPA of "
            f"{', '.join(f'{r.team} ({r.season})' for r in found.robots)} and nothing about other "
            "teams or single events."
        )
    else:
        known = "No season results are available for these robots either."
    return (
        "This seems to ask how robots performed, which binders do not record. The pages below only "
        f"show designs, so do not present their teams as the answer. {known}"
    )


def asks_about_results(
    query: Sequence[float],
    result_examples: Sequence[Sequence[float]],
    design_examples: Sequence[Sequence[float]],
) -> bool:
    """Compare a query embedding with embeddings of RESULT_QUESTIONS and DESIGN_QUESTIONS."""

    def closest(examples: Sequence[Sequence[float]]) -> float:
        return max(sum(a * b for a, b in zip(query, example, strict=True)) for example in examples)

    return closest(result_examples) - closest(design_examples) >= RESULT_MARGIN


def source_credit(entry: BinderEntry | None, source_version: str) -> SourceCredit:
    """Credit for one binder file. An entry for a different file credits nobody."""
    if entry is None or not entry.sha256.startswith(source_version):
        return SourceCredit(note=UNKNOWN_SOURCE)
    return SourceCredit(
        team_name=entry.team_name,
        binder_title=entry.title,
        release_url=entry.published_at,
        pdf_url=entry.pdf_url,
        cad=entry.cad,
        note=None if entry.published_at else "The team's release page has not been found.",
    )


def _scope(covered: SearchCoverage, binders: Sequence[IndexedBinder]) -> str:
    count = f"{covered.binders} binder{'' if covered.binders == 1 else 's'}"
    if 0 < covered.robots <= MAX_LISTED_ROBOTS:
        robots = sorted({(b.year, b.team) for b in binders if b.team and b.year})
        count += f": {', '.join(f'team {team} ({year})' for year, team in robots)}"
    return (
        f"This search covers {count}. Robots without an indexed binder are missing, so this "
        "cannot show what was best or most common in a season."
    )


def _teams(binders: Collection[IndexedBinder]) -> list[str]:
    return sorted({b.team for b in binders if b.team}, key=int)


def _years(binders: Collection[IndexedBinder]) -> list[int]:
    return sorted({b.year for b in binders if b.year})
