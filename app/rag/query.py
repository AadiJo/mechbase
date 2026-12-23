"""Read teams and seasons out of a search query, but only when they are unambiguous.

A wrong filter hides the right answer, while a missed one only leaves the ranking to do the work.
So "254" and "2024" become filters, and "775 motor", "1 Kraken", "since 2022", and "2024 aluminum"
do not. Mechanism words never do: a query can ask about a part under any name ("chassis", "lift"),
so a filter built from known names would hide the parts it does not know.
"""

import re
from collections.abc import Collection
from dataclasses import dataclass, field

from app.rag.sources import GAME_NAMES

FIRST_SEASON = 1992
# "Power Up", "Breakaway", and "Rebuilt" are also ordinary words in a robot question.
AMBIGUOUS_GAMES = {"power up", "breakaway", "rebuilt"}

# A whole number: not part of a ratio, fraction, decimal, price, or part name such as 2024-T3.
# Ordinary punctuation after it is fine, as in "in 2023 and 2024: motors".
NUMBER = re.compile(r"(?<![\w.:/#$\-])\d{1,5}(?!\w|\s*[:/]\s*\d|\.\d|-\d|-[tT]\d)")
# "2023/2024"
SEASON_SLASH = re.compile(r"\b(20\d\d)\s*/\s*(?=20\d\d\b)")
SEASON_RANGE = re.compile(r"\b(20\d\d)\s*(?:-|–|to|through)\s*(20\d\d)\b")
TEAM_BEFORE = re.compile(r"\b(?:teams?|frc)\s*#?\s*$", re.IGNORECASE)
# "teams 254 and 1323": the cue carries over to the next number.
LIST_JOIN = re.compile(
    r"\s*(?:,|and|or|&|vs\.?|versus|,\s*and)\s*(?:teams?\s*|frc\s*)?", re.IGNORECASE
)
# "did 6328 build", "6328's elevator"
ACTOR_BEFORE = re.compile(r"\b(?:did|does|do|by|from|like|has|is|was)\s+$", re.IGNORECASE)
POSSESSIVE = re.compile(r"['’]s?\b")
# Words that turn any number into a measurement or part, even one that is also a team or season.
MEASURED = re.compile(
    r"\s*[%°\"″”]|\s*-?(?:rpm|volts?|amps?|watts?|mm|cm|inch(?:es)?|ft|feet|foot|lbs?|lbf|pounds?|"
    r"kg|sec(?:onds?)?|ms|deg(?:rees?)?|percent|teeth|tooth|dp|fps|nm|psi|points?|pts|hours?|"
    r"dollars?|motors?|aluminum|aluminium|steel|alloy|extrusions?|plates?|series|bearings?|chain|belts?)\b",
    re.IGNORECASE,
)
# A 3 to 5 digit number is a team if it stands right next to a season or mechanism, unless it is
# one of these motors, alloys, and extrusions.
PART_NUMBERS = {
    *("500", "550", "775"),
    *("2024", "4130", "5052", "6061", "6063", "7075", "8020"),
}
MECHANISM_WORD = (
    r"elevators?|swerve|drive\s?trains?|drive\s?bases?|intakes?|shooters?|flywheels?|hoods?|"
    r"turrets?|climbers?|wrists?|end[\s-]effectors?|indexers?|spindexers?|hoppers?|serializers?"
)
# "254-2023" and "frc254"
BINDER_ID = re.compile(r"(?<![\w.])(\d{1,5})(?:-\d)?-(20\d\d)(?!\w)")
GLUED_TEAM = re.compile(r"\b(team|frc)(?=\d)", re.IGNORECASE)
# "since 2022", "2022 or later", and "not 254" name a season or team without asking for exactly it.
NOT_EXACT_BEFORE = re.compile(
    r"\b(?:since|after|before|until|not|except|excluding|without|besides|than|"
    r"other than|pre|post)[\s-]+(?:from\s+|in\s+)?(?:teams?\s+|frc\s+)?$",
    re.IGNORECASE,
)
NOT_EXACT_AFTER = re.compile(
    r"\s*\+|\s*(?:(?:or|and)\s+(?:later|newer|earlier|older|after|before|up)|onwards?)\b",
    re.IGNORECASE,
)


@dataclass
class QuestionFilters:
    teams: list[str] = field(default_factory=list)
    seasons: list[int] = field(default_factory=list)


def read_filters(query: str, indexed_teams: Collection[str], last_season: int) -> QuestionFilters:
    """Filters the query clearly asks for. `last_season` bounds which numbers can be years."""
    query = SEASON_SLASH.sub(r"\1 and ", query)
    query = GLUED_TEAM.sub(r"\1 ", BINDER_ID.sub(_split_binder_id, query))
    filters = QuestionFilters()
    for year, game in GAME_NAMES.items():
        # People write "Deep Space" without the "Destination:".
        name = game.removeprefix("Destination: ")
        if name.casefold() in AMBIGUOUS_GAMES:
            continue
        if re.search(rf"\b{re.escape(name)}\b(?! at home)", query, re.IGNORECASE):
            filters.seasons.append(year)
    for match in SEASON_RANGE.finditer(query):
        first, last = int(match[1]), int(match[2])
        if first < last <= last_season:
            filters.seasons += range(first, last + 1)

    previous_team_end: int | None = None
    for match in NUMBER.finditer(query):
        number, before, after = match[0], query[: match.start()], query[match.end() :]
        joined = previous_team_end is not None and LIST_JOIN.fullmatch(
            query[previous_team_end : match.start()]
        )
        named = bool(TEAM_BEFORE.search(before) or joined)
        if NOT_EXACT_BEFORE.search(before) or NOT_EXACT_AFTER.match(after):
            continue
        if not named and MEASURED.match(after):
            continue
        is_season = len(number) == 4 and FIRST_SEASON <= int(number) <= last_season
        if is_season and (not named or (joined and number not in indexed_teams)):
            filters.seasons.append(int(number))
            continue
        # One or two digits are nearly always a count, ratio, or size, even when that team is
        # indexed, so a low-numbered team has to be named: "team 1", "48's elevator".
        if (
            named
            or (number in indexed_teams and (len(number) >= 3 or POSSESSIVE.match(after)))
            or (len(number) >= 3 and (ACTOR_BEFORE.search(before) or POSSESSIVE.match(after)))
            or (len(number) >= 3 and number not in PART_NUMBERS and _beside_name(before, after))
        ):
            filters.teams.append(number)
            previous_team_end = match.end()
    filters.teams = list(dict.fromkeys(filters.teams))
    filters.seasons = sorted(set(filters.seasons))
    return filters


def _split_binder_id(match: re.Match[str]) -> str:
    """ "254-2023" is a binder, but "2023-2025" is a range of seasons."""
    if len(match[1]) == 4 and match[1].startswith("20") and int(match[1]) < int(match[2]):
        return match[0]
    return f"team {match[1]} {match[2]}"


def _beside_name(before: str, after: str) -> bool:
    season = r"(?:19|20)\d\d"
    return bool(
        re.match(rf"\s+(?:{season}|{MECHANISM_WORD})\b", after, re.IGNORECASE)
        or re.search(rf"\b{season}\s+$", before)
    )
