"""Read teams, seasons, and mechanisms out of a search query, but only when they are unambiguous.

A wrong filter hides the right answer, while a missed one only leaves the ranking to do the work.
So "254", "2024", and "elevator" become filters, and "775 motor", "1 Kraken", "since 2022",
"2024 aluminum", and "arm" do not.
"""

import re
from collections.abc import Collection
from dataclasses import dataclass, field

from app.rag.models import MechanismType
from app.rag.sources import GAME_NAMES

FIRST_SEASON = 1992
# "Power Up", "Breakaway", and "Rebuilt" are also ordinary words in a robot question.
AMBIGUOUS_GAMES = {"power up", "breakaway", "rebuilt"}

NUMBER = re.compile(r"(?<![\w.:/#\-])\d{1,5}(?![\w:/%°\"″”]|\.\d|-\d)")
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
    r"\s*-?(?:rpm|volts?|amps?|watts?|mm|cm|inch(?:es)?|ft|feet|foot|lbs?|pounds?|kg|sec(?:onds?)?|"
    r"ms|deg(?:rees?)?|percent|teeth|tooth|dp|fps|nm|psi|motors?|aluminum|aluminium|alloy|series|"
    r"bearings?|chain|belts?)\b",
    re.IGNORECASE,
)
# A 3 to 5 digit number is a team if it stands right next to a season or mechanism, unless it is
# one of these motors and alloys.
PART_NUMBERS = {"500", "550", "775", "2024", "5052", "6061", "6063", "7075"}
# "254-2023" and "frc254"
BINDER_ID = re.compile(r"(?<![\w.])(\d{1,5})(?:-\d)?-(20\d\d)(?!\w)")
GLUED_TEAM = re.compile(r"\b(team|frc)(?=\d)", re.IGNORECASE)
# "since 2022" or "not 254" name a season or team without asking for exactly it.
NOT_EXACT = re.compile(
    r"\b(?:since|after|before|until|not|except|excluding|without|besides|than|"
    r"other than|pre|post)[\s-]+(?:teams?\s+|frc\s+)?$",
    re.IGNORECASE,
)

# Teams and binders file the same part under different types, so a term filters on every type its
# record could have. Terms with an everyday or shared meaning ("arm", "claw", "winch") are left out.
MECHANISM_TERMS: list[tuple[str, tuple[MechanismType, ...]]] = [
    (r"elevators?", ("elevator",)),
    (r"swerve|drive\s?trains?|drive\s?bases?|tank drive|west coast drive", ("drivetrain",)),
    (r"intakes?", ("intake", "end_effector")),
    (r"shooters?|flywheels?", ("shooter",)),
    (r"hoods?", ("hood", "shooter")),
    (r"turrets?", ("turret", "shooter")),
    (r"climbers?", ("climber",)),
    (r"wrists?", ("wrist", "arm", "end_effector")),
    (r"end[\s-]effectors?", ("end_effector", "intake")),
    (r"indexers?|spindexers?|hoppers?|serializers?", ("indexer", "hopper")),
    (r"bumpers?", ("bumpers",)),
]
# "over the bumper intake" is about the intake.
PASSING_MENTION = re.compile(
    r"\b(?:over|under|through|behind|inside)[\s-]the[\s-]bumpers?\b", re.IGNORECASE
)


@dataclass
class QueryFilters:
    teams: list[str] = field(default_factory=list)
    seasons: list[int] = field(default_factory=list)
    mechanisms: list[MechanismType] = field(default_factory=list)


def read_filters(query: str, indexed_teams: Collection[str], last_season: int) -> QueryFilters:
    """Filters the query clearly asks for. `last_season` bounds which numbers can be years."""
    query = GLUED_TEAM.sub(r"\1 ", BINDER_ID.sub(_split_binder_id, query))
    filters = QueryFilters(mechanisms=_mechanisms(query))
    for year, game in GAME_NAMES.items():
        if game.casefold() in AMBIGUOUS_GAMES:
            continue
        if re.search(rf"\b{re.escape(game)}\b(?! at home)", query, re.IGNORECASE):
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
        if NOT_EXACT.search(before):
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
    names = "|".join([season, *(term for term, _ in MECHANISM_TERMS)])
    return bool(
        re.match(rf"\s+(?:{names})\b", after, re.IGNORECASE)
        or re.search(rf"\b{season}\s+$", before)
    )


def _mechanisms(query: str) -> list[MechanismType]:
    """Every type the named mechanisms could be filed under. A query about how two mechanisms
    work together keeps records of both."""
    text = PASSING_MENTION.sub(" ", query)
    found: dict[MechanismType, None] = {}
    for term, types in MECHANISM_TERMS:
        if re.search(rf"\b(?:{term})\b", text, re.IGNORECASE):
            found |= dict.fromkeys(types)
    return list(found)
