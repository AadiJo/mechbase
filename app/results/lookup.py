"""Season results from the committed snapshot. Reads one local file and never calls a service.

`python -m app.results.snapshot` writes that file. A result describes the whole robot and its
drive team, so it can sit next to a design but is never evidence that the design caused it.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal, NamedTuple

from pydantic import BaseModel, Field

from app.designs.models import SeasonResult

SNAPSHOT_PATH = Path(__file__).resolve().parents[2] / "catalog" / "results.json"

DataSource = Literal["statbotics", "the_blue_alliance"]


class TeamRow(NamedTuple):
    """One team's season, stored as a JSON array in this order. Null means the source lacks it."""

    wins: int | None
    losses: int | None
    ties: int | None
    epa: float | None
    epa_percentile: float | None
    awards: list[str] | None


class SeasonCoverage(BaseModel):
    """Where a season's results come from, or why there are none."""

    season: int
    data_source: DataSource | None = Field(description="Null when the season has no results.")
    source_url: str | None = None
    note: str | None = Field(default=None, description="What a reader must know before comparing.")


class Season(SeasonCoverage):
    teams: dict[str, TeamRow] = Field(default_factory=dict)


class Snapshot(BaseModel):
    seasons: dict[int, Season]

    def coverage(self, season: int) -> SeasonCoverage | None:
        found = self.seasons.get(season)
        return found and SeasonCoverage(**found.model_dump(exclude={"teams"}))

    def result(self, team: str, season: int) -> SeasonResult | None:
        found = self.seasons.get(season)
        row = found and found.teams.get(team)
        if not found or not row or not found.data_source or not found.source_url:
            return None
        # TBA has a page per team. The Statbotics export is one file for every team.
        source_url = (
            f"https://www.thebluealliance.com/team/{team}/{season}"
            if found.data_source == "the_blue_alliance"
            else found.source_url
        )
        return SeasonResult(
            team=team,
            season=season,
            data_source=found.data_source,
            source_url=source_url,
            **row._asdict(),
        )


def load_snapshot(path: Path) -> Snapshot:
    return Snapshot.model_validate_json(path.read_bytes())


@lru_cache
def _committed() -> Snapshot:
    return load_snapshot(SNAPSHOT_PATH)


def season_result(team: str, season: int) -> SeasonResult | None:
    """How a team's robot did that season. `season_coverage` explains a None for a whole season."""
    return _committed().result(team, season)


def season_coverage(season: int) -> SeasonCoverage | None:
    """Source and caveats for a season, or None if the snapshot does not know the season."""
    return _committed().coverage(season)
