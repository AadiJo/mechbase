"""Build `catalog/results.json`, the only file the server reads for season results.

Statbotics' published export covers 2010-2023. Later seasons come from The Blue Alliance and need
TBA_API_KEY. Without it they are written as empty seasons with the reason. Nothing is estimated.

    python -m app.results.snapshot
"""

import argparse
import csv
import hashlib
import json
from datetime import UTC, date, datetime
from pathlib import Path

import httpx

from app.rag.config import Settings, get_settings
from app.results.lookup import SNAPSHOT_PATH, Season, TeamRow
from app.results.tba import TbaClient, season_rows

EXPORT_COMMIT = "02113df5bc7c66655fd0496ead62ad4fc5212283"
EXPORT_SHA256 = "f918d8978bf75a23b3775201845e56c89cec1f00aef36871cf7fb4dae10c8dd0"
EXPORT_REPO = "avgupta456/statbotics-csvs"
EXPORT_FILE = "v3/team_years.csv"
# The export also has 2024 rows, but they were captured on 2024-03-01, before most teams had
# played: 2056 is 0-0-0 there and went 67-3-0. Those rows are never used.
EXPORT_SEASONS = range(2010, 2024)

NOTES = {
    2015: (
        "Most 2015 matches had no winner because teams advanced on average score, so win-loss "
        "records are null."
    ),
    2020: (
        "The season stopped in March 2020 because of COVID-19. Only teams that had already played "
        "have results, and percentiles compare only those teams."
    ),
    2021: "There was no in-person season in 2021, so there are no match results.",
}
NO_KEY = (
    "Not in this snapshot. The Statbotics export ends before this season was played, and no "
    "TBA_API_KEY was set when the snapshot was built."
)
UNFINISHED = "Not in this snapshot. The season was not over when the snapshot was built."
TBA_ONLY = "Win-loss records and team awards only. The Blue Alliance has no EPA, so it is null."


def fetch_export(client: httpx.Client, cache_dir: Path) -> str:
    """The pinned Statbotics CSV, downloaded once."""
    file = cache_dir / f"statbotics-{EXPORT_SHA256[:16]}.csv"
    if file.exists():
        return file.read_text(encoding="utf-8")
    url = f"https://raw.githubusercontent.com/{EXPORT_REPO}/{EXPORT_COMMIT}/{EXPORT_FILE}"
    content = client.get(url).raise_for_status().content
    if hashlib.sha256(content).hexdigest() != EXPORT_SHA256:
        raise ValueError("The Statbotics export does not match its pinned checksum.")
    cache_dir.mkdir(parents=True, exist_ok=True)
    file.write_bytes(content)
    return content.decode()


def statbotics_seasons(export: str) -> dict[int, Season]:
    """Teams with an official match. Win-loss counts leave out offseason events."""
    seasons = {
        season: Season(
            season=season,
            data_source="statbotics",
            source_url=f"https://github.com/{EXPORT_REPO}/blob/{EXPORT_COMMIT}/{EXPORT_FILE}",
            note=NOTES.get(season),
        )
        for season in EXPORT_SEASONS
        if season != 2021
    }
    for row in csv.DictReader(export.splitlines()):
        season = seasons.get(int(row["year"]))
        # EPA starts at a prior with epa_n 1 and only moves once a team plays.
        if not season or row["offseason"] == "t" or float(row["epa_n"]) <= 1:
            continue
        has_record = season.season != 2015
        season.teams[row["team"]] = TeamRow(
            wins=int(row["wins"]) if has_record else None,
            losses=int(row["losses"]) if has_record else None,
            ties=int(row["ties"]) if has_record else None,
            epa=float(row["epa"]),
            epa_percentile=float(row["total_epa_percentile"]),
            awards=None,
        )
    return seasons


def tba_season(tba: TbaClient | None, season: int, today: date) -> Season:
    if tba is None:
        return Season(season=season, data_source=None, note=NO_KEY)
    teams = season_rows(tba, season, today)
    if teams is None:
        return Season(season=season, data_source=None, note=UNFINISHED)
    return Season(
        season=season,
        data_source="the_blue_alliance",
        source_url=f"https://www.thebluealliance.com/events/{season}",
        note=TBA_ONLY,
        teams=teams,
    )


def dump(seasons: dict[int, Season]) -> str:
    """JSON with one team per line, so a rebuild diffs by team."""
    blocks = []
    for season in sorted(seasons):
        fields = seasons[season].model_dump(exclude={"teams"})
        header = ",\n".join(f"{json.dumps(k)}: {json.dumps(v)}" for k, v in fields.items())
        teams = ",\n".join(
            f"{json.dumps(team)}:{json.dumps(row, separators=(',', ':'), ensure_ascii=False)}"
            for team, row in sorted(
                seasons[season].teams.items(), key=lambda item: (len(item[0]), item[0])
            )
        )
        blocks.append(f'"{season}": {{\n{header},\n"teams": {{\n{teams}\n}}\n}}')
    return '{"seasons": {\n' + ",\n".join(blocks) + "\n}}\n"


def write_snapshot(settings: Settings, out: Path, client: httpx.Client, today: date) -> None:
    """Build every season first and write last, so a failure leaves the old snapshot in place."""
    cache_dir = settings.rag_state_dir / "results"
    seasons = statbotics_seasons(fetch_export(client, cache_dir))
    seasons[2021] = Season(season=2021, data_source=None, note=NOTES[2021])
    key = settings.tba_api_key
    tba = TbaClient(client, key, cache_dir / "tba") if key else None
    for season in range(EXPORT_SEASONS.stop, today.year + 1):
        seasons[season] = tba_season(tba, season, today)
    out.write_text(dump(seasons), encoding="utf-8")
    for season in sorted(seasons):
        found = seasons[season]
        summary = f"{len(found.teams)} teams from {found.data_source}"
        print(f"{season}: {summary if found.data_source else f'skipped. {found.note}'}")
    print(f"Wrote {out} ({out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Write the season results snapshot.")
    parser.add_argument("--out", type=Path, default=SNAPSHOT_PATH)
    args = parser.parse_args()
    with httpx.Client(timeout=60) as http:
        write_snapshot(get_settings(), args.out, http, datetime.now(UTC).date())
