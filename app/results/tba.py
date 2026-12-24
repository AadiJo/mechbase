"""Win-loss records and awards from The Blue Alliance API v3. Used only to build the snapshot."""

import re
import time
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from typing import Literal

import httpx
from pydantic import BaseModel, TypeAdapter

from app.results.lookup import TeamRow

API = "https://www.thebluealliance.com/api/v3"
# Regional, district, district championship, championship division and finals, district
# championship division, and festival of champions. Offseason (99) and preseason (100) are left out.
OFFICIAL_EVENT_TYPES = range(7)


class _Event(BaseModel):
    key: str
    name: str
    event_type: int
    end_date: date


class _Alliance(BaseModel):
    score: int
    team_keys: list[str]


class _Match(BaseModel):
    alliances: dict[Literal["red", "blue"], _Alliance]
    winning_alliance: Literal["red", "blue", ""]


class _Recipient(BaseModel):
    team_key: str | None
    awardee: str | None


class _Award(BaseModel):
    name: str
    recipient_list: list[_Recipient]


_EVENTS = TypeAdapter(list[_Event])
_MATCHES = TypeAdapter(list[_Match])
_AWARDS = TypeAdapter(list[_Award])


class _Cached(BaseModel):
    etag: str | None
    fresh_until: float
    body: str


class TbaClient:
    """GETs with the caching TBA asks for: reuse while fresh, then revalidate with the ETag."""

    def __init__(self, client: httpx.Client, key: str, cache_dir: Path) -> None:
        self.client = client
        self.key = key
        self.cache_dir = cache_dir

    def get(self, path: str) -> str:
        file = self.cache_dir / f"{path.strip('/').replace('/', '_')}.json"
        cached = _Cached.model_validate_json(file.read_bytes()) if file.exists() else None
        if cached and time.time() < cached.fresh_until:
            return cached.body
        headers = {"X-TBA-Auth-Key": self.key}
        if cached and cached.etag:
            headers["If-None-Match"] = cached.etag
        response = self.client.get(API + path, headers=headers)
        if cached and response.status_code == httpx.codes.NOT_MODIFIED:
            body = cached.body
        else:
            body = response.raise_for_status().text
        cache_control = response.headers.get("Cache-Control", "")
        if "no-store" not in cache_control:
            max_age = re.search(r"max-age=(\d+)", cache_control)
            entry = _Cached(
                etag=response.headers.get("ETag") or (cached and cached.etag),
                fresh_until=time.time() + (int(max_age[1]) if max_age else 0),
                body=body,
            )
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            file.write_text(entry.model_dump_json())
        return body


def season_rows(tba: TbaClient, season: int, today: date) -> dict[str, TeamRow] | None:
    """Every team that played an official match, or None while the season is still running.

    Counts qualification and playoff matches, as TBA's "official play" record does. Awards given to
    a person are left out: they do not describe the robot, and many name students.
    """
    events = [
        event
        for event in _EVENTS.validate_json(tba.get(f"/events/{season}"))
        if event.event_type in OFFICIAL_EVENT_TYPES
    ]
    if not events or max(event.end_date for event in events) >= today:
        return None
    records: defaultdict[str, Counter[str]] = defaultdict(Counter)
    awards: defaultdict[str, list[str]] = defaultdict(list)
    for event in sorted(events, key=lambda event: (event.end_date, event.key)):
        for match in _MATCHES.validate_json(tba.get(f"/event/{event.key}/matches/simple")):
            if any(alliance.score < 0 for alliance in match.alliances.values()):
                continue  # TBA scores an unplayed match -1.
            for color, alliance in match.alliances.items():
                outcome = (
                    "ties"
                    if not match.winning_alliance
                    else "wins"
                    if match.winning_alliance == color
                    else "losses"
                )
                for team_key in alliance.team_keys:
                    records[team_key.removeprefix("frc")][outcome] += 1
        for award in _AWARDS.validate_json(tba.get(f"/event/{event.key}/awards")):
            for recipient in award.recipient_list:
                if recipient.team_key and not recipient.awardee:
                    team = recipient.team_key.removeprefix("frc")
                    awards[team].append(f"{award.name}, {event.name}")
    return {
        team: TeamRow(
            wins=record["wins"],
            losses=record["losses"],
            ties=record["ties"],
            epa=None,
            epa_percentile=None,
            awards=awards[team],
        )
        for team, record in records.items()
    }
