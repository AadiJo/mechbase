"""Season results: the committed snapshot, and the command that writes it.

The snapshot tests read the real `catalog/results.json`. `catalog/results-spot-checks.json` holds
records read by hand from The Blue Alliance's team pages, a second source for the Statbotics rows.

The command test serves both hosts from memory, because the TBA path needs a personal key. It
cannot prove that the live API behaves the same way.

Failure modes covered:
- snapshot: a record disagrees with TBA, a low-ranked team is missing, 2015 shows playoff finals as
  a season record, 2021 or a skipped season returns values, an unknown team returns a result
- source mixing: a TBA row carries an EPA, or its source cannot be told from a Statbotics row
- counting: offseason events, unplayed matches, or offseason-only teams are included, ties or
  playoffs are dropped, a person's award is credited to the robot
- no key: TBA is called anyway, or the season disappears without a reason
- key: it leaks into a URL, the snapshot, or the cache
- caching: a fresh response is fetched again, a stale one is not revalidated, a 304 loses the body
- partial data: an unfinished season is written, a failed request or a changed export replaces a
  good snapshot
- determinism: the same inputs write different bytes
"""

import hashlib
import json
from datetime import date
from pathlib import Path

import httpx
import pytest

from app.rag.config import Settings
from app.results import snapshot
from app.results.lookup import SNAPSHOT_PATH, load_snapshot, season_coverage, season_result

CHECKS = json.loads((SNAPSHOT_PATH.parent / "results-spot-checks.json").read_text())


@pytest.mark.parametrize("check", CHECKS, ids=lambda c: f"{c['team']}-{c['season']}")
def test_snapshot_agrees_with_tba_team_pages(check: dict) -> None:
    result = season_result(check["team"], check["season"])
    coverage = season_coverage(check["season"])
    assert coverage is not None
    if coverage.data_source is None:
        assert result is None
        pytest.skip(f"{check['season']} is not in the snapshot: {coverage.note}")
    assert result is not None
    if check["official_record"] is None:
        assert (result.wins, result.losses, result.ties) == (None, None, None)
    else:
        assert f"{result.wins}-{result.losses}-{result.ties}" == check["official_record"]


def test_snapshot_is_honest_about_ranks_and_gaps() -> None:
    best, worst = season_result("254", 2018), season_result("5828", 2018)
    assert best is not None and worst is not None
    assert best.epa_percentile is not None and best.epa_percentile > 0.999
    assert worst.epa_percentile == 0
    assert best.data_source == "statbotics"
    assert best.awards is None  # The export has no awards, which is not the same as winning none.

    assert season_result("254", 2021) is None
    no_season = season_coverage(2021)
    assert no_season is not None and no_season.data_source is None and no_season.note
    assert season_result("99999", 2018) is None
    assert season_result("254", 1999) is None and season_coverage(1999) is None


KEY = "tba-key-for-tests"
EXPORT = (
    b"year,team,offseason,epa,epa_n,wins,losses,ties,total_epa_percentile\n"
    b"2015,1,f,9.5,5,4,0,0,0.5\n"
    b"2023,2,f,41.5,5.1,9,3,1,0.5\n"
    b"2023,1,f,12.25,4.9,3,9,1,0\n"
    b"2023,9999,t,50,5,0,0,0,NULL\n"
    b"2023,3,f,20,1,0,0,0,0.4\n"
    b"2024,1,f,15.22,1,0,0,0,0.5\n"
)


def match(red: list[str], blue: list[str], score: tuple[int, int], winner: str) -> dict:
    def side(teams: list[str], points: int) -> dict:
        return {"score": points, "team_keys": [f"frc{team}" for team in teams]}

    return {
        "alliances": {"red": side(red, score[0]), "blue": side(blue, score[1])},
        "winning_alliance": winner,
    }


def event(key: str, event_type: int, end: str) -> dict:
    return {"key": key, "name": f"Event {key}", "event_type": event_type, "end_date": end}


TBA = {
    "/events/2024": [
        event("2024aaa", 0, "2024-03-10"),
        event("2024cmp", 4, "2024-04-20"),
        event("2024off", 99, "2024-10-20"),
    ],
    "/event/2024aaa/matches/simple": [
        match(["1"], ["2"], (10, 5), "red"),
        match(["1"], ["2"], (7, 7), ""),
        match(["1"], ["2"], (-1, -1), ""),
    ],
    "/event/2024cmp/matches/simple": [match(["2"], ["1"], (30, 20), "red")],
    "/event/2024off/matches/simple": [match(["1"], ["2"], (99, 0), "red")],
    "/event/2024aaa/awards": [
        {"name": "Winner", "recipient_list": [{"team_key": "frc1", "awardee": None}]},
        {"name": "Volunteer", "recipient_list": [{"team_key": "frc1", "awardee": "A Person"}]},
        {"name": "Unclaimed", "recipient_list": [{"team_key": None, "awardee": None}]},
    ],
    "/event/2024cmp/awards": [],
    "/events/2025": [event("2025aaa", 1, "2025-03-10")],
}


class FakeHosts:
    """Serves the export and TBA. Events are always stale, everything else is fresh for an hour."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, int]] = []
        self.broken: str | None = None

    def __call__(self, request: httpx.Request) -> httpx.Response:
        response = self.respond(request)
        self.requests.append((str(request.url), response.status_code))
        return response

    def respond(self, request: httpx.Request) -> httpx.Response:
        if request.url.host == "raw.githubusercontent.com":
            assert "X-TBA-Auth-Key" not in request.headers
            return httpx.Response(200, content=EXPORT)
        assert request.url.host == "www.thebluealliance.com"
        assert request.headers["X-TBA-Auth-Key"] == KEY
        path = request.url.path.removeprefix("/api/v3")
        if path == self.broken:
            return httpx.Response(500)
        headers = {
            "ETag": f'"{path}"',
            "Cache-Control": f"public, max-age={0 if path.startswith('/events/') else 3600}",
        }
        if request.headers.get("If-None-Match") == headers["ETag"]:
            return httpx.Response(304, headers=headers)
        return httpx.Response(200, json=TBA[path], headers=headers)


def test_command_writes_a_snapshot_from_both_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(snapshot, "EXPORT_SHA256", hashlib.sha256(EXPORT).hexdigest())
    hosts = FakeHosts()
    out = tmp_path / "results.json"

    def run(key: str | None, today: date = date(2025, 3, 1)) -> bytes:
        settings = Settings(_env_file=None, TBA_API_KEY=key, RAG_STATE_DIR=tmp_path / "state")
        with httpx.Client(transport=httpx.MockTransport(hosts)) as client:
            snapshot.write_snapshot(settings, out, client, today)
        return out.read_bytes()

    run(None)
    assert not [url for url, _ in hosts.requests if "thebluealliance" in url]
    skipped = load_snapshot(out).seasons
    assert skipped[2024].data_source is None and "TBA_API_KEY" in (skipped[2024].note or "")
    assert load_snapshot(out).result("1", 2024) is None
    assert set(skipped[2023].teams) == {"1", "2"}
    from_export = load_snapshot(out).result("2", 2023)
    assert from_export is not None
    assert (from_export.wins, from_export.epa, from_export.epa_percentile) == (9, 41.5, 0.5)

    average_score_season = load_snapshot(out).result("1", 2015)
    assert average_score_season is not None
    assert (average_score_season.wins, average_score_season.epa) == (None, 9.5)

    first = run(KEY)
    winner = load_snapshot(out).result("1", 2024)
    assert winner is not None
    assert (winner.wins, winner.losses, winner.ties) == (1, 1, 1)
    assert winner.awards == ["Winner, Event 2024aaa"]
    assert (winner.epa, winner.epa_percentile) == (None, None)
    assert winner.data_source == "the_blue_alliance"
    assert winner.source_url == "https://www.thebluealliance.com/team/1/2024"
    other = load_snapshot(out).result("2", 2024)
    assert other is not None and other.awards == []
    unfinished = load_snapshot(out).coverage(2025)
    assert unfinished is not None and unfinished.data_source is None and unfinished.note

    hosts.requests.clear()
    assert run(KEY) == first
    assert [(url.rsplit("/v3")[-1], status) for url, status in hosts.requests] == [
        ("/events/2024", 304),
        ("/events/2025", 304),
    ]

    # 2025 is over by now, but one of its requests fails.
    hosts.broken = "/event/2025aaa/matches/simple"
    with pytest.raises(httpx.HTTPStatusError):
        run(KEY, date(2025, 6, 1))
    assert out.read_bytes() == first

    monkeypatch.setattr(snapshot, "EXPORT_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="checksum"):
        run(KEY)
    assert out.read_bytes() == first

    assert all(KEY not in url for url, _ in hosts.requests)
    assert all(KEY.encode() not in p.read_bytes() for p in tmp_path.rglob("*") if p.is_file())
