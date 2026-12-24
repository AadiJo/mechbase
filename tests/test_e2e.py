"""End to end: build a real index from generated binders, then use the REST API and MCP tools.

Uses real Voyage and Claude calls, so it needs VOYAGE_API_KEY and Anthropic credentials and is
skipped without them. Model outputs are cached in .pytest_cache/mechbase-rag-state, so reruns
are nearly free.

Failure modes covered:
- catalog: a missing binder is not downloaded, a download with the wrong sha256 is kept, a file
  already in the data dir is overwritten, a run with a bad binder reports success, a binder
  with no public PDF fails every run, a cataloged binder loses its credit URL, an uncataloged binder is not ingested, an edited PDF keeps the
  credit of the binder it replaced
- ingestion: wrong page count, figures not extracted, alias not created
- search: the matching page is not ranked first, an off-domain query is not abstained,
  team / mechanism filters leak other pages, image URLs do not serve, the unauthenticated
  image route serves page text
- filters read from the question: a season or team it names is ignored, a part number or count
  becomes a team, "since 2024" becomes an exact season, a wrong guess cannot be replaced or
  switched off, the response does not say where a filter came from
- limits: an unindexed team or season returns other robots, the refusal does not say what is
  indexed, one missing team of two goes unmentioned, coverage counts the whole index, a question
  about who won comes back as a plain list of designs
- credit and results: a cataloged binder lacks its team name, release page, PDF, or CAD, an
  uncataloged or edited binder is credited to someone, results repeat for every page of a robot,
  a season without results is silent, team context sends models to browse for local data
- comparisons: one robot fills the first results and hides the other, a named robot whose best page is
  under the cutoff disappears or passes as a good match, an off-domain question naming two robots
  returns weak pages, putting robots first overrides a requested sort or drops the best page, a
  question about one robot is reordered, similar pages are all marked weak
- what an agent receives: a spec printed late on a page is cut off, a spec that is only in a page
  image is indexed but never shown, credit is missing for a returned binder, metadata comes
  before the results
- MCP limits: one user can run unlimited paid searches, a cached repeat is charged, a second tool
  gets around the limit, free tools are blocked too
- MCP: search -> inspect -> render does not round-trip ids and asset ids, fetch misses
  neighbors, browse cannot find a section
- re-ingestion: ids from a replaced binder still resolve, renders of stale assets succeed,
  collections or artifacts older than the previous build are not pruned
"""

import io
import json
import os
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import partial
from hashlib import sha256
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import anyio
import httpx2
import pymupdf
import pytest
from fastapi.testclient import TestClient
from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.server.auth.provider import AccessToken
from PIL import Image, ImageDraw, ImageFont
from qdrant_client import QdrantClient

from app.api import auth
from app.api.auth import ApiKeyContext
from app.api.main import create_app
from app.catalog import fetch
from app.rag.config import Settings
from app.rag.ingest import build_index
from app.rag.models import SearchRequest
from app.rag.retrieval import Retriever

pytestmark = pytest.mark.skipif(
    not os.environ.get("VOYAGE_API_KEY")
    or not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")),
    reason="needs VOYAGE_API_KEY and Anthropic credentials",
)
STATE_DIR = Path(__file__).resolve().parents[1] / ".pytest_cache" / "mechbase-rag-state"
HEADERS = {"Authorization": "Bearer sk_test"}
CREDIT_URL = "https://www.chiefdelphi.com/t/team-9999-technical-binder/999999"
CAD_URL = "https://cad.example.com/5940-2018"

BINDERS = {
    "9999-2025.pdf": [
        ("Team 9999 Technical Binder", "Reefscape 2025. Thank you to our sponsors.", None),
        (
            "Elevator",
            (
                "Two-stage cascade elevator driven by two Kraken X60 motors through a 5:1 "
                "MAXPlanetary gearbox. HTD 5mm belts rig both stages. Carbon fiber tube stages "
                "ride on 3D printed bearing blocks. Top speed is 90 inches per second."
            ),
            "blue",
        ),
        (
            "Ground Intake",
            (
                "Over-the-bumper roller intake with 2 inch compliant wheels on hex shafts. A beam "
                "break sensor detects coral and stops the rollers. The intake pivots on a dead "
                "axle."
            ),
            "green",
        ),
        (
            "Climber",
            (
                "Deep cage climber. A winch spools Dyneema rope with a ratchet that holds the "
                "robot after the match ends. Two hooks grab the cage bars."
            ),
            None,
        ),
    ],
    # A real team and season, so the committed results snapshot has a row for it.
    "5940-2018.pdf": [
        (
            "Power Cube Intake",
            (
                "Pneumatic claw intake for power cubes. Two 775pro motors spin 4 inch compliant "
                "wheels and a cylinder clamps the cube."
            ),
            None,
        ),
        (
            "Cube Elevator",
            (
                "Continuous elevator that lifts power cubes to the scale. Two CIM motors drive a "
                "chain loop through a 10:1 gearbox."
            ),
            None,
        ),
    ],
    "2099-2024.pdf": [
        (
            "Shooter",
            (
                "Dual flywheel shooter for notes with an adjustable hood on a sector gear. Two "
                "Falcon 500 motors spin 4 inch stealth wheels. Backspin keeps the note flat into "
                "the speaker."
            ),
            "red",
        ),
        (
            "Drivetrain",
            (
                "Swerve drivetrain with four SDS MK4i modules in L2 gearing and NEO motors. The "
                "bellypan is 1/8 inch polycarbonate."
            ),
            None,
        ),
        # The ratio is past the first 500 characters of the page.
        (
            "Note Indexer",
            (
                "The indexer carries a note from the intake to the shooter and holds it there until "
                "the flywheels are at speed. We first tried a single belt on one side, but notes "
                "turned sideways and jammed against the frame. The second version drives the note "
                "from both sides with polyurethane belts, so it stays centered all the way up. A "
                "beam break near the top tells the robot that a note is ready, and the driver sees "
                "a light. Side plates are polycarbonate so students can watch for jams during a "
                "match and clear them quickly in the pit between matches. One NEO 550 drives both "
                "belts through a 17:43 reduction."
            ),
            None,
        ),
        ("Amp Arm Gearbox", "2x NEO Vortex\n23:1 cycloidal gearbox\n#35 chain to the arm", "scan"),
    ],
}


def write_binder(path: Path, pages: list[tuple[str, str, str | None]]) -> None:
    with pymupdf.open() as pdf:
        for heading, body, figure_color in pages:
            page = pdf.new_page()
            if figure_color == "scan":  # All of the text is inside an image.
                picture = Image.new("RGB", (1200, 900), "white")
                font = ImageFont.load_default(size=64)
                ImageDraw.Draw(picture).text((60, 80), f"{heading}\n\n{body}", "black", font)
                stream = io.BytesIO()
                picture.save(stream, "PNG")
                page.insert_image(pymupdf.Rect(36, 36, 576, 441), stream=stream.getvalue())
                continue
            page.insert_text((72, 90), heading, fontsize=28)
            page.insert_textbox(pymupdf.Rect(72, 120, 540, 400), body, fontsize=13)
            if figure_color:
                picture = Image.new("RGB", (480, 320), "white")
                ImageDraw.Draw(picture).rectangle((60, 40, 420, 280), fill=figure_color)
                stream = io.BytesIO()
                picture.save(stream, "PNG")
                page.insert_image(pymupdf.Rect(72, 420, 400, 640), stream=stream.getvalue())
        pdf.save(path, garbage=4, deflate=True, no_new_id=True)


def write_catalog(path: Path, digests: dict[str, str], base_url: str | None) -> None:
    """Catalog a binder for each source id in `digests`, with the sha256 it should have."""

    def entry(source_id: str, digest: str) -> dict:
        team, season = source_id.split("-")
        cad = {"platform": "onshape", "url": CAD_URL, "label": "Robot", "published_at": CREDIT_URL}
        return {
            "source_id": source_id,
            "team": team,
            "team_name": f"Robotics Club {team}",
            "season": int(season),
            "title": f"{season} Technical Binder",
            "published_at": CREDIT_URL,
            "pdf_url": f"{base_url}/{source_id}.pdf" if base_url else None,
            "sha256": digest,
            "cad": [cad] if season == "2018" else [],
        }

    path.write_text(json.dumps([entry(*item) for item in digests.items()]))


class FakeTokenVerifier:
    async def verify_token(self, token: str) -> AccessToken | None:
        if token != "oauth_test":
            return None
        return AccessToken(token=token, client_id="test", scopes=["openid"], subject="user_test")


@pytest.fixture(scope="module")
def env(tmp_path_factory: pytest.TempPathFactory):
    root = tmp_path_factory.mktemp("e2e")
    data_dir = root / "data"
    data_dir.mkdir()
    # 9999 and 5940 reach the data dir only through the catalog download. 2099 is a local, uncataloged PDF.
    published = root / "published"
    published.mkdir()
    write_binder(published / "9999-2025.pdf", BINDERS["9999-2025.pdf"])
    write_binder(published / "5940-2018.pdf", BINDERS["5940-2018.pdf"])
    write_binder(published / "8888-2025.pdf", BINDERS["2099-2024.pdf"])
    write_binder(data_dir / "2099-2024.pdf", BINDERS["2099-2024.pdf"])
    server = ThreadingHTTPServer(
        ("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory=str(published))
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    catalog_path = root / "binders.json"
    digests = {
        source_id: sha256((published / f"{source_id}.pdf").read_bytes()).hexdigest()
        for source_id in ("9999-2025", "5940-2018")
    }
    base_url = f"http://127.0.0.1:{server.server_port}"
    write_catalog(catalog_path, {"8888-2025": "0" * 64, **digests}, base_url)
    fetch_args = ["--data-dir", str(data_dir), "--catalog", str(catalog_path)]
    fetch_exit = fetch.main(fetch_args)
    server.shutdown()
    server.server_close()
    settings = Settings(
        DATA_DIR=data_dir,
        CATALOG_PATH=catalog_path,
        ARTIFACT_DIR=root / "artifacts",
        RAG_STATE_DIR=STATE_DIR,
        QDRANT_URL=str(root / "qdrant"),
        COLLECTION_ALIAS="test_pages",
        MCP_PUBLIC_BASE_URL="https://api.example.com",
        CLERK_OAUTH_ISSUER_URL="https://clerk.example.com",
    )
    client = QdrantClient(path=str(root / "qdrant"))
    retriever = Retriever(settings, client=client)
    first_collection = build_index(settings, client)
    app = create_app(settings, retriever=retriever, token_verifier=FakeTokenVerifier())
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(
        auth,
        "validate_mechbase_api_key",
        lambda value, settings=None: ApiKeyContext(
            api_key_id="key", organization_id="org", permissions=("search:read",)
        ),
    )
    yield {
        "settings": settings,
        "client": client,
        "retriever": retriever,
        "http": TestClient(app),
        "first_collection": first_collection,
        "fetch_args": fetch_args,
        "fetch_exit": fetch_exit,
    }
    monkeypatch.undo()
    client.close()


def search(env, query: str, **filters) -> dict:
    response = env["http"].post("/search", headers=HEADERS, json={"query": query, **filters})
    assert response.status_code == 200, response.text
    return response.json()


def test_catalog_download_keeps_only_verified_binders(env) -> None:
    data_dir: Path = env["settings"].data_dir
    assert env["fetch_exit"] == 1  # 8888 did not match its sha256
    assert sorted(path.name for path in data_dir.iterdir()) == [
        "2099-2024.pdf",
        "5940-2018.pdf",
        "9999-2025.pdf",
    ]


def test_binder_without_a_public_pdf_does_not_fail_the_download(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    catalog_path = tmp_path / "binders.json"
    write_catalog(catalog_path, {"7777-2025": "0" * 64}, base_url=None)
    assert fetch.main(["--data-dir", str(tmp_path / "data"), "--catalog", str(catalog_path)]) == 0
    assert "7777-2025: no public PDF URL" in capsys.readouterr().err


def test_cataloged_binder_returns_its_credit_url(env) -> None:
    response = env["http"].get("/sources", headers=HEADERS)
    urls = {source["source_id"]: source["source_url"] for source in response.json()["sources"]}
    assert urls == {
        "9999-2025": CREDIT_URL,
        "5940-2018": CREDIT_URL,
        "2099-2024": None,
    }
    assert search(env, "cascade elevator with Kraken motors")["results"][0]["source_url"] == (
        CREDIT_URL
    )


def test_ingestion_indexes_every_page_with_figures(env) -> None:
    response = env["http"].get("/sources", headers=HEADERS)
    sources = {source["source_id"]: source for source in response.json()["sources"]}
    assert sources["9999-2025"]["page_count"] == 4
    assert sources["2099-2024"]["page_count"] == 4
    assert sources["9999-2025"]["figure_count"] == 2
    assert sources["2099-2024"]["game"] == "Crescendo"
    assert env["retriever"].revision() == env["first_collection"]


def test_search_ranks_the_matching_page_first_and_serves_its_image(env) -> None:
    body = search(env, "cascade elevator with Kraken motors")
    top = body["results"][0]
    assert (top["source_id"], top["page"]) == ("9999-2025", 2)
    assert "elevator" in top["mechanism_types"]
    image = env["http"].get(top["artifact_url"])
    assert image.status_code == 200
    assert image.headers["content-type"] == "image/png"
    assert env["http"].get(top["linked_artifact_urls"][0]).status_code == 200
    manifest_url = top["artifact_url"].rsplit("/", 1)[0] + "/pages.json"
    assert env["http"].get(manifest_url).status_code == 404

    swerve = search(env, "MK4i swerve modules")["results"][0]
    assert (swerve["source_id"], swerve["page"]) == ("2099-2024", 2)


def test_off_domain_queries_abstain(env) -> None:
    body = search(env, "sourdough starter feeding schedule")
    assert body["results"] == []
    assert body["abstention_reason"]


def test_filters_are_exact(env) -> None:
    team = search(env, "elevator", team_numbers=["2099"])
    assert {result["team"] for result in team["results"]} <= {"2099"}
    climber = search(env, "robot mechanism", mechanism_types=["climber"], top_k=10)
    assert [(r["source_id"], r["page"]) for r in climber["results"]] == [("9999-2025", 4)]


def test_season_named_in_the_question_filters_and_reports_what_it_covers(env) -> None:
    body = search(env, "power cube intake 2018")
    assert {result["source_id"] for result in body["results"]} == {"5940-2018"}
    assert body["applied_filters"]["years"] == [2018]
    assert body["applied_filters"]["origins"] == {"years": "question"}
    coverage = body["coverage"]
    assert (coverage["binders"], coverage["robots"], coverage["robots_with_results"]) == (1, 1, 1)
    assert (coverage["teams"], coverage["years"]) == (["5940"], [2018])


def test_caller_can_replace_or_switch_off_a_filter_from_the_question(env) -> None:
    replaced = search(env, "note shooter for the 2018 game", years=[2024])
    assert {result["year"] for result in replaced["results"]} == {2024}
    assert replaced["applied_filters"]["origins"] == {"years": "caller"}

    wrong = search(env, "team 6328 elevator")
    assert wrong["results"] == []
    assert "filters_from_question" in wrong["abstention_reason"]
    undone = search(env, "team 6328 elevator", filters_from_question=False)
    assert undone["results"]
    assert undone["applied_filters"]["origins"] == {}


@pytest.mark.parametrize(
    ("query", "teams", "years"),
    [
        ("elevator with 1 Kraken", [], []),
        ("intakes in 2024 and 2025: motors", [], [2024, 2025]),
        ("intakes 2024/2025", [], [2024, 2025]),
        ("intakes since 2024", [], []),
        ("shooters from 2024 or later", [], []),
        ("2024+ shooters", [], []),
        ("intakes not from 2024", [], []),
        ("775 motor on an intake", [], []),
        ("2024 aluminum plate elevator", [], []),
        ("elevator plate in 2024-T3", [], []),
        ("2020 extrusion elevator frame", [], []),
        ("robot that weighs 118 pounds", [], []),
        ("5940's cube intake", ["5940"], []),
        ("compare 5940 and 9999 elevators", ["5940", "9999"], []),
        ("6328 elevator", ["6328"], []),
        ("9999-2025 climber", ["9999"], [2025]),
        ("Reefscape elevator", [], [2025]),
    ],
)
def test_only_clear_teams_and_seasons_become_filters(
    env, query: str, teams: list[str], years: list[int]
) -> None:
    applied = search(env, query)["applied_filters"]
    assert (applied["team_numbers"], applied["years"]) == (teams, years)


def test_unindexed_season_or_team_declines_with_what_is_indexed(env) -> None:
    season = search(env, "best climbers in 2019")
    assert season["results"] == []
    assert "2019" in season["abstention_reason"]
    assert "2018, 2024, 2025" in season["abstention_reason"]
    assert season["coverage"]["binders"] == 0

    team = search(env, "elevator", team_numbers=["118"])
    assert team["results"] == []
    assert "2099, 5940, 9999" in team["abstention_reason"]

    # Both are indexed, but not together.
    pair = search(env, "5940 elevator in 2025")
    assert pair["results"] == []
    assert "2018" in pair["abstention_reason"] and "9999" in pair["abstention_reason"]

    partial = search(env, "elevator", team_numbers=["118", "9999"])
    assert {result["team"] for result in partial["results"]} == {"9999"}
    assert partial["coverage"]["missing_teams"] == ["118"]
    assert any("118" in limit for limit in partial["evidence_limits"])


def test_results_carry_credit_cad_and_season_results(env) -> None:
    cataloged = search(env, "power cube claw and cube elevator", years=[2018])
    assert len(cataloged["results"]) == 2
    credit = cataloged["results"][0]["credit"]
    assert (credit["team_name"], credit["binder_title"]) == (
        "Robotics Club 5940",
        "2018 Technical Binder",
    )
    assert credit["release_url"] == CREDIT_URL
    assert credit["pdf_url"].endswith("/5940-2018.pdf")
    assert [cad["url"] for cad in credit["cad"]] == [CAD_URL]
    assert credit["note"] is None
    # Two pages of one robot, one result.
    [robot] = cataloged["season_results"]["robots"]
    assert (robot["team"], robot["season"], robot["data_source"]) == ("5940", 2018, "statbotics")
    assert robot["wins"] is not None and robot["source_url"].startswith("https://")

    local = search(env, "note shooter with hood", years=[2024])
    credit = local["results"][0]["credit"]
    assert (credit["team_name"], credit["release_url"], credit["cad"]) == (None, None, [])
    assert "unknown" in credit["note"]
    assert local["season_results"]["robots"] == []
    [gap] = local["season_results"]["notes"]
    assert (gap["season"], gap["teams_without_results"]) == (2024, ["2099"])


def test_question_about_winning_says_binders_cannot_answer_it(env) -> None:
    won = search(env, "which 2025 teams won championship with an elevator")
    assert "do not record" in won["unanswered"]
    assert any("never show that one mechanism" in limit for limit in won["evidence_limits"])
    assert search(env, "elevator gear ratio and motor count")["unanswered"] is None


def test_comparison_puts_each_named_robot_first(env) -> None:
    query = "compare motor and wheel choices on 2099 and 9999"
    ranked = env["retriever"].rank(
        SearchRequest(query=query, team_numbers=["2099", "9999"], top_k=10)
    )
    # The case being fixed: one robot has the best two pages.
    assert [item.page.team for item in ranked[:2]] == ["2099", "2099"]

    body = search(env, query)
    assert [result["team"] for result in body["results"][:2]] == ["2099", "9999"]
    assert body["results"][0]["id"] == ranked[0].page.id
    rest = [result["score"] for result in body["results"][2:]]
    assert rest == sorted(rest, reverse=True)

    newest = search(env, query, sort="newest")
    assert [result["year"] for result in newest["results"]][:2] == [2025, 2024]

    alone = [result["score"] for result in search(env, "team 2099 motors and gearboxes")["results"]]
    assert len(alone) > 1 and alone == sorted(alone, reverse=True)


def test_comparison_keeps_a_weak_page_for_each_robot_and_says_so(env) -> None:
    body = search(env, "compare the note shooters with a hood on 2099 and 5940")
    bands = {result["team"]: result["score_band"] for result in body["results"]}
    assert set(bands) == {"2099", "5940"}
    assert bands["5940"] == "weak" and bands["2099"] != "weak"
    assert any("5940" in limit and "weak" in limit for limit in body["evidence_limits"])

    both = search(env, "2099 vs 9999: which motors drive each mechanism")
    assert "weak" not in {result["score_band"] for result in both["results"]}
    assert not any("weak" in limit for limit in both["evidence_limits"])

    # Weak pages only accompany relevant ones.
    neither = search(env, "sourdough feeding schedules of teams 2099 and 9999")
    assert neither["results"] == [] and neither["abstention_reason"]

    page_id = both["results"][0]["id"]
    similar = env["http"].get(f"/similar?result_id={page_id}", headers=HEADERS).json()
    assert similar["results"]
    assert "weak" not in {result["score_band"] for result in similar["results"]}


@asynccontextmanager
async def mcp_session(env, **overrides) -> AsyncIterator[ClientSession]:
    """An initialized MCP client talking to the app over its real HTTP transport."""
    # An app's MCP session manager can only be started once.
    app = create_app(
        env["settings"].model_copy(update=overrides),
        retriever=env["retriever"],
        token_verifier=FakeTokenVerifier(),
    )
    async with (
        app.router.lifespan_context(app),
        httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=app),
            base_url="https://api.example.com",
            headers={"Authorization": "Bearer oauth_test"},
        ) as http_client,
        streamable_http_client(
            "https://api.example.com/mcp", http_client=http_client, terminate_on_close=False
        ) as streams,
        ClientSession(*streams) as session,
    ):
        await session.initialize()
        yield session


def test_mcp_search_inspect_render_fetch_and_browse(env) -> None:
    async def run() -> None:
        async with mcp_session(env) as session:
            tools = {tool.name for tool in (await session.list_tools()).tools}
            assert {
                "search",
                "inspect_candidates",
                "render_search_results",
                "browse_source",
            } <= tools

            searched = await session.call_tool("search", {"query": "beam break coral intake"})
            results = searched.structured_content["results"]
            assert (results[0]["source_id"], results[0]["page"]) == ("9999-2025", 3)
            result_id = results[0]["id"]

            inspected = await session.call_tool("inspect_candidates", {"ids": [result_id]})
            assert not inspected.is_error
            assets = inspected.structured_content["candidates"][0]["assets"]
            assert [asset["kind"] for asset in assets] == ["page", "figure"]
            assert any(block.type == "image" for block in inspected.content)

            rendered = await session.call_tool(
                "render_search_results",
                {"selections": [{"id": result_id, "asset_id": assets[1]["asset_id"]}]},
            )
            assert rendered.structured_content["results"][0]["asset_kind"] == "figure"

            stale = await session.call_tool("fetch", {"id": "9999-2025:0000000000000000:p1"})
            assert stale.is_error and "search again" in stale.content[0].text

            fetched = await session.call_tool("fetch", {"id": result_id, "adjacent_pages": 1})
            assert [page["page"] for page in fetched.structured_content["pages"]] == [2, 3, 4]

            browsed = await session.call_tool(
                "browse_source", {"source_id": "9999-2025", "section": "deep cage"}
            )
            assert [page["page"] for page in browsed.structured_content["pages"]] == [4]

    anyio.run(run)


def test_mcp_search_carries_the_specs_and_credits_each_binder_once(env) -> None:
    async def run() -> None:
        async with mcp_session(env) as session:

            async def call(query: str) -> dict:
                result = await session.call_tool("search", {"query": query})
                assert not result.is_error, result.content
                return result.structured_content

            late = await call("note indexer belts and reduction")
            assert (late["results"][0]["source_id"], late["results"][0]["page"]) == ("2099-2024", 3)
            assert "17:43" in late["results"][0]["text"]
            assert late["results"][0]["components_in_image"] == []

            scanned = await call("amp arm gearbox with cycloidal reduction")
            assert scanned["results"][0]["page"] == 4
            assert scanned["results"][0]["text"] == ""
            assert any("23:1" in part for part in scanned["results"][0]["components_in_image"])

            compared = await call("2099 vs 9999: which motors drive each mechanism")
            shown = {item["source_id"] for item in compared["results"]}
            assert set(compared["credits"]) == shown == {"2099-2024", "9999-2025"}
            assert len(compared["results"]) > len(shown)
            order = list(compared)
            assert order.index("evidence_limits") < order.index("results")
            assert order.index("results") < order.index("season_results")

    anyio.run(run)


def test_mcp_limits_paid_searches_per_user(env) -> None:
    """Every search that reaches the paid models counts, through any tool. Repeats are cached."""

    async def run(**limits) -> list[bool]:
        async with mcp_session(env, **limits) as session:

            async def refused(tool: str, **arguments) -> bool:
                result = await session.call_tool(tool, arguments)
                if result.is_error:
                    assert "try again in" in result.content[0].text.lower()
                return result.is_error

            return [
                await refused("search", query="cascade elevator"),
                await refused("search", query="ground intake"),
                await refused("search", query="cascade elevator"),
                await refused("search", query="deep cage climber"),
                await refused(
                    "get_team_context", team_number=9999, year=2025, mechanism_query="winch"
                ),
                await refused("list_sources"),
            ]

    expected = [False, False, False, True, True, False]
    assert anyio.run(lambda: run(rate_limit_max_requests=2)) == expected
    assert anyio.run(lambda: run(mcp_daily_searches=2)) == expected
    assert not any(anyio.run(lambda: run(rate_limit_max_requests=2, rate_limit_enabled=False)))


def test_mcp_grounds_results_like_rest(env) -> None:
    async def run() -> None:
        async with mcp_session(env) as session:

            async def call(tool: str, **arguments) -> dict:
                result = await session.call_tool(tool, arguments)
                assert not result.is_error, result.content
                return result.structured_content

            found = await call("search", query="power cube intake 2018")
            assert found["applied_filters"]["years"] == [2018]
            assert found["applied_filters"]["origins"] == {"years": "question"}
            assert {item["source_id"] for item in found["results"]} == {"5940-2018"}
            assert found["credits"]["5940-2018"]["release_url"] == CREDIT_URL
            assert found["credits"]["5940-2018"]["cad"][0]["url"] == CAD_URL
            assert [robot["team"] for robot in found["season_results"]["robots"]] == ["5940"]
            assert (found["coverage"]["binders"], found["coverage"]["teams"]) == (1, ["5940"])

            corrected = await call("search", query="note shooter for the 2018 game", years=[2024])
            assert {item["year"] for item in corrected["results"]} == {2024}
            assert corrected["applied_filters"]["origins"] == {"years": "caller"}
            assert "unknown" in corrected["credits"]["2099-2024"]["note"]
            assert corrected["season_results"]["robots"] == []
            assert corrected["season_results"]["notes"][0]["season"] == 2024

            declined = await call("search", query="best climbers in 2019")
            assert declined["results"] == []
            assert "2018, 2024, 2025" in declined["abstention_reason"]

            won = await call("search", query="which 2025 teams won championship with an elevator")
            assert "do not record" in won["unanswered"]
            assert won["season_results"]["notes"][0]["season"] == 2025

            result_id = found["results"][0]["id"]
            fetched = await call("fetch", id=result_id)
            assert fetched["credit"]["team_name"] == "Robotics Club 5940"
            inspected = await session.call_tool("inspect_candidates", {"ids": [result_id]})
            assert any(CREDIT_URL in getattr(block, "text", "") for block in inspected.content)
            asset_id = inspected.structured_content["candidates"][0]["assets"][0]["asset_id"]
            rendered = await call(
                "render_search_results", selections=[{"id": result_id, "asset_id": asset_id}]
            )
            assert rendered["results"][0]["credit"]["release_url"] == CREDIT_URL

            local = await call("get_team_context", team_number=5940, year=2018)
            assert local["performance_checked"] is True
            assert local["season_results"]["robots"][0]["wins"] is not None
            assert not any("record" in query for query in local["suggested_web_queries"])
            remote = await call("get_team_context", team_number=9999, year=2025)
            assert remote["performance_checked"] is False
            assert remote["season_results"]["notes"][0]["note"]
            assert any("record" in query for query in remote["suggested_web_queries"])

    anyio.run(run)


def test_reingesting_a_changed_binder_retires_old_ids(
    env, capsys: pytest.CaptureFixture[str]
) -> None:
    settings: Settings = env["settings"]
    old = search(env, "cascade elevator with Kraken motors")["results"][0]
    pages = list(BINDERS["9999-2025.pdf"])
    pages[1] = (
        "Elevator",
        pages[1][1].replace("two Kraken X60 motors", "two NEO Vortex motors"),
        "blue",
    )
    edited = settings.data_dir / "9999-2025.pdf"
    write_binder(edited, pages)
    before = edited.read_bytes()
    assert fetch.main(env["fetch_args"]) == 1
    assert "9999-2025: local file does not match the catalog sha256" in capsys.readouterr().err
    assert edited.read_bytes() == before

    second = build_index(settings, env["client"])
    third = build_index(settings, env["client"])
    collections = {item.name for item in env["client"].get_collections().collections}
    assert collections == {second, third}
    assert env["retriever"].revision() == third

    new = search(env, "elevator with NEO Vortex motors")["results"][0]
    assert (new["source_id"], new["page"]) == ("9999-2025", 2)
    assert new["id"] != old["id"]
    assert new["source_url"] is None
    assert "unknown" in new["credit"]["note"]
    assert env["retriever"].page(old["id"]) is None
    assert env["http"].get(f"/similar?result_id={old['id']}", headers=HEADERS).status_code == 404
    assert not (settings.artifact_dir / "9999-2025" / old["source_version"]).exists()
    assert env["http"].get(new["artifact_url"]).status_code == 200
