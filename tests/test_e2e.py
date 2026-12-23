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
- MCP: search -> inspect -> render does not round-trip ids and asset ids, fetch misses
  neighbors, browse cannot find a section
- re-ingestion: ids from a replaced binder still resolve, renders of stale assets succeed,
  collections or artifacts older than the previous build are not pruned
"""

import io
import json
import os
import threading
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
from PIL import Image, ImageDraw
from qdrant_client import QdrantClient

from app.api import auth
from app.api.auth import ApiKeyContext
from app.api.main import create_app
from app.catalog import fetch
from app.rag.config import Settings
from app.rag.ingest import build_index
from app.rag.retrieval import Retriever

pytestmark = pytest.mark.skipif(
    not os.environ.get("VOYAGE_API_KEY")
    or not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")),
    reason="needs VOYAGE_API_KEY and Anthropic credentials",
)
STATE_DIR = Path(__file__).resolve().parents[1] / ".pytest_cache" / "mechbase-rag-state"
HEADERS = {"Authorization": "Bearer sk_test"}
CREDIT_URL = "https://www.chiefdelphi.com/t/team-9999-technical-binder/999999"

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
    ],
}


def write_binder(path: Path, pages: list[tuple[str, str, str | None]]) -> None:
    with pymupdf.open() as pdf:
        for heading, body, figure_color in pages:
            page = pdf.new_page()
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
    """Catalog a 2025 binder for each team in `digests`, with the sha256 it should have."""

    def entry(team: str, digest: str) -> dict:
        return {
            "source_id": f"{team}-2025",
            "team": team,
            "team_name": f"Team {team}",
            "season": 2025,
            "title": "2025 Technical Binder",
            "published_at": CREDIT_URL,
            "pdf_url": f"{base_url}/{team}-2025.pdf" if base_url else None,
            "sha256": digest,
        }

    path.write_text(json.dumps([entry(team, digest) for team, digest in digests.items()]))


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
    # 9999 reaches the data dir only through the catalog download. 2099 is a local, uncataloged PDF.
    published = root / "published"
    published.mkdir()
    write_binder(published / "9999-2025.pdf", BINDERS["9999-2025.pdf"])
    write_binder(published / "8888-2025.pdf", BINDERS["2099-2024.pdf"])
    write_binder(data_dir / "2099-2024.pdf", BINDERS["2099-2024.pdf"])
    server = ThreadingHTTPServer(
        ("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory=str(published))
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    catalog_path = root / "binders.json"
    digest = sha256((published / "9999-2025.pdf").read_bytes()).hexdigest()
    base_url = f"http://127.0.0.1:{server.server_port}"
    write_catalog(catalog_path, {"8888": "0" * 64, "9999": digest}, base_url)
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
        "app": app,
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
    assert sorted(path.name for path in data_dir.iterdir()) == ["2099-2024.pdf", "9999-2025.pdf"]


def test_binder_without_a_public_pdf_does_not_fail_the_download(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    catalog_path = tmp_path / "binders.json"
    write_catalog(catalog_path, {"7777": "0" * 64}, base_url=None)
    assert fetch.main(["--data-dir", str(tmp_path / "data"), "--catalog", str(catalog_path)]) == 0
    assert "7777-2025: no public PDF URL" in capsys.readouterr().err


def test_cataloged_binder_returns_its_credit_url(env) -> None:
    response = env["http"].get("/sources", headers=HEADERS)
    urls = {source["source_id"]: source["source_url"] for source in response.json()["sources"]}
    assert urls == {"9999-2025": CREDIT_URL, "2099-2024": None}
    assert search(env, "cascade elevator with Kraken motors")["results"][0]["source_url"] == (
        CREDIT_URL
    )


def test_ingestion_indexes_every_page_with_figures(env) -> None:
    response = env["http"].get("/sources", headers=HEADERS)
    sources = {source["source_id"]: source for source in response.json()["sources"]}
    assert sources["9999-2025"]["page_count"] == 4
    assert sources["2099-2024"]["page_count"] == 2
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


def test_mcp_search_inspect_render_fetch_and_browse(env) -> None:
    async def run() -> None:
        app = env["app"]
        transport = httpx2.ASGITransport(app=app)
        async with (
            app.router.lifespan_context(app),
            httpx2.AsyncClient(
                transport=transport,
                base_url="https://api.example.com",
                headers={"Authorization": "Bearer oauth_test"},
            ) as http_client,
            streamable_http_client(
                "https://api.example.com/mcp", http_client=http_client, terminate_on_close=False
            ) as streams,
            ClientSession(*streams) as session,
        ):
            await session.initialize()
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

            fetched = await session.call_tool("fetch", {"id": result_id, "adjacent_pages": 1})
            assert [page["page"] for page in fetched.structured_content["pages"]] == [2, 3, 4]

            browsed = await session.call_tool(
                "browse_source", {"source_id": "9999-2025", "section": "deep cage"}
            )
            assert [page["page"] for page in browsed.structured_content["pages"]] == [4]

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
    assert env["retriever"].page(old["id"]) is None
    assert env["http"].get(f"/similar?result_id={old['id']}", headers=HEADERS).status_code == 404
    assert not (settings.artifact_dir / "9999-2025" / old["source_version"]).exists()
    assert env["http"].get(new["artifact_url"]).status_code == 200
