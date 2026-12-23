"""End to end: build a real index from generated binders, then use the REST API and MCP tools.

Uses real Voyage and Claude calls, so it needs VOYAGE_API_KEY and Anthropic credentials and is
skipped without them. Model outputs are cached in .pytest_cache/mechbase-rag-state, so reruns
are nearly free.

Failure modes covered:
- ingestion: wrong page count, figures not extracted, alias not created
- search: the matching page is not ranked first, an off-domain query is not abstained,
  team / mechanism filters leak other pages, image URLs do not serve, the unauthenticated
  image route serves page text
- MCP: search -> inspect -> render does not round-trip ids and asset ids, fetch misses
  neighbors, browse cannot find a section
- re-ingestion: ids from a replaced binder still resolve, renders of stale assets succeed,
  collections or artifacts older than the previous build are not pruned
- design eval: a fact is credited from another binder, another page, a longer number that contains
  it, or text past the token budget; a record that spans pages counts as an exact citation; an
  empty answer is not an abstention; a wrong-season hit goes unnoticed; the verdict cannot go
  both ways
- design records, grouping: a mechanism on two pages becomes two records, a page with two
  mechanisms feeds only one, prototype details are mixed into the final design
- design records, evidence: a spec survives although its quote is not on the page, is on another
  page, is part of a longer number, or does not contain the value; a label read from an image is
  dropped although it is right, kept although a digit is wrong, or passed off as page text; an
  unsupported number stays in the prose; drops are not counted
- design search: a match on a figure alone does not return its record, an unindexed season or
  team returns other robots instead of abstaining, one robot fills the results with one mechanism
- design index: building it disturbs page search, or page re-ingestion deletes figures it uses
"""

import io
import json
import os
import shutil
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
from app.designs.eval import (
    Answer,
    Fact,
    Question,
    Scorer,
    decide,
    page_system,
    record_hit,
)
from app.designs.ingest import build_design_index
from app.designs.models import Credit, DesignRecord, Evidence, Spec
from app.designs.search import DesignRetriever, DesignSearchRequest
from app.rag.config import Settings
from app.rag.ingest import build_index
from app.rag.qdrant import FIGURE_VECTOR
from app.rag.retrieval import Retriever

pytestmark = pytest.mark.skipif(
    not os.environ.get("VOYAGE_API_KEY")
    or not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")),
    reason="needs VOYAGE_API_KEY and Anthropic credentials",
)
STATE_DIR = Path(__file__).resolve().parents[1] / ".pytest_cache" / "mechbase-rag-state"
HEADERS = {"Authorization": "Bearer sk_test"}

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
            if figure_color == "winch":
                page.insert_image(pymupdf.Rect(72, 420, 522, 720), stream=draw_winch())
            elif figure_color:
                picture = Image.new("RGB", (480, 320), "white")
                ImageDraw.Draw(picture).rectangle((60, 40, 420, 280), fill=figure_color)
                stream = io.BytesIO()
                picture.save(stream, "PNG")
                page.insert_image(pymupdf.Rect(72, 420, 400, 640), stream=stream.getvalue())
        pdf.save(path, garbage=4, deflate=True, no_new_id=True)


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
    for name, pages in BINDERS.items():
        write_binder(data_dir / name, pages)
    settings = Settings(
        DATA_DIR=data_dir,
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
    }
    monkeypatch.undo()
    client.close()


def search(env, query: str, **filters) -> dict:
    response = env["http"].post("/search", headers=HEADERS, json={"query": query, **filters})
    assert response.status_code == 200, response.text
    return response.json()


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


def elevator_record(ratio: str, source_id: str = "9999-2025") -> DesignRecord:
    return DesignRecord(
        id=f"{source_id}:0:elevator:1",
        source_id=source_id,
        source_version="0",
        team="9999",
        season=2025,
        game="Reefscape",
        mechanism="elevator",
        name="Cascade elevator",
        summary="Two-stage cascade elevator.",
        how_it_works="Two Kraken X60 motors drive belts that rig both stages.",
        game_pieces=["coral"],
        specs=[
            Spec(
                name="Gear ratio",
                value=ratio,
                unit=None,
                evidence=Evidence(
                    page=2,
                    quote=f"through a {ratio} MAXPlanetary gearbox",
                    verified_by="text_layer",
                ),
            )
        ],
        components=["MAXPlanetary gearbox"],
        materials=["carbon fiber tube"],
        lessons=[],
        pages=[2, 3],
        figures=[],
        cad=[],
        credit=Credit(
            team="9999", team_name="Test", title="Binder", published_at=None, pdf_url=None
        ),
    )


def test_design_eval_scores_both_systems_and_can_decide_either_way(env) -> None:
    settings: Settings = env["settings"]
    ratio = Fact(
        source_id="9999-2025", pages=[2], fact="5:1 reduction", check="text", match=[["5:1"]]
    )
    stages = Fact(
        source_id="9999-2025", pages=[2], fact="The elevator has two stages", check="meaning"
    )
    elevator = Question(
        id="elevator",
        type="spec",
        question="gear ratio of the cascade elevator",
        teams=["9999"],
        seasons=[2025],
        facts=[ratio, stages],
    )
    bread = Question(id="bread", type="unanswerable", question="sourdough starter feeding schedule")
    scorer = Scorer(settings)
    pages = page_system(settings, env["retriever"], sources=["9999-2025", "2099-2024"])

    from_pages = [scorer.score(question, pages(question, False)) for question in (elevator, bread)]
    assert [row.score for row in from_pages] == [1, 1]
    assert [fact.citation for fact in from_pages[0].facts] == [1, 1]

    def answer(*records: DesignRecord) -> Answer:
        return Answer(hits=[record_hit(record) for record in records])

    good = scorer.score(elevator, answer(elevator_record("5:1")))
    assert good.score == 1
    # The spec cites page 2 alone. The prose cites the record's two pages, so half credit.
    assert [fact.citation for fact in good.facts] == [1, 0.5]
    assert not scorer.score(elevator, answer(elevator_record("15:1"))).facts[0].found
    other_binder = scorer.score(elevator, answer(elevator_record("5:1", "2099-2024")))
    assert not any(fact.found for fact in other_binder.facts)
    assert (
        Scorer(settings, budgets=(10,)).score(elevator, answer(elevator_record("5:1"))).score == 0
    )
    stale = elevator_record("5:1").model_copy(update={"season": 2024})
    assert scorer.score(elevator, answer(stale)).wrong_context == 1
    no_abstention = scorer.score(bread, answer(elevator_record("5:1")))
    assert no_abstention.score == 0

    bad = [scorer.score(elevator, answer(elevator_record("15:1", "2099-2024"))), no_abstention]
    assert decide(pages=bad, records=from_pages)["verdict"] == "records"
    assert decide(pages=from_pages, records=bad)["verdict"] == "pages"


def test_reingesting_a_changed_binder_retires_old_ids(env) -> None:
    settings: Settings = env["settings"]
    old = search(env, "cascade elevator with Kraken motors")["results"][0]
    pages = list(BINDERS["9999-2025.pdf"])
    pages[1] = (
        "Elevator",
        pages[1][1].replace("two Kraken X60 motors", "two NEO Vortex motors"),
        "blue",
    )
    write_binder(settings.data_dir / "9999-2025.pdf", pages)

    second = build_index(settings, env["client"])
    third = build_index(settings, env["client"])
    collections = {item.name for item in env["client"].get_collections().collections}
    assert collections == {second, third}
    assert env["retriever"].revision() == third

    new = search(env, "elevator with NEO Vortex motors")["results"][0]
    assert (new["source_id"], new["page"]) == ("9999-2025", 2)
    assert new["id"] != old["id"]
    assert env["retriever"].page(old["id"]) is None
    assert env["http"].get(f"/similar?result_id={old['id']}", headers=HEADERS).status_code == 404
    assert not (settings.artifact_dir / "9999-2025" / old["source_version"]).exists()
    assert env["http"].get(new["artifact_url"]).status_code == 200


DESIGN_BINDERS = {
    # A low team number, and two different climbing mechanisms on one robot.
    "1-2024.pdf": [
        (
            "Climber Hooks",
            (
                "Two spring loaded hooks on the climber grab the chain and lift our own robot. One "
                "NEO motor drives the hook winch through a 48:1 gearbox."
            ),
            None,
        ),
        (
            "Partner Lift Forks",
            (
                "A separate buddy climb mechanism. Two carbon fiber forks fold down so a partner "
                "robot can drive onto them and be lifted. A pneumatic cylinder deploys the forks."
            ),
            None,
        ),
    ],
    "9998-2025.pdf": [
        (
            "Elevator",
            (
                "Two-stage cascade elevator driven by two Kraken X60 motors through a 15:1 "
                "gearbox. HTD 5mm belts rig both stages. The stages are 2x1 aluminum tube."
            ),
            None,
        ),
        (
            "Elevator Testing",
            (
                "The elevator travels 54 inches in 0.6 seconds. Belts slipped at our first event, "
                "so we doubled the belt clamps. Our week one prototype elevator was a single "
                "stage lifted by surgical tubing. We dropped it because it sagged under load."
            ),
            None,
        ),
        (
            "Intake and Climber",
            (
                "Ground intake: 3 inch compliant wheels on hex shafts pull coral over the bumper. "
                "One NEO Vortex drives the rollers.\n\n"
                "Climber: a winch spools Dyneema rope to lift the robot on the deep cage. A "
                "ratchet holds the robot after the match ends."
            ),
            None,
        ),
        ("Climber Winch", "The winch gearbox bolts to the frame.", "winch"),
    ],
    "2098-2024.pdf": [
        (
            "Shooter",
            (
                "Dual flywheel shooter for notes. Two Falcon 500 motors spin 4 inch stealth "
                "wheels at 5000 RPM to score in the speaker."
            ),
            "red",
        ),
    ],
}


def draw_winch() -> bytes:
    """A figure whose star and gear ratio exist only in the image, never in the text layer."""
    picture = Image.new("RGB", (900, 600), "white")
    draw = ImageDraw.Draw(picture)
    draw.rectangle((80, 120, 520, 480), fill="gray", outline="black", width=6)
    draw.ellipse((180, 180, 420, 420), fill="silver", outline="black", width=6)
    points = [(700, 60), (735, 160), (840, 160), (755, 225), (790, 330)]
    points += [(700, 265), (610, 330), (645, 225), (560, 160), (665, 160)]
    draw.polygon(points, fill="yellow", outline="black")
    draw.text((560, 420), "WINCH 45:1", fill="black", font=ImageFont.load_default(size=52))
    stream = io.BytesIO()
    picture.save(stream, "PNG")
    return stream.getvalue()


@pytest.fixture(scope="module")
def designs(tmp_path_factory: pytest.TempPathFactory):
    root = tmp_path_factory.mktemp("designs")
    data_dir = root / "data"
    data_dir.mkdir()
    for name, pages in DESIGN_BINDERS.items():
        write_binder(data_dir / name, pages)
    settings = Settings(
        DATA_DIR=data_dir,
        ARTIFACT_DIR=root / "artifacts",
        RAG_STATE_DIR=STATE_DIR,
        QDRANT_URL=str(root / "qdrant"),
        COLLECTION_ALIAS="test_pages",
        DESIGN_COLLECTION_ALIAS="test_designs",
    )
    client = QdrantClient(path=str(root / "qdrant"))
    build_index(settings, client)
    build_design_index(settings, client=client)
    yield {
        "settings": settings,
        "client": client,
        "retriever": DesignRetriever(settings, client=client),
        "root": root,
    }
    client.close()


def saved_records(settings: Settings, source_id: str) -> tuple[list[DesignRecord], list[dict]]:
    """The JSON a person can open after a run: every record, and everything that was dropped."""
    report = json.loads((settings.rag_state_dir / "records" / f"{source_id}.json").read_text())
    return [DesignRecord.model_validate(item) for item in report["records"]], report["dropped"]


def one(records: list[DesignRecord], mechanism: str) -> DesignRecord:
    matching = [record for record in records if record.mechanism == mechanism]
    assert len(matching) == 1, [record.id for record in records]
    return matching[0]


def test_binder_pages_become_one_record_per_mechanism(designs) -> None:
    records, _ = saved_records(designs["settings"], "9998-2025")
    elevator = one(records, "elevator")
    assert elevator.pages == [1, 2]
    assert {spec.evidence.page for spec in elevator.specs} == {1, 2}
    assert {"15:1", "54"} <= {spec.value for spec in elevator.specs}
    assert elevator.lessons
    assert elevator.credit.team == "9998"
    # The page with two mechanisms feeds both records.
    assert one(records, "intake").pages == [3]
    climber = one(records, "climber")
    assert climber.pages == [3, 4]
    assert not any("vortex" in part.lower() for part in climber.components)
    # The prototype stays with the elevator but out of its final design.
    assert [prototype.pages for prototype in elevator.prototypes] == [[2]]
    final = " ".join([elevator.summary, elevator.how_it_works, *elevator.components]).lower()
    assert "surgical" not in final


def test_image_labels_are_checked_by_ocr_and_marked(designs) -> None:
    records, _ = saved_records(designs["settings"], "9998-2025")
    ratio = next(spec for spec in one(records, "climber").specs if spec.value == "45:1")
    assert (ratio.evidence.page, ratio.evidence.verified_by) == (4, "ocr")
    assert {spec.evidence.verified_by for spec in one(records, "elevator").specs} == {"text_layer"}


def test_specs_without_real_evidence_are_dropped(designs, tmp_path) -> None:
    """Replays the build with invented specs added to the cached model output."""
    settings: Settings = designs["settings"].model_copy(update={"rag_state_dir": tmp_path})
    for namespace in ("describe", "embeddings", "ocr", "design-plan", "design-record"):
        shutil.copytree(STATE_DIR / "cache" / namespace, tmp_path / "cache" / namespace)

    def spec(name: str, value: str, unit: str | None, page: int, quote: str) -> dict:
        return {"name": name, "value": value, "unit": unit, "page": page, "quote": quote}

    invented = {
        "Two-stage": [
            spec("not in binder", "80", "pounds", 1, "The carriage lifts 80 pounds"),
            spec("wrong page", "54", "inches", 1, "The elevator travels 54 inches"),
            spec("part of a number", "5:1", None, 1, "5:1 gearbox"),
            spec("value not in quote", "9:1", None, 1, "through a 15:1 gearbox"),
            spec("unit not in quote", "54", "mm", 2, "The elevator travels 54 inches"),
        ],
        "45:1": [spec("misread label", "46:1", None, 4, "WINCH 46:1")],
    }
    tampered = set()
    for path in (tmp_path / "cache" / "design-record").rglob("*.json"):
        output = json.loads(path.read_text())
        for marker, specs in invented.items():
            if any(marker in item["quote"] for item in output["specs"]):
                output["specs"] += specs
                output["summary"] += " It weighs 987 pounds."
                tampered.add(marker)
        path.write_text(json.dumps(output))
    assert tampered == set(invented)

    client = QdrantClient(":memory:")
    build_design_index(settings, client=client)
    records, dropped = saved_records(settings, "9998-2025")
    names = {spec.name for record in records for spec in record.specs}
    bad = {item["name"] for specs in invented.values() for item in specs}
    assert not names & bad
    assert bad <= {item["text"] for item in dropped}
    assert "987" not in json.dumps([record.model_dump(mode="json") for record in records])
    assert {"15:1", "45:1"} <= {spec.value for record in records for spec in record.specs}


def test_figure_only_match_returns_the_parent_record(designs) -> None:
    query = "yellow five-pointed star"
    retriever: DesignRetriever = designs["retriever"]
    nearest = retriever.client.query_points(
        "test_designs",
        query=[retriever.voyage.embed_image_query(query)],
        using=FIGURE_VECTOR,
        limit=1,
    ).points[0]
    parent = DesignRecord.model_validate(nearest.payload)
    assert parent.mechanism == "climber"
    assert "star" not in parent.document().lower()
    hits = retriever.search(DesignSearchRequest(query=query)).hits
    assert [hit.record.id for hit in hits[:1]] == [parent.id]


def test_design_search_filters_by_query_and_abstains(designs) -> None:
    retriever: DesignRetriever = designs["retriever"]
    found = retriever.search(DesignSearchRequest(query="how did 9998 build their elevator?"))
    assert [(hit.record.team, hit.record.mechanism) for hit in found.hits] == [("9998", "elevator")]
    assert retriever.get(found.hits[0].record.id) == found.hits[0].record
    assert found.coverage.designs == 1

    for query, missing in (
        ("best elevator from the 2019 season", "2019"),
        ("team 6328 elevator", "6328"),
    ):
        response = retriever.search(DesignSearchRequest(query=query))
        assert response.hits == []
        assert missing in response.abstention_reason
    off_domain = retriever.search(DesignSearchRequest(query="sourdough starter schedule"))
    assert off_domain.hits == [] and off_domain.abstention_reason

    # A count is not a team, even when that team is indexed. Naming the team still works.
    counted = retriever.search(DesignSearchRequest(query="elevator driven by 1 Kraken X60"))
    assert "9998" in {hit.record.team for hit in counted.hits}
    named = retriever.search(DesignSearchRequest(query="team 1 climber"))
    assert {hit.record.team for hit in named.hits} == {"1"}

    # A robot's second design is returned, but only after every other robot's best one.
    lifts = retriever.search(DesignSearchRequest(query="climber that lifts the robot", top_k=20))
    keys = [(hit.record.team, hit.record.season, hit.record.mechanism) for hit in lifts.hits]
    assert keys.count(("1", 2024, "climber")) == 2
    assert set(keys[: len(set(keys))]) == set(keys)
    coverage = retriever.coverage([], [], [])
    assert (coverage.robots, coverage.teams, coverage.seasons) == (
        3,
        ["1", "2098", "9998"],
        [2024, 2025],
    )


def test_page_and_design_indexes_do_not_disturb_each_other(designs) -> None:
    settings: Settings = designs["settings"]
    client: QdrantClient = designs["client"]
    record = designs["retriever"].search(DesignSearchRequest(query="climber winch")).hits[0].record
    write_binder(settings.data_dir / "9998-2025.pdf", DESIGN_BINDERS["9998-2025.pdf"][:3])
    for _ in range(3):
        build_index(settings, client)
    assert designs["retriever"].get(record.id) == record
    for figure in record.figures:
        assert (settings.artifact_dir / figure.path).is_file()
    assert len(Retriever(settings, client=client).source_pages("9998-2025")) == 3
