from __future__ import annotations

import base64
import re
import unicodedata
from typing import Annotated
from urllib.parse import urlparse

from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.auth.provider import TokenVerifier
from mcp.server.auth.settings import AuthSettings
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import Annotations, CallToolResult, ImageContent, TextContent, ToolAnnotations
from pydantic import Field
from starlette.middleware.cors import CORSMiddleware
from starlette.types import ASGIApp

from app.mcp.auth import clerk_token_verifier
from app.mcp.cache import TTLCache
from app.mcp.contexts import (
    GameContextOutput,
    GameTopic,
    TeamContextOutput,
    game_context,
    team_context,
)
from app.mcp.images import (
    CandidateAssetSource,
    PreviewImage,
    candidate_asset_sources,
    load_preview_url,
)
from app.mcp.limits import SearchLimiter
from app.mcp.results import (
    MAX_NORMALIZED_SECTION_LENGTH,
    BrowseCursor,
    BrowseSourceOutput,
    FetchOutput,
    InspectOutput,
    RenderOutput,
    RenderSelection,
    SearchOutput,
    SimilarOutput,
    SourceOutput,
    browse_source_output,
    credit_line,
    fetch_output,
    render_item,
    search_output,
    similar_output,
    source_output,
    visual_asset,
    visual_candidate,
)
from app.mcp.widget import SELECTED_RESULTS_WIDGET_HTML, SELECTED_RESULTS_WIDGET_URI
from app.rag.config import Settings
from app.rag.models import (
    MechanismType,
    PageView,
    SearchRequest,
    SearchResponse,
    SearchSort,
    SimilarPagesResponse,
    SourceIdFilter,
    SourceSummary,
)
from app.rag.retrieval import Retriever

READ_ONLY = ToolAnnotations(
    readOnlyHint=True,
    destructiveHint=False,
    idempotentHint=True,
    openWorldHint=False,
)
MODEL_ONLY = Annotations(audience=["assistant"], priority=1.0)
TeamNumber = Annotated[int, Field(ge=1, le=99999)]
SeasonYear = Annotated[int, Field(ge=1992, le=2100)]
SourceId = SourceIdFilter
ResultId = Annotated[str, Field(min_length=1, max_length=256)]
BROWSE_SECTION_SCAN_PAGES = 50
BROWSE_MAX_PAGES = 10
MAX_INSPECTED_FIGURES = 4
MAX_INSPECTION_IMAGES = 12
MAX_INSPECTION_ENCODED_BYTES = 8 * 1024 * 1024
PreviewAsset = tuple[CandidateAssetSource, PreviewImage]


def create_mcp_server(
    settings: Settings,
    *,
    retriever: Retriever | None = None,
    token_verifier: TokenVerifier | None = None,
) -> MCPServer:
    retrieval = retriever or Retriever(settings)
    verifier = token_verifier or clerk_token_verifier(settings)
    server = MCPServer(
        name="mechbase",
        title="Mechbase FRC Mechanism Search",
        description="Search and retrieve mechanism details from FRC technical binders.",
        instructions=(
            "Mechbase searches technical binders that FRC teams published. "
            "Credit: whenever you describe or show a design, name the team and link "
            "credit.release_url, and offer credit.cad links when there are any. search and "
            "find_similar list credit once per binder in credits, by source_id. If credit.note "
            "says the source is unknown, say that instead of guessing a link. "
            "Limits: read unanswered, abstention_reason, and evidence_limits before the results, "
            "and pass on the ones that affect the answer. Binders do not show who won. Season "
            "results describe the whole robot and drive team, so never offer them as proof that a "
            "mechanism works. When coverage is a few binders, say how many instead of calling "
            "anything the best of a season. If a search declines, tell the user what is indexed "
            "and do not fill the gap from memory. "
            "Filters: applied_filters.origins marks filters read from the question. Correct a "
            "wrong one by passing the right value or filters_from_question=false. "
            "Images: for every non-empty search, find_similar, or get_team_context "
            "mechanism_search result, complete the visual selection flow before answering, even "
            "when the user does not explicitly ask for images. Call "
            "inspect_candidates with promising result ids and judge the actual page images plus "
            "page text against the request. Never present inspection images directly or use them "
            "as final answer images. If at least one image is relevant, call "
            "render_search_results with the inspected result and asset ids. If none "
            "are relevant, do not call the render tool and say that no useful image was found. "
            "Use fetch only when complete page text is needed. Use browse_source for multi-page "
            "evidence from the same binder; find_similar can return pages from other binders. Use "
            "get_game_context to ground season terminology. Use get_team_context for one team's "
            "binders and season record. All tools are read-only."
        ),
        version="2.0.0",
        auth=AuthSettings(
            issuer_url=settings.clerk_oauth_issuer_url,
            required_scopes=settings.mcp_required_scopes,
            resource_server_url=settings.mcp_endpoint_url,
            # The verifier always refuses a token issued for another resource. This also refuses
            # tokens that name no resource, which Clerk issues until its audience setting is on.
            validate_token_resource=settings.mcp_require_token_audience,
        ),
        token_verifier=verifier,
    )
    public_base_url = str(settings.mcp_public_base_url)
    limiter = SearchLimiter(settings)
    search_cache: TTLCache[str, SearchResponse] = TTLCache(ttl_seconds=15 * 60)
    similar_cache: TTLCache[str, SimilarPagesResponse | None] = TTLCache(ttl_seconds=60 * 60)
    source_cache: TTLCache[str, list[SourceSummary]] = TTLCache(ttl_seconds=5 * 60)
    parsed_public_url = urlparse(public_base_url)
    public_origin = f"{parsed_public_url.scheme}://{parsed_public_url.netloc}"

    def cached_search(request: SearchRequest) -> SearchResponse:
        key = f"{retrieval.revision()}:{request.model_dump_json()}"

        def paid_search() -> SearchResponse:
            token = get_access_token()
            limiter.charge((token.subject or token.client_id) if token else "anonymous")
            return retrieval.search(request)

        return search_cache.get_or_compute(key, paid_search)

    def cached_sources(
        team_numbers: list[str], years: list[int], source_ids: list[str]
    ) -> list[SourceSummary]:
        key = repr((retrieval.revision(), team_numbers, years, source_ids))
        return source_cache.get_or_compute(
            key,
            lambda: retrieval.list_sources(
                team_numbers=team_numbers, years=years, source_ids=source_ids
            ),
        )

    def views(page_ids: list[str]) -> dict[str, PageView]:
        return {
            page_id: retrieval.view(page)
            for page_id, page in retrieval.pages(list(dict.fromkeys(page_ids))).items()
        }

    @server.resource(
        SELECTED_RESULTS_WIDGET_URI,
        name="mechbase-selected-results",
        title="Selected Mechbase image results",
        description="Horizontal rail of FRC binder pages selected by the model.",
        mime_type="text/html;profile=mcp-app",
        meta={
            "ui": {
                "prefersBorder": False,
                "domain": public_origin,
                "csp": {
                    "connectDomains": [],
                    "resourceDomains": [public_origin],
                },
            },
            "openai/widgetDescription": (
                "Shows only the FRC binder pages selected after visual inspection."
            ),
            "openai/widgetPrefersBorder": False,
            "openai/widgetDomain": public_origin,
            "openai/widgetCSP": {
                "connect_domains": [],
                "resource_domains": [public_origin],
                "redirect_domains": [public_origin],
            },
        },
    )
    def selected_results_widget() -> str:
        return SELECTED_RESULTS_WIDGET_HTML

    @server.tool(
        title="Search FRC mechanisms",
        description=(
            "Search FRC technical binders for mechanism designs. Each result is one binder page "
            "with a summary of what it shows and the page's own text. credits has the team that "
            "published each binder and the CAD they shared. A search that names several teams, "
            "seasons, or binders returns the best page of each one first, and evidence_limits "
            "says when one of them only has a weak match. components_in_image was read from an "
            "image, so check it with inspect_candidates before quoting a number. Use team_numbers, years, and source_ids whenever the user "
            "names exact teams, seasons, or binders. Teams and seasons left out are read from the "
            "query when it clearly names them; applied_filters.origins shows which. "
            "mechanism_types is an exact filter on pages tagged with that mechanism; leave it "
            "empty for broad or cross-cutting questions. A search for a team or season that is "
            "not indexed returns nothing and says what is. Binders do not show who won, and "
            "neither results nor their order rank design quality. season_results gives each "
            "robot's season record or EPA where known: it describes the whole robot and drive "
            "team and never proves that a mechanism works. Always follow a non-empty search "
            "with inspect_candidates on the most promising ids before answering. After visual "
            "review, display relevant pages only through render_search_results."
        ),
        annotations=READ_ONLY,
        structured_output=True,
    )
    def search(
        query: Annotated[str, Field(max_length=500)],
        team_numbers: Annotated[list[TeamNumber], Field(max_length=20)] | None = None,
        years: Annotated[list[SeasonYear], Field(max_length=20)] | None = None,
        source_ids: Annotated[list[SourceId], Field(max_length=20)] | None = None,
        mechanism_types: Annotated[list[MechanismType], Field(max_length=8)] | None = None,
        sort: SearchSort = "relevance",
        top_k: Annotated[int | None, Field(ge=1, le=20)] = None,
        filters_from_question: Annotated[
            bool,
            Field(description="False ignores teams and seasons named in the query text."),
        ] = True,
    ) -> SearchOutput:
        request = SearchRequest(
            query=query.strip(),
            top_k=top_k or settings.mcp_search_top_k,
            team_numbers=[str(team) for team in team_numbers or []],
            years=years or [],
            source_ids=source_ids or [],
            mechanism_types=mechanism_types or [],
            sort=sort,
            filters_from_question=filters_from_question,
        )
        return search_output(cached_search(request), public_base_url)

    @server.tool(
        title="Inspect FRC mechanism candidate images",
        description=(
            "Inspect actual binder page images, up to four extracted figures per page, and page "
            "text for result ids returned by search or find_similar. Stable asset ids identify "
            "both page and figure assets for render_search_results. Compare every candidate "
            "against the user's request and discard irrelevant images. Always follow visual "
            "review with render_search_results when at least one image is relevant. Never use "
            "inspection images as final answer images, cite them, or describe them as shown to "
            "the user. They are model-only inputs. When truncated_ids is non-empty, inspect "
            "those ids again in smaller batches before deciding relevance. Render nothing when "
            "none are useful."
        ),
        annotations=READ_ONLY,
        meta={
            "openai/toolInvocation/invoking": "Reviewing candidate pages",
            "openai/toolInvocation/invoked": "Candidate pages reviewed",
        },
    )
    def inspect_candidates(
        ids: Annotated[list[ResultId], Field(min_length=1, max_length=6)],
        include_assets: bool = True,
    ) -> CallToolResult:
        unique_ids = list(dict.fromkeys(ids))
        found = views(unique_ids)
        missing_ids = [result_id for result_id in unique_ids if result_id not in found]
        if not found:
            raise ToolError("None of the supplied result ids could be found.")

        loaded: dict[str, list[PreviewAsset]] = {
            result_id: _load_assets(view, settings, include_assets=include_assets)
            for result_id, view in found.items()
        }
        if len(loaded) == 1:
            result_id, assets = next(iter(loaded.items()))
            loaded[result_id] = _shrink_to_budget(assets, settings)
        selected, truncated_ids = _select_within_budget(loaded)

        content = [
            TextContent(
                type="text",
                text=(
                    "These candidate images are model-only evaluation inputs for visual review, "
                    "not answer images. Never show or cite them directly. Use each labeled page "
                    "image and its extracted text together. If any are relevant, you must call "
                    "render_search_results with only those result and asset ids before answering."
                ),
                annotations=MODEL_ONLY,
            )
        ]
        if truncated_ids:
            content.append(
                TextContent(
                    type="text",
                    text=(
                        "The call-wide image budget omitted one or more previews for candidate "
                        f"ids: {', '.join(truncated_ids)}. Re-run inspect_candidates with these "
                        "ids in smaller batches before deciding whether their images are relevant."
                    ),
                    annotations=MODEL_ONLY,
                )
            )
        candidates = []
        for result_id, view in found.items():
            assets = selected[result_id]
            candidate = visual_candidate(
                view,
                public_base_url,
                assets=[
                    visual_asset(source, preview, public_base_url) for source, preview in assets
                ],
            )
            candidates.append(candidate)
            if candidate.has_image:
                availability = "yes"
            elif result_id in truncated_ids:
                availability = "deferred by call budget"
            else:
                availability = "no"
            content.append(
                TextContent(
                    type="text",
                    text=(
                        f"Candidate id: {candidate.id}\n"
                        f"Title: {candidate.title}\n"
                        f"Credit: {credit_line(candidate.credit)}\n"
                        f"Image available: {availability}\n"
                        f"Summary: {candidate.summary or '[none]'}\n"
                        f"Extracted page text:\n{candidate.text or '[No page text available]'}"
                    ),
                    annotations=MODEL_ONLY,
                )
            )
            for source, preview in assets:
                content.append(
                    TextContent(
                        type="text",
                        text=(
                            f"Candidate id: {candidate.id}\n"
                            f"Asset id: {source.asset_id}\n"
                            f"Asset kind: {source.kind}\n"
                            f"Original dimensions: {preview.width}x{preview.height}\n"
                            "Use this asset only if it visually helps answer the request."
                        ),
                        annotations=MODEL_ONLY,
                    )
                )
                content.append(
                    ImageContent(
                        type="image",
                        data=base64.b64encode(preview.data).decode("ascii"),
                        mimeType=preview.mime_type,
                        annotations=MODEL_ONLY,
                    )
                )
        output = InspectOutput(
            candidates=candidates, missing_ids=missing_ids, truncated_ids=truncated_ids
        )
        return CallToolResult(content=content, structuredContent=output.model_dump(mode="json"))

    @server.tool(
        title="Fetch an FRC mechanism result",
        description=(
            "Retrieve the complete page text, summary, source metadata, and citable image URLs "
            "for an id returned by search or find_similar. Use this only when full page detail is "
            "needed. Fetch does not replace inspect_candidates and must not be used to choose or "
            "display answer images."
        ),
        annotations=READ_ONLY,
        structured_output=True,
    )
    def fetch(
        id: ResultId,
        adjacent_pages: Annotated[int, Field(ge=0, le=1)] = 0,
    ) -> FetchOutput:
        page = retrieval.page(id)
        if page is None:
            raise ToolError(f"No result found for id {id!r}; search again for current ids.")
        neighbors = (
            [
                neighbor
                for neighbor in retrieval.source_pages(
                    page.source_id, page.page - adjacent_pages, page.page + adjacent_pages
                )
                if neighbor.page != page.page and neighbor.source_version == page.source_version
            ]
            if adjacent_pages
            else []
        )
        return fetch_output(
            retrieval.view(page), [retrieval.view(item) for item in neighbors], public_base_url
        )

    @server.tool(
        title="Find similar mechanism pages",
        description=(
            "Find mechanism pages similar to a result returned by search. Use team_numbers, "
            "years, and source_ids when the user constrains the comparison. Similarity means "
            "related design evidence, not newer, better, or more successful. Always inspect "
            "promising returned ids before answering, then display only visually relevant pages."
        ),
        annotations=READ_ONLY,
        structured_output=True,
    )
    def find_similar(
        id: ResultId,
        team_numbers: Annotated[list[TeamNumber], Field(max_length=20)] | None = None,
        years: Annotated[list[SeasonYear], Field(max_length=20)] | None = None,
        source_ids: Annotated[list[SourceId], Field(max_length=20)] | None = None,
        top_k: Annotated[int, Field(ge=1, le=20)] = 10,
    ) -> SimilarOutput:
        filters = {
            "team_numbers": [str(team) for team in dict.fromkeys(team_numbers or [])],
            "years": list(dict.fromkeys(years or [])),
            "source_ids": list(dict.fromkeys(source_ids or [])),
        }
        response = similar_cache.get_or_compute(
            f"{retrieval.revision()}:{id}:{top_k}:{filters}",
            lambda: retrieval.similar(id, top_k, **filters),
        )
        if response is None:
            raise ToolError(f"No result found for id {id!r}; search again for current ids.")
        return similar_output(response, public_base_url)

    @server.tool(
        title="Display selected FRC mechanism pages",
        description=(
            "Display only visually relevant binder pages or extracted figures in an inline image "
            "rail. Always call inspect_candidates first, then pass the inspected asset_id for "
            "every page or figure. Selections made before a binder was re-indexed are rejected."
        ),
        annotations=READ_ONLY,
        meta={
            "ui": {"resourceUri": SELECTED_RESULTS_WIDGET_URI},
            "openai/outputTemplate": SELECTED_RESULTS_WIDGET_URI,
            "openai/toolInvocation/invoking": "Preparing selected pages",
            "openai/toolInvocation/invoked": "Selected pages ready",
        },
        structured_output=True,
    )
    def render_search_results(
        selections: Annotated[list[RenderSelection], Field(min_length=1, max_length=8)],
    ) -> RenderOutput:
        requested = list(dict.fromkeys((item.id, item.asset_id) for item in selections))
        found = views([result_id for result_id, _asset_id in requested])
        missing_ids = [result_id for result_id, _ in requested if result_id not in found]
        if missing_ids:
            missing = ", ".join(repr(result_id) for result_id in dict.fromkeys(missing_ids))
            raise ToolError(f"No result found for id(s): {missing}.")
        items = []
        missing_assets = []
        for result_id, asset_id in requested:
            view = found[result_id]
            asset = next(
                (
                    source
                    for source in candidate_asset_sources(view, include_assets=True)
                    if source.asset_id == asset_id
                ),
                None,
            )
            if asset is None or load_preview_url(asset.image_url, settings) is None:
                missing_assets.append(f"{asset_id!r} for {result_id!r}")
                continue
            items.append(render_item(view, asset, public_base_url))
        if missing_assets:
            raise ToolError(
                f"No inspected asset found for selection(s): {', '.join(missing_assets)}."
            )
        return RenderOutput(results=items)

    @server.tool(
        title="List indexed FRC binders",
        description=(
            "List indexed technical binders with their page and figure counts. Use exact team, "
            "year, or source-id filters to check whether Mechbase covers a request "
            "before substituting results from another team or season. source_query performs a "
            "case-insensitive filename and source-id substring match without an embedding call."
        ),
        annotations=READ_ONLY,
        structured_output=True,
    )
    def list_sources(
        team_numbers: Annotated[list[TeamNumber], Field(max_length=50)] | None = None,
        years: Annotated[list[SeasonYear], Field(max_length=35)] | None = None,
        source_ids: Annotated[list[SourceId], Field(max_length=50)] | None = None,
        source_query: Annotated[str | None, Field(min_length=1, max_length=160)] = None,
        limit: Annotated[int, Field(ge=1, le=100)] = 50,
    ) -> SourceOutput:
        sources = cached_sources(
            [str(value) for value in dict.fromkeys(team_numbers or [])],
            list(dict.fromkeys(years or [])),
            list(dict.fromkeys(source_ids or [])),
        )
        needle = source_query.strip().casefold() if source_query else None
        if needle:
            sources = [
                source
                for source in sources
                if needle in source.source_id.casefold() or needle in source.source_pdf.casefold()
            ]
        return source_output(sources[:limit], public_base_url, total_matching_sources=len(sources))

    @server.tool(
        title="Browse an indexed FRC binder",
        description=(
            "Navigate one exact binder by page range or section without leaving that source. "
            "Use this for subsystem connections and designs that span several pages. Returned "
            "result ids can be passed to fetch, inspect_candidates, or render_search_results. "
            "When next_cursor is present, repeat the same section request with that complete "
            "cursor object to continue the bounded scan."
        ),
        annotations=READ_ONLY,
        structured_output=True,
    )
    def browse_source(
        source_id: SourceId,
        start_page: Annotated[int | None, Field(ge=1)] = None,
        end_page: Annotated[int | None, Field(ge=1)] = None,
        section: Annotated[
            str | None,
            Field(
                min_length=1,
                max_length=160,
                description="Case-insensitive section heading, page title, or page-text phrase.",
            ),
        ] = None,
        cursor: BrowseCursor | None = None,
        include_previews: bool = True,
    ) -> BrowseSourceOutput:
        if (start_page is None) != (end_page is None):
            raise ToolError("Provide both start_page and end_page, or neither.")
        has_range = start_page is not None and end_page is not None
        if has_range:
            if end_page < start_page:
                raise ToolError("end_page must be greater than or equal to start_page.")
            if end_page - start_page + 1 > BROWSE_MAX_PAGES:
                raise ToolError("browse_source can return at most 10 pages per call.")
            if cursor is not None:
                raise ToolError("cursor cannot be combined with an explicit page range.")
        needle = _normalize(section) if section else None
        if section is not None and not needle:
            raise ToolError("section must contain at least one letter or number.")
        if needle is not None and len(needle) > MAX_NORMALIZED_SECTION_LENGTH:
            raise ToolError(
                "section expands beyond the normalized query limit; use a shorter phrase."
            )
        if cursor is not None and cursor.source_id != source_id:
            raise ToolError("The browse cursor belongs to a different source.")
        if cursor is not None and cursor.section != needle:
            raise ToolError(
                "The browse cursor belongs to a different section query; repeat the original "
                "section or restart browse_source without a cursor."
            )

        source = next(iter(cached_sources([], [], [source_id])), None)
        if source is None:
            raise ToolError(f"No indexed source found for source_id {source_id!r}.")
        if cursor is not None and cursor.source_version != source.source_version:
            raise ToolError(
                "The binder was re-indexed after this browse cursor was issued; restart "
                "browse_source without a cursor."
            )

        if has_range:
            first, last = start_page, end_page
        else:
            first = cursor.page if cursor is not None else 1
            scan = BROWSE_SECTION_SCAN_PAGES if needle else BROWSE_MAX_PAGES
            last = min(first + scan - 1, source.page_count)
        pages = [
            page
            for page in retrieval.source_pages(source_id, first, last)
            if page.source_version == source.source_version
        ]
        loaded = {page.page for page in pages}
        missing_pages = [number for number in range(first, last + 1) if number not in loaded]
        page_views = [retrieval.view(page) for page in pages]
        matches = [
            view
            for view in page_views
            if needle is None
            or needle in _normalize("\n".join((view.section or "", view.title or "", view.text)))
        ]
        shown = matches[:BROWSE_MAX_PAGES]
        next_cursor = None
        if not has_range:
            resume_after = shown[-1].page if len(matches) > len(shown) else last
            if resume_after < source.page_count:
                next_cursor = BrowseCursor(
                    page=resume_after + 1,
                    source_id=source_id,
                    section=needle,
                    source_version=source.source_version,
                )
        return browse_source_output(
            source,
            shown,
            public_base_url,
            include_previews=include_previews,
            missing_pages=sorted(set(missing_pages)),
            scanned_pages=len(pages),
            next_cursor=next_cursor,
        )

    @server.tool(
        title="Get reviewed FRC game context",
        description=(
            "Get reviewed, structured season terminology and mechanism-relevant game context "
            "with citations to the official FIRST manual. Use this before interpreting historical "
            "binder language or comparing mechanisms across games. Official summaries and "
            "engineering interpretations are labeled separately. Request only the topics needed. "
            "This summary is not a substitute for the official manual and explicitly reports "
            "unsupported seasons or missing topics."
        ),
        annotations=READ_ONLY,
        structured_output=True,
    )
    def get_game_context(
        year: SeasonYear,
        topics: Annotated[list[GameTopic] | None, Field(max_length=7)] = None,
    ) -> GameContextOutput:
        return game_context(year, list(dict.fromkeys(topics or [])))

    @server.tool(
        title="Get exact FRC team context",
        description=(
            "Resolve exact indexed binder coverage for one FRC team and optional season, with the "
            "team's season results from local data: win-loss record, EPA, and awards where the "
            "source has them. When a mechanism query is supplied, search only that team's matching "
            "indexed sources. Results describe the whole robot and drive team; do not infer that a "
            "mechanism caused them, and do not infer performance from binder content. "
            "season_results.notes explains a season without results. Browse and cite "
            "live_research_targets only for what performance_fields_requiring_live_research "
            "lists, such as match results. When mechanism_search "
            "returns results, call inspect_candidates. Render only inspected assets that are "
            "relevant to the request; if none are useful, do not call render_search_results."
        ),
        annotations=READ_ONLY,
        structured_output=True,
    )
    def get_team_context(
        team_number: TeamNumber,
        year: SeasonYear | None = None,
        mechanism_query: Annotated[str | None, Field(min_length=1, max_length=500)] = None,
        top_k: Annotated[int, Field(ge=1, le=20)] = 8,
    ) -> TeamContextOutput:
        team = str(team_number)
        years = [year] if year is not None else []
        query = mechanism_query.strip() if mechanism_query is not None else None
        if mechanism_query is not None and not query:
            raise ToolError("mechanism_query must contain non-whitespace text.")

        sources = cached_sources([team], years, [])
        mechanism_search = None
        if query is not None:
            request = SearchRequest(query=query, top_k=top_k, team_numbers=[team], years=years)
            mechanism_search = search_output(cached_search(request), public_base_url)
        return team_context(
            team_number, year, source_output(sources, public_base_url), mechanism_search
        )

    return server


def _normalize(value: str) -> str:
    """Case-fold and keep only letters and digits, so "Swerve-Drive" matches "swerve drive"."""
    folded = unicodedata.normalize("NFKC", value).casefold()
    return " ".join(re.sub(r"[^\w]+", " ", folded).split())


def _load_assets(view: PageView, settings: Settings, *, include_assets: bool) -> list[PreviewAsset]:
    """The page image first, then up to MAX_INSPECTED_FIGURES figures that load."""
    assets: list[PreviewAsset] = []
    figures = 0
    for source in candidate_asset_sources(view, include_assets=include_assets):
        if source.kind == "figure" and figures == MAX_INSPECTED_FIGURES:
            break
        preview = load_preview_url(source.image_url, settings)
        if preview is None:
            continue
        if source.kind == "figure":
            figures += 1
        assets.append((source, preview))
    return assets


def _encoded_size(assets: list[PreviewAsset]) -> int:
    return sum(4 * ((len(preview.data) + 2) // 3) for _source, preview in assets)


def _shrink_to_budget(assets: list[PreviewAsset], settings: Settings) -> list[PreviewAsset]:
    """For a single candidate, downscale previews until they fit the byte budget."""
    for max_side in (1000, 800, 640, 480, 320):
        if _encoded_size(assets) <= MAX_INSPECTION_ENCODED_BYTES:
            break
        assets = [
            (source, preview)
            for source, _old in assets
            if (preview := load_preview_url(source.image_url, settings, max_side=max_side))
        ]
    return assets


def _select_within_budget(
    loaded: dict[str, list[PreviewAsset]],
) -> tuple[dict[str, list[PreviewAsset]], list[str]]:
    """Pick previews under the call-wide image and byte limits.

    Every candidate's page image goes first, then figures round-robin so one candidate cannot
    use the whole budget. Returns the picks and the ids that lost assets to the budget.
    """
    selected: dict[str, list[PreviewAsset]] = {result_id: [] for result_id in loaded}
    used_bytes = 0

    def take(result_id: str, asset: PreviewAsset) -> None:
        nonlocal used_bytes
        size = _encoded_size([asset])
        if (
            sum(map(len, selected.values())) < MAX_INSPECTION_IMAGES
            and used_bytes + size <= MAX_INSPECTION_ENCODED_BYTES
        ):
            selected[result_id].append(asset)
            used_bytes += size

    for result_id, assets in loaded.items():
        first = next((asset for asset in assets if asset[0].kind == "page"), None) or next(
            iter(assets), None
        )
        if first is not None:
            take(result_id, first)
    for index in range(MAX_INSPECTED_FIGURES):
        for result_id, assets in loaded.items():
            figures = [asset for asset in assets if asset[0].kind == "figure"]
            if index < len(figures) and figures[index] not in selected[result_id]:
                take(result_id, figures[index])
    truncated = [
        result_id for result_id, assets in loaded.items() if len(selected[result_id]) < len(assets)
    ]
    return selected, truncated


def create_mcp_http_app(server: MCPServer, settings: Settings) -> ASGIApp:
    public_url = urlparse(settings.mcp_endpoint_url)
    public_host = public_url.netloc
    public_origin = f"{public_url.scheme}://{public_host}"
    allowed_hosts = [
        public_host,
        f"{public_url.hostname}:*",
        "127.0.0.1:*",
        "localhost:*",
        "testserver",
    ]
    allowed_origins = list(dict.fromkeys([public_origin, *settings.mcp_cors_origins]))
    mcp_app = server.streamable_http_app(
        streamable_http_path="/mcp",
        stateless_http=True,
        json_response=True,
        transport_security=TransportSecuritySettings(
            allowed_hosts=allowed_hosts,
            allowed_origins=allowed_origins,
        ),
    )
    return CORSMiddleware(
        mcp_app,
        allow_origins=allowed_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=[
            "Accept",
            "Authorization",
            "Content-Type",
            "Last-Event-ID",
            "Mcp-Protocol-Version",
            "Mcp-Session-Id",
        ],
        expose_headers=["Mcp-Session-Id", "WWW-Authenticate"],
    )
