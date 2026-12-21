import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.staticfiles import StaticFiles
from mcp.server.auth.provider import TokenVerifier
from starlette.responses import PlainTextResponse, RedirectResponse

from app.api.auth import ApiKeyContext, record_usage, require_api_key
from app.mcp.server import create_mcp_http_app, create_mcp_server
from app.rag.config import Settings, get_settings
from app.rag.models import (
    PageTextResponse,
    PageView,
    SearchRequest,
    SearchResponse,
    SimilarPagesResponse,
    SourceListResponse,
)
from app.rag.retrieval import Retriever
from app.rag.voyage import MissingVoyageApiKey


IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")


class ArtifactStaticFiles(StaticFiles):
    """Serves page renders and figures without auth. Anything else in ARTIFACT_DIR, such as the
    extraction manifests that hold page text, stays private."""

    async def get_response(self, path: str, scope):
        hidden = any(part.startswith(".") for part in path.split("/"))
        if hidden or not path.lower().endswith(IMAGE_SUFFIXES):
            return PlainTextResponse("Not Found", status_code=404)
        return await super().get_response(path, scope)


def create_app(
    settings: Settings,
    *,
    retriever: Retriever | None = None,
    token_verifier: TokenVerifier | None = None,
) -> FastAPI:
    """REST API, page images, and the MCP server, all reading one retriever."""
    retrieval = retriever or Retriever(settings)
    mcp_server = create_mcp_server(settings, retriever=retrieval, token_verifier=token_verifier)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        async with mcp_server.session_manager.run():
            yield

    app = FastAPI(title="FRC Mechanism RAG", version="0.2.0", lifespan=lifespan)
    app.state.retriever = retrieval
    app.mount(
        settings.artifact_url_base,
        ArtifactStaticFiles(directory=settings.artifact_dir, check_dir=False),
        name="images",
    )

    @app.middleware("http")
    async def usage_recording_middleware(request: Request, call_next):
        started_at = time.perf_counter()
        response = await call_next(request)
        api_key_context = getattr(request.state, "api_key_context", None)
        if isinstance(api_key_context, ApiKeyContext):
            record_usage(
                context=api_key_context,
                request=request,
                status_code=response.status_code,
                started_at=started_at,
            )
        return response

    @app.get("/health")
    def health() -> dict:
        return {"ok": True, "collection": settings.collection_alias}

    @app.get("/auth/validate")
    def validate_api_key(api_key: ApiKeyContext = Depends(require_api_key)) -> dict:
        return {
            "valid": True,
            "apiKeyId": api_key.api_key_id,
            "workspaceId": api_key.organization_id,
            "permissions": list(api_key.permissions),
        }

    @app.post("/search", response_model=SearchResponse)
    def search(
        request: SearchRequest,
        _api_key: ApiKeyContext = Depends(require_api_key),
    ) -> SearchResponse:
        try:
            return app.state.retriever.search(request)
        except MissingVoyageApiKey as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get("/sources", response_model=SourceListResponse)
    def list_sources(
        team: list[str] = Query(default_factory=list),
        year: list[int] = Query(default_factory=list),
        source_id: list[str] = Query(default_factory=list),
        _api_key: ApiKeyContext = Depends(require_api_key),
    ) -> SourceListResponse:
        return SourceListResponse(
            sources=retrieval.list_sources(team_numbers=team, years=year, source_ids=source_id)
        )

    @app.get("/similar", response_model=SimilarPagesResponse)
    def similar(
        result_id: str,
        top_k: int = Query(default=10, ge=1, le=20),
        _api_key: ApiKeyContext = Depends(require_api_key),
    ) -> SimilarPagesResponse:
        response = retrieval.similar(result_id, top_k)
        if response is None:
            raise HTTPException(status_code=404, detail="Similar page seed not found.")
        return response

    @app.get("/pages/{source_pdf}/{page}", response_model=PageView)
    def page_context(
        source_pdf: str,
        page: int,
        _api_key: ApiKeyContext = Depends(require_api_key),
    ) -> PageView:
        found = retrieval.page_by_number(source_pdf, page)
        if found is None:
            raise HTTPException(status_code=404, detail="Page not found.")
        return retrieval.view(found)

    @app.get("/pages/{source_pdf}/{page}/text", response_model=PageTextResponse)
    def page_text(
        source_pdf: str,
        page: int,
        _api_key: ApiKeyContext = Depends(require_api_key),
    ) -> PageTextResponse:
        found = retrieval.page_by_number(source_pdf, page)
        if found is None or not found.text.strip():
            raise HTTPException(status_code=404, detail="Page text not found.")
        return PageTextResponse(source_pdf=source_pdf, page=page, text=found.text)

    @app.get("/.well-known/oauth-authorization-server", include_in_schema=False)
    def legacy_oauth_metadata() -> RedirectResponse:
        """Support clients that still discover OAuth metadata from the resource origin."""
        issuer = str(settings.clerk_oauth_issuer_url).rstrip("/")
        return RedirectResponse(
            f"{issuer}/.well-known/oauth-authorization-server",
            headers={"Access-Control-Allow-Origin": "*"},
        )

    # This catch-all mount must remain last so the REST and artifact routes win.
    app.mount("/", create_mcp_http_app(mcp_server, settings), name="mcp")
    return app


app = create_app(get_settings())
