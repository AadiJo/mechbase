from functools import lru_cache
from pathlib import Path

from pydantic import AnyHttpUrl, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
        url_preserve_empty_path=True,
    )

    voyage_api_key: str | None = Field(default=None, alias="VOYAGE_API_KEY")
    # Qdrant server URL, or a local directory path / ":memory:" for embedded mode in tests.
    qdrant_url: str = Field(default="http://localhost:6333", alias="QDRANT_URL")
    qdrant_timeout_seconds: float = Field(default=10, gt=0, le=120, alias="QDRANT_TIMEOUT_SECONDS")
    # Readers always query this alias. Ingestion builds `<alias>_<timestamp>` and swaps it in.
    collection_alias: str = Field(default="frc_pages", alias="COLLECTION_ALIAS")
    data_dir: Path = Field(default=Path("data"), alias="DATA_DIR")
    # Credit, season, and download URL for each binder. See app/catalog/models.py.
    catalog_path: Path = Field(default=Path("catalog/binders.json"), alias="CATALOG_PATH")
    # Public, content-addressed page renders and figures served at ARTIFACT_URL_BASE.
    artifact_dir: Path = Field(default=Path("artifacts"), alias="ARTIFACT_DIR")
    artifact_url_base: str = Field(default="/images", alias="ARTIFACT_URL_BASE")
    # Private ingestion state: model-output caches and the ingestion lock.
    rag_state_dir: Path = Field(default=Path("rag_state"), alias="RAG_STATE_DIR")

    # Read only by `python -m app.results.snapshot`. The API server never calls The Blue Alliance.
    tba_api_key: str | None = Field(default=None, alias="TBA_API_KEY")

    text_model: str = Field(default="voyage-4", alias="TEXT_MODEL")
    multimodal_model: str = Field(default="voyage-multimodal-3.5", alias="MULTIMODAL_MODEL")
    rerank_model: str = Field(default="rerank-2.5", alias="RERANK_MODEL")
    describe_model: str = Field(default="claude-opus-5-5", alias="DESCRIBE_MODEL")
    # When set, read precomputed descriptions only. Never fill gaps with paid requests.
    page_descriptions_path: Path | None = Field(default=None, alias="PAGE_DESCRIPTIONS_PATH")
    embedding_dim: int = Field(default=1024, alias="EMBEDDING_DIM")
    render_dpi: int = Field(default=144, alias="RENDER_DPI")
    ocr_min_chars_per_page: int = Field(default=200, alias="OCR_MIN_CHARS_PER_PAGE")
    max_embed_image_side: int = Field(default=1400, alias="MAX_EMBED_IMAGE_SIDE")

    # Pages fused from the dense, sparse, and image lists before reranking.
    rerank_candidates: int = Field(default=40, ge=1, le=200, alias="RERANK_CANDIDATES")
    # Rerank relevance below this abstains. Tuned with `python -m app.rag.eval`.
    search_min_score: float = Field(default=0.5, ge=0.0, le=1.0, alias="SEARCH_MIN_SCORE")

    required_api_key_permission: str = Field(
        default="search:read", alias="REQUIRED_API_KEY_PERMISSION"
    )
    convex_http_url: str | None = Field(default=None, alias="CONVEX_HTTP_URL")
    convex_recording_secret: str | None = Field(default=None, alias="CONVEX_RECORDING_SECRET")
    rate_limit_enabled: bool = Field(default=True, alias="RATE_LIMIT_ENABLED")
    rate_limit_max_requests: int = Field(default=20, alias="RATE_LIMIT_MAX_REQUESTS")
    rate_limit_window_seconds: int = Field(default=60, alias="RATE_LIMIT_WINDOW_SECONDS")
    # New searches one MCP user can run per day, on top of the shorter window above. See
    # app/mcp/limits.py.
    mcp_daily_searches: int = Field(default=300, ge=1, alias="MCP_DAILY_SEARCHES")
    mcp_public_base_url: AnyHttpUrl = Field(
        default="https://api-frcrag-v2.johari-dev.com",
        alias="MCP_PUBLIC_BASE_URL",
    )
    mcp_search_top_k: int = Field(default=10, ge=1, le=20, alias="MCP_SEARCH_TOP_K")
    mcp_oauth_scopes: str = Field(default="openid", alias="MCP_OAUTH_SCOPES")
    # Refuse tokens that name no resource. Turn on once Clerk's "Include Audience" setting is on and
    # connected clients have signed in again. Tokens for another resource are always refused.
    mcp_require_token_audience: bool = Field(default=False, alias="MCP_REQUIRE_TOKEN_AUDIENCE")
    mcp_allowed_origins: str = Field(
        default="https://chatgpt.com,https://claude.ai",
        alias="MCP_ALLOWED_ORIGINS",
    )
    clerk_oauth_issuer_url: AnyHttpUrl = Field(
        default="https://clerk.mechbase.johari-dev.com",
        alias="CLERK_OAUTH_ISSUER_URL",
    )
    clerk_secret_key: str | None = Field(default=None, alias="CLERK_SECRET_KEY")

    @property
    def mcp_endpoint_url(self) -> str:
        return f"{str(self.mcp_public_base_url).rstrip('/')}/mcp"

    @property
    def mcp_required_scopes(self) -> list[str]:
        return self.mcp_oauth_scopes.split()

    @property
    def mcp_cors_origins(self) -> list[str]:
        return [origin.strip() for origin in self.mcp_allowed_origins.split(",") if origin.strip()]

    def artifact_url(self, relative_path: str) -> str:
        """Public URL for a path stored relative to ARTIFACT_DIR."""
        return f"{self.artifact_url_base.rstrip('/')}/{relative_path}"


@lru_cache
def get_settings() -> Settings:
    return Settings()
