"""Structured outputs for the MCP tools, built from retrieval models plus absolute URLs."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from app.mcp.images import CandidateAssetSource, PreviewImage
from app.rag.models import (
    Grounding,
    MechanismType,
    PageView,
    ScoreBand,
    SearchResponse,
    SearchResult,
    SeasonResults,
    SimilarPagesResponse,
    SourceCredit,
    SourceSummary,
)

# Holds the whole text of 97% of mechanism pages.
MAX_RESULT_TEXT = 2000
SIMILARITY_LIMIT = "Similarity means related design evidence, not quality or performance."


CREDITS = "Who published each returned binder and where, by source_id."


class EvidenceClassification(BaseModel):
    direct_source_text: bool
    visible_image: bool
    missing: list[str] = Field(default_factory=list)


class SearchItem(BaseModel):
    """One page. Fields that repeat for every page of a binder belong in `credits` instead."""

    id: str
    title: str
    url: str
    source_id: str
    team: str | None = None
    year: int | None = None
    page: int
    section: str | None = None
    mechanism_types: list[MechanismType] = Field(default_factory=list)
    summary: str = ""
    text: str = Field(default="", description="The page's own text.")
    components_in_image: list[str] = Field(
        default_factory=list,
        description=PageView.model_fields["components_in_image"].description,
    )
    score_band: ScoreBand


class SearchOutput(Grounding):
    results: list[SearchItem]
    credits: dict[str, SourceCredit] = Field(description=CREDITS)
    season_results: SeasonResults


class FetchedPage(BaseModel):
    page: int
    text: str
    url: str
    page_image_url: str
    figure_urls: list[str] = Field(default_factory=list)
    evidence: EvidenceClassification


class FetchOutput(BaseModel):
    id: str
    title: str
    summary: str = ""
    text: str
    url: str
    metadata: dict[str, str | int | list[str] | None]
    credit: SourceCredit
    pages: list[FetchedPage] = Field(default_factory=list)


class SimilarItem(SearchItem):
    similarity_reason: str


class SimilarOutput(Grounding):
    seed: dict[str, str | int | None]
    results: list[SimilarItem]
    credits: dict[str, SourceCredit] = Field(description=CREDITS)
    season_results: SeasonResults


class BrowsePage(BaseModel):
    result_id: str
    page: int
    section: str | None = None
    title: str | None = None
    snippet: str = ""
    url: str
    image_url: str | None = None


MAX_NORMALIZED_SECTION_LENGTH = 512


class BrowseCursor(BaseModel):
    page: int = Field(ge=1)
    source_id: str = Field(min_length=1, max_length=160)
    section: str | None = Field(default=None, max_length=MAX_NORMALIZED_SECTION_LENGTH)
    source_version: str = Field(min_length=1, max_length=64)


class BrowseSourceOutput(BaseModel):
    source_id: str
    source_version: str
    source_pdf: str
    team: str | None = None
    year: int | None = None
    credit: SourceCredit
    pages: list[BrowsePage]
    missing_pages: list[int] = Field(default_factory=list)
    scanned_pages: int = 0
    next_cursor: BrowseCursor | None = None
    truncated: bool = False


class SourceItem(BaseModel):
    source_id: str
    source_version: str
    source_pdf: str
    team: str | None = None
    year: int | None = None
    game: str | None = None
    page_count: int
    figure_count: int
    sample_image_urls: list[str] = Field(default_factory=list)
    indexed_at: str
    source_url: str | None = None
    credit: SourceCredit


class SourceOutput(BaseModel):
    sources: list[SourceItem]
    coverage_found: bool
    total_matching_sources: int
    truncated: bool


class VisualAsset(BaseModel):
    asset_id: str
    kind: Literal["page", "figure"]
    image_url: str
    mime_type: str
    width: int
    height: int
    preview_mime_type: str
    preview_width: int
    preview_height: int


class VisualCandidate(BaseModel):
    id: str
    title: str
    summary: str = ""
    text: str
    url: str
    image_url: str | None = None
    source_pdf: str
    team: str | None = None
    year: int | None = None
    page: int
    has_image: bool
    credit: SourceCredit
    assets: list[VisualAsset] = Field(default_factory=list)


class InspectOutput(BaseModel):
    candidates: list[VisualCandidate]
    missing_ids: list[str] = Field(default_factory=list)
    truncated_ids: list[str] = Field(default_factory=list)


class RenderSelection(BaseModel):
    id: str = Field(min_length=1, max_length=200)
    asset_id: str = Field(min_length=1, max_length=100)


class RenderItem(BaseModel):
    id: str
    asset_id: str
    asset_kind: Literal["page", "figure"]
    title: str
    url: str
    image_url: str
    source_pdf: str
    team: str | None = None
    year: int | None = None
    page: int
    credit: SourceCredit


class RenderOutput(BaseModel):
    results: list[RenderItem]


def search_item(result: SearchResult, public_base_url: str) -> SearchItem:
    return SearchItem(
        id=result.id,
        title=result_title(result),
        url=absolute_url(public_base_url, result.page_image_url),
        source_id=result.source_id,
        team=result.team,
        year=result.year,
        page=result.page,
        section=result.section,
        mechanism_types=result.mechanism_types,
        summary=result.summary or "",
        text=_truncate(result.text.strip(), MAX_RESULT_TEXT),
        components_in_image=result.components_in_image,
        score_band=result.score_band,
    )


def search_output(response: SearchResponse, public_base_url: str) -> SearchOutput:
    return SearchOutput(
        **_grounding(response),
        results=[search_item(result, public_base_url) for result in response.results],
        credits=_credits(response.results),
        season_results=response.season_results,
    )


def fetch_output(
    view: PageView,
    neighbors: list[PageView],
    public_base_url: str,
) -> FetchOutput:
    pages = sorted([view, *neighbors], key=lambda item: item.page)
    return FetchOutput(
        id=view.id,
        title=result_title(view),
        summary=view.summary or "",
        text=view.text,
        url=citation_url(view, public_base_url),
        metadata={
            "source_id": view.source_id,
            "source_version": view.source_version,
            "source_pdf": view.source_pdf,
            "team": view.team,
            "year": view.year,
            "game": view.game,
            "page": view.page,
            "section": view.section,
            "source_url": view.source_url,
            "mechanism_types": list(view.mechanism_types),
        },
        credit=view.credit,
        pages=[
            FetchedPage(
                page=page.page,
                text=page.text,
                url=citation_url(page, public_base_url),
                page_image_url=absolute_url(public_base_url, page.page_image_url),
                figure_urls=[absolute_url(public_base_url, url) for url in page.figure_urls],
                evidence=_evidence(page),
            )
            for page in pages
        ],
    )


def similar_output(response: SimilarPagesResponse, public_base_url: str) -> SimilarOutput:
    grounding = _grounding(response)
    return SimilarOutput(
        **grounding | {"evidence_limits": [SIMILARITY_LIMIT, *response.evidence_limits]},
        seed={
            "id": response.seed.id,
            "source_pdf": response.seed.source_pdf,
            "page": response.seed.page,
            "title": response.seed.title,
        },
        results=[
            SimilarItem(
                **dict(search_item(result, public_base_url)),
                similarity_reason=result.similarity_reason or "text",
            )
            for result in response.results
        ],
        credits=_credits(response.results),
        season_results=response.season_results,
    )


def browse_source_output(
    source: SourceSummary,
    pages: list[PageView],
    public_base_url: str,
    *,
    include_previews: bool,
    missing_pages: list[int],
    scanned_pages: int,
    next_cursor: BrowseCursor | None,
) -> BrowseSourceOutput:
    return BrowseSourceOutput(
        source_id=source.source_id,
        source_version=source.source_version,
        source_pdf=source.source_pdf,
        team=source.team,
        year=source.year,
        credit=source.credit,
        pages=[
            BrowsePage(
                result_id=page.id,
                page=page.page,
                section=page.section,
                title=page.title,
                snippet=_truncate((page.summary or page.text).strip(), 500),
                url=citation_url(page, public_base_url),
                image_url=(
                    absolute_url(public_base_url, page.page_image_url) if include_previews else None
                ),
            )
            for page in pages
        ],
        missing_pages=missing_pages,
        scanned_pages=scanned_pages,
        next_cursor=next_cursor,
        truncated=next_cursor is not None,
    )


def source_output(
    sources: list[SourceSummary],
    public_base_url: str,
    *,
    total_matching_sources: int | None = None,
) -> SourceOutput:
    total = len(sources) if total_matching_sources is None else total_matching_sources
    return SourceOutput(
        sources=[
            SourceItem(
                **source.model_dump(exclude={"sample_image_urls"}),
                sample_image_urls=[
                    absolute_url(public_base_url, url) for url in source.sample_image_urls
                ],
            )
            for source in sources
        ],
        coverage_found=total > 0,
        total_matching_sources=total,
        truncated=len(sources) < total,
    )


def visual_candidate(
    view: PageView,
    public_base_url: str,
    *,
    assets: list[VisualAsset],
) -> VisualCandidate:
    image_url = assets[0].image_url if assets else None
    return VisualCandidate(
        id=view.id,
        title=result_title(view),
        summary=view.summary or "",
        text=_truncate(view.text, 6000),
        url=image_url or citation_url(view, public_base_url),
        image_url=image_url,
        source_pdf=view.source_pdf,
        team=view.team,
        year=view.year,
        page=view.page,
        has_image=bool(assets),
        credit=view.credit,
        assets=assets,
    )


def visual_asset(
    source: CandidateAssetSource,
    preview: PreviewImage,
    public_base_url: str,
) -> VisualAsset:
    return VisualAsset(
        asset_id=source.asset_id,
        kind=source.kind,
        image_url=absolute_url(public_base_url, source.image_url),
        mime_type=preview.source_mime_type,
        width=preview.width,
        height=preview.height,
        preview_mime_type=preview.mime_type,
        preview_width=preview.preview_width,
        preview_height=preview.preview_height,
    )


def render_item(
    view: PageView,
    asset: CandidateAssetSource,
    public_base_url: str,
) -> RenderItem:
    image_url = absolute_url(public_base_url, asset.image_url)
    title = result_title(view)
    return RenderItem(
        id=view.id,
        asset_id=asset.asset_id,
        asset_kind=asset.kind,
        title=f"{title}, figure {asset.asset_id}" if asset.kind == "figure" else title,
        url=image_url,
        image_url=image_url,
        source_pdf=view.source_pdf,
        team=view.team,
        year=view.year,
        page=view.page,
        credit=view.credit,
    )


def credit_line(credit: SourceCredit) -> str:
    """Credit as one line of text, for tool output that a model reads as prose."""
    if credit.team_name is None:
        return credit.note or "Original source unknown."
    parts = [credit.team_name, credit.binder_title]
    parts += [f"release page {credit.release_url}"] if credit.release_url else [credit.note]
    parts += [f"CAD ({cad.platform}) {cad.url}" for cad in credit.cad]
    return ", ".join(part for part in parts if part)


def _grounding(response: Grounding) -> dict:
    return {name: getattr(response, name) for name in Grounding.model_fields}


def _credits(results: list[SearchResult]) -> dict[str, SourceCredit]:
    return {result.source_id: result.credit for result in results}


def result_title(view: PageView) -> str:
    team_prefix = f"Team {view.team}: " if view.team else ""
    heading = f" ({view.title})" if view.title else ""
    return f"{team_prefix}{view.source_pdf}, page {view.page}{heading}"


def citation_url(view: PageView, public_base_url: str) -> str:
    """Cite the rendered page image. Its path holds the binder's content hash, so it never
    changes under a citation."""
    return absolute_url(public_base_url, view.page_image_url)


def absolute_url(public_base_url: str, path_or_url: str) -> str:
    if path_or_url.startswith(("https://", "http://")):
        return path_or_url
    return f"{public_base_url.rstrip('/')}/{path_or_url.lstrip('/')}"


def _evidence(view: PageView) -> EvidenceClassification:
    has_text = bool(view.text.strip() or view.summary)
    return EvidenceClassification(
        direct_source_text=has_text,
        visible_image=True,
        missing=[] if has_text else ["direct source text"],
    )


def _truncate(value: str, limit: int) -> str:
    if len(value) <= limit:
        return value
    return value[:limit].rstrip() + "\n\n[Page text truncated]"
