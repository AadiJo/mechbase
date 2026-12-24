"""Render binder pages and pull out their text and embedded figures.

Output lives in ARTIFACT_DIR/<source_id>/<source_version>/. The directory name includes the PDF's
content hash, so a changed binder never overwrites files an older index still points at.
`pages.json` is written last and marks the directory complete.
"""

import json
from pathlib import Path

import pymupdf
from pydantic import BaseModel

from app.rag.models import Figure, SourceDoc

MANIFEST = "pages.json"
MIN_FIGURE_SIDE = 120
MAX_FIGURES_PER_PAGE = 16
# An image covering most of the page is a scanned background, not a figure.
BACKGROUND_AREA_RATIO = 0.85


class ExtractedPage(BaseModel):
    page: int
    page_count: int
    section: str | None
    text: str
    page_image: str
    figures: list[Figure]


def source_artifact_dir(artifact_dir: Path, source: SourceDoc) -> Path:
    return artifact_dir / source.source_id / source.source_version


def extract_source(source: SourceDoc, artifact_dir: Path, render_dpi: int) -> list[ExtractedPage]:
    out_dir = source_artifact_dir(artifact_dir, source)
    manifest = out_dir / MANIFEST
    if manifest.is_file():
        return [ExtractedPage.model_validate(item) for item in json.loads(manifest.read_text())]

    out_dir.mkdir(parents=True, exist_ok=True)
    relative_dir = out_dir.relative_to(artifact_dir).as_posix()
    pages: list[ExtractedPage] = []
    with pymupdf.open(source.path) as pdf:
        outline = _outline_sections(pdf)
        section = None
        for index, pdf_page in enumerate(pdf):
            number = index + 1
            section = outline.get(number, section)
            image_name = f"page-{number:03d}.png"
            pdf_page.get_pixmap(dpi=render_dpi, alpha=False).save(out_dir / image_name)
            pages.append(
                ExtractedPage(
                    page=number,
                    page_count=len(pdf),
                    section=section,
                    text=pdf_page.get_text("text").strip(),
                    page_image=f"{relative_dir}/{image_name}",
                    figures=_extract_figures(pdf, pdf_page, number, out_dir, relative_dir),
                )
            )
    manifest.write_text(json.dumps([page.model_dump() for page in pages]))
    return pages


def _extract_figures(
    pdf: pymupdf.Document,
    pdf_page: pymupdf.Page,
    number: int,
    out_dir: Path,
    relative_dir: str,
) -> list[Figure]:
    figures: list[Figure] = []
    page_area = abs(pdf_page.rect)
    seen: set[int] = set()
    for info in pdf_page.get_images(full=True):
        xref = info[0]
        if xref in seen or len(figures) == MAX_FIGURES_PER_PAGE:
            continue
        seen.add(xref)
        width, height = int(info[2]), int(info[3])
        if width < MIN_FIGURE_SIDE or height < MIN_FIGURE_SIDE:
            continue
        rects = pdf_page.get_image_rects(xref)
        if page_area and any(abs(rect) / page_area >= BACKGROUND_AREA_RATIO for rect in rects):
            continue
        name = f"page-{number:03d}-fig-{len(figures):02d}"
        try:
            path = _save_image(pdf, xref, out_dir / name)
        except (RuntimeError, ValueError):
            continue
        figures.append(Figure(path=f"{relative_dir}/{path.name}", width=width, height=height))
    return figures


def _save_image(pdf: pymupdf.Document, xref: int, stem: Path) -> Path:
    """Keep PNG and JPEG bytes as-is. Convert formats browsers cannot show (JPX, JBIG2, CMYK)."""
    extracted = pdf.extract_image(xref)
    if extracted.get("ext") in {"png", "jpeg", "jpg"} and extracted.get("colorspace", 3) in {1, 3}:
        path = stem.with_suffix(".jpg" if extracted["ext"] != "png" else ".png")
        path.write_bytes(extracted["image"])
        return path
    pixmap = pymupdf.Pixmap(pdf, xref)
    if pixmap.colorspace and pixmap.colorspace.n not in (1, 3):
        pixmap = pymupdf.Pixmap(pymupdf.csRGB, pixmap)
    if pixmap.alpha:
        pixmap = pymupdf.Pixmap(pixmap, 0)
    path = stem.with_suffix(".png")
    pixmap.save(path)
    return path


def _outline_sections(pdf: pymupdf.Document) -> dict[int, str]:
    """Map each page where a PDF bookmark starts to that bookmark's title."""
    try:
        outline = pdf.get_toc(simple=True)
    except (RuntimeError, ValueError):
        return {}
    starts: dict[int, str] = {}
    for _level, title, page in outline:
        clean = " ".join(str(title).split())
        if clean and 1 <= int(page) <= len(pdf):
            starts[int(page)] = clean
    return starts
