import re
import sys
from collections.abc import Mapping
from pathlib import Path

from app.catalog.models import BinderEntry
from app.catalog.store import file_sha256
from app.rag.models import SourceDoc

# Season names, used to write context headers students search by ("crescendo shooter").
GAME_NAMES = {
    2010: "Breakaway",
    2011: "Logo Motion",
    2012: "Rebound Rumble",
    2013: "Ultimate Ascent",
    2014: "Aerial Assist",
    2015: "Recycle Rush",
    2016: "Stronghold",
    2017: "Steamworks",
    2018: "Power Up",
    2019: "Destination: Deep Space",
    2020: "Infinite Recharge",
    2021: "Infinite Recharge at Home",
    2022: "Rapid React",
    2023: "Charged Up",
    2024: "Crescendo",
    2025: "Reefscape",
    2026: "Rebuilt",
}


def parse_source(path: Path, catalog: Mapping[str, BinderEntry]) -> SourceDoc:
    """Describe one binder PDF from its catalog entry, or from its filename if it has none.

    An entry credits one exact file, so a PDF with a different sha256 is treated as uncataloged.
    Filenames look like `254-2024.pdf` or `4607-1-2024.pdf`. The season is the last part: team
    numbers such as 2056 also look like years.
    """
    stem = path.stem
    digest = file_sha256(path)
    entry = catalog.get(stem)
    if entry and entry.sha256 != digest:
        print(
            f"{path.name} does not match its catalog sha256; indexing uncredited", file=sys.stderr
        )
        entry = None
    year_match = re.search(r"-(20\d{2})$", stem)
    team_match = re.match(r"(\d+)", stem)
    source_url = (entry.published_at or entry.pdf_url) if entry else None
    return SourceDoc(
        path=path,
        source_id=stem,
        source_version=digest[:16],
        team=entry.team if entry else team_match.group(1) if team_match else None,
        year=entry.season if entry else int(year_match.group(1)) if year_match else None,
        source_url=str(source_url) if source_url else None,
    )


def iter_pdfs(data_dir: Path, catalog: Mapping[str, BinderEntry]) -> list[SourceDoc]:
    """List every binder in DATA_DIR, cataloged or not."""
    return [parse_source(path, catalog) for path in sorted(data_dir.glob("*.pdf"))]
