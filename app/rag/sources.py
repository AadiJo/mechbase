import json
import re
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlparse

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


def parse_source(path: Path, source_url: str | None = None) -> SourceDoc:
    """Read team and season from names like `254-2024.pdf` or `4607-1-2024.pdf`.

    The season is the last part: team numbers such as 2056 also look like years.
    """
    stem = path.stem
    year_match = re.search(r"-(20\d{2})$", stem)
    team_match = re.match(r"(\d+)", stem)
    return SourceDoc(
        path=path,
        source_id=stem,
        source_version=_content_version(path),
        team=team_match.group(1) if team_match else None,
        year=int(year_match.group(1)) if year_match else None,
        source_url=source_url,
    )


def iter_pdfs(data_dir: Path) -> list[SourceDoc]:
    """List every binder in DATA_DIR. `sources.json` optionally maps filenames to origin URLs."""
    source_urls = _load_source_urls(data_dir / "sources.json")
    return [
        parse_source(path, source_url=source_urls.get(path.name))
        for path in sorted(data_dir.glob("*.pdf"))
    ]


def _load_source_urls(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not all(
        isinstance(filename, str) and isinstance(url, str) for filename, url in raw.items()
    ):
        raise ValueError("sources.json must map PDF filenames to original source URLs.")
    for url in raw.values():
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("sources.json values must be absolute HTTP or HTTPS URLs.")
    return raw


def _content_version(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()[:16]
