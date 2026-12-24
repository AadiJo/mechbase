"""Load `catalog/binders.json`, the source of every binder's team, season, and credit."""

from hashlib import sha256
from pathlib import Path

from pydantic import TypeAdapter

from app.catalog.models import BinderEntry

_ENTRIES = TypeAdapter(list[BinderEntry])


def load_catalog(path: Path) -> dict[str, BinderEntry]:
    """Return entries keyed by `source_id`, which is also the PDF's file stem."""
    catalog: dict[str, BinderEntry] = {}
    for entry in _ENTRIES.validate_json(path.read_bytes()):
        parts = entry.source_id.split("-")
        if (parts[0], parts[-1]) != (entry.team, str(entry.season)):
            raise ValueError(f"{entry.source_id}: team or season does not match the source_id.")
        if entry.source_id in catalog:
            raise ValueError(f"{entry.source_id} is in {path} twice.")
        catalog[entry.source_id] = entry
    return catalog


def file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()
