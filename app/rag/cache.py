import json
import os
from hashlib import sha256
from pathlib import Path
from typing import TypeVar
from uuid import uuid4

from pydantic import BaseModel

ModelT = TypeVar("ModelT", bound=BaseModel)


def cache_key(*parts: object) -> str:
    """Stable key for model outputs: hash every input that can change the output."""
    return sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


def file_digest(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


class DiskCache:
    """JSON files under RAG_STATE_DIR/cache/<namespace>, so re-ingesting skips paid API calls."""

    def __init__(self, state_dir: Path, namespace: str) -> None:
        self.root = state_dir / "cache" / namespace

    def get(self, key: str) -> object | None:
        path = self._path(key)
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def get_model(self, key: str, model: type[ModelT]) -> ModelT | None:
        value = self.get(key)
        return None if value is None else model.model_validate(value)

    def put(self, key: str, value: object) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
        payload = value.model_dump(mode="json") if isinstance(value, BaseModel) else value
        temporary.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(temporary, path)

    def _path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"
