"""Describe each binder page with a vision model.

Binder pages are mostly CAD renders and photos with short callouts, so the PDF text layer misses
most of what a page shows. The description adds that content to both search indexes and gives
every page structured mechanism tags that search can filter on exactly.
"""

import base64
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import anthropic
from pydantic import BaseModel, TypeAdapter

from app.rag.cache import DiskCache, cache_key, file_digest
from app.rag.config import Settings
from app.rag.image_cache import cached_resized_image
from app.rag.models import PageDescription

PROMPT_VERSION = "1"
MAX_PAGE_TEXT_CHARS = 6000
MAX_IMAGE_SIDE = 1568
PROMPT = """This is page {page} of {page_count} from FRC team {team}'s {season} technical binder.

Describe the page for a search index that FRC students use to find mechanism designs. Read the \
image carefully: CAD renders, photos, diagrams, and labels often carry information the text layer \
misses. Be concrete and factual. Do not guess at details you cannot see or read.

PDF text layer for this page (may be empty, partial, or out of order):
<page_text>
{text}
</page_text>"""


@dataclass(frozen=True)
class PageToDescribe:
    image: Path
    text: str
    page: int
    page_count: int
    team: str | None
    season: str

    def input_key(self) -> str:
        """Identify the exact page and prompt inputs, independent of the producing model."""
        return cache_key(
            PROMPT_VERSION,
            file_digest(self.image),
            self.text[:MAX_PAGE_TEXT_CHARS],
            self.team,
            self.season,
            self.page,
            self.page_count,
        )


class SavedDescription(BaseModel):
    model: str
    description: PageDescription


DESCRIPTION_FILE = TypeAdapter(dict[str, SavedDescription])


class Describer:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        path = settings.page_descriptions_path
        self.saved = DESCRIPTION_FILE.validate_json(path.read_bytes()) if path else {}
        self.client = None if path else anthropic.Anthropic()
        self.cache = DiskCache(settings.rag_state_dir, "describe")

    def describe_all(self, pages: list[PageToDescribe]) -> list[PageDescription]:
        """Describe pages in parallel. Raises after the batch if any page failed."""
        with ThreadPoolExecutor(8) as pool:
            results = list(pool.map(self._describe_or_error, pages))
        failures = [
            (page, result) for page, result in zip(pages, results) if isinstance(result, Exception)
        ]
        if failures:
            for page, error in failures[:10]:
                print(f"describe failed for {page.image}: {error}", file=sys.stderr)
            if self.client is None:
                raise RuntimeError(
                    f"{len(failures)} pages missing from {self.settings.page_descriptions_path}. "
                    "Regenerate the offline descriptions for these inputs."
                )
            raise RuntimeError(f"{len(failures)} page descriptions failed; rerun to retry them.")
        return [result for result in results if isinstance(result, PageDescription)]

    def _describe_or_error(self, page: PageToDescribe) -> PageDescription | Exception:
        try:
            return self.describe(page)
        except (anthropic.APIError, RuntimeError) as error:
            return error

    def describe(self, page: PageToDescribe) -> PageDescription:
        if self.client is None:
            entry = self.saved.get(page.input_key())
            if entry is None:
                raise RuntimeError(f"No matching saved description for {page.image}")
            return entry.description

        text = page.text[:MAX_PAGE_TEXT_CHARS]
        key = cache_key(
            PROMPT_VERSION,
            self.settings.describe_model,
            file_digest(page.image),
            text,
            page.team,
            page.season,
        )
        cached = self.cache.get_model(key, PageDescription)
        if cached is not None:
            return cached

        image = cached_resized_image(
            page.image, MAX_IMAGE_SIDE, self.settings.rag_state_dir / "cache" / "resized"
        )
        response = self.client.messages.parse(
            model=self.settings.describe_model,
            max_tokens=8000,
            output_config={"effort": "low"},
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/jpeg",
                                "data": base64.b64encode(image.read_bytes()).decode(),
                            },
                        },
                        {
                            "type": "text",
                            "text": PROMPT.format(
                                page=page.page,
                                page_count=page.page_count,
                                team=page.team or "unknown",
                                season=page.season,
                                text=text or "[empty]",
                            ),
                        },
                    ],
                }
            ],
            output_format=PageDescription,
        )
        if response.stop_reason == "refusal" or response.parsed_output is None:
            raise RuntimeError(f"no description (stop_reason={response.stop_reason})")
        self.cache.put(key, response.parsed_output)
        return response.parsed_output
