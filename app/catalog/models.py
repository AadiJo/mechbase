"""The catalog entry every published binder needs before it can be indexed.

`catalog/binders.json` holds a list of these. Credit and CAD links reach API responses from here,
never from a model's reading of a page.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, Field, HttpUrl, StringConstraints

CadPlatform = Literal["onshape", "grabcad", "autodesk", "step", "other"]


class CadLink(BaseModel):
    """CAD a team published for a robot. A link only: the CAD itself is never fetched."""

    platform: CadPlatform
    url: HttpUrl
    label: str
    published_at: HttpUrl = Field(description="Page where the team shared this link.")


class BinderEntry(BaseModel):
    source_id: Annotated[str, StringConstraints(pattern=r"^\d{1,5}(-\d+)?-20\d{2}$")] = Field(
        description="`<team>-<season>` or `<team>-<part>-<season>`. Also the PDF's file stem."
    )
    team: Annotated[str, StringConstraints(pattern=r"^\d{1,5}$")]
    team_name: str
    season: int
    title: str
    published_at: HttpUrl | None = Field(
        description="The team's release post or site. Null only while the original is unfound."
    )
    pdf_url: HttpUrl | None
    sha256: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
    cad: list[CadLink] = Field(default_factory=list)
    code_url: HttpUrl | None = None
