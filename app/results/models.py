"""How a robot did in a season. Kept free of other app imports so every layer can use it."""

from pydantic import BaseModel, Field


class SeasonResult(BaseModel):
    """How the whole robot did that season. Never evidence that one mechanism caused it."""

    team: str
    season: int
    wins: int | None = Field(
        default=None, description="Official qualification and playoff matches. Offseason excluded."
    )
    losses: int | None = None
    ties: int | None = None
    epa: float | None = Field(default=None, description="Statbotics expected points added.")
    epa_percentile: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description=(
            "1 - rank / teams, where rank 1 is the highest EPA among all teams that season. "
            "0.99 is the top 1%, 0 is last place."
        ),
    )
    awards: list[str] | None = Field(
        default=None, description="Null when the source has no awards. Empty means none were won."
    )
    data_source: str
    source_url: str
