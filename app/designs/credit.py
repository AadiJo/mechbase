from app.catalog.models import CadLink
from app.designs.models import Credit
from app.rag.models import Page


def attribution(page: Page) -> tuple[Credit, list[CadLink]]:
    """Who published the binder a page came from, and the CAD they shared for that robot.

    This is the one place that decides credit and CAD. Until the binder catalog is wired in, it
    knows only the team and season from the filename. To switch, look up `page.source_id` in the
    catalog here.
    """
    team = page.team or "unknown"
    return (
        Credit(
            team=team,
            team_name=f"Team {team}",
            title=f"Team {team} {page.year} technical binder",
            published_at=None,
            pdf_url=page.source_url,
        ),
        [],
    )
