"""Per-user limits on the MCP searches that cost money.

REST calls are limited per API key by Convex. MCP users sign in instead, so their searches are
counted here. Counts live in this process: the API must run as one worker, and a restart resets
them.
"""

import math
from collections import OrderedDict, deque
from threading import Lock
from time import monotonic

from mcp.server.mcpserver.exceptions import ToolError

from app.rag.config import Settings

DAY_SECONDS = 24 * 60 * 60
MAX_USERS = 10_000


class SearchLimitExceeded(ToolError):
    """Shown to the model, so it says when to try again."""


class SearchLimiter:
    def __init__(self, settings: Settings) -> None:
        self.enabled = settings.rate_limit_enabled
        self.windows = (
            (settings.rate_limit_max_requests, settings.rate_limit_window_seconds),
            (settings.mcp_daily_searches, DAY_SECONDS),
        )
        self._times: OrderedDict[str, deque[float]] = OrderedDict()
        self._lock = Lock()

    def charge(self, user: str) -> None:
        """Count one paid search, or raise without counting it when a limit is reached."""
        if not self.enabled:
            return
        with self._lock:
            now = monotonic()
            times = self._times.setdefault(user, deque())
            self._times.move_to_end(user)
            while times and times[0] <= now - DAY_SECONDS:
                times.popleft()
            for limit, seconds in self.windows:
                if len(times) >= limit and times[-limit] > now - seconds:
                    wait = math.ceil(times[-limit] + seconds - now)
                    raise SearchLimitExceeded(
                        f"Search limit reached: {limit} new searches per {_duration(seconds)}. "
                        f"Try again in {_duration(wait)}. Repeating a recent search is free."
                    )
            times.append(now)
            while len(self._times) > MAX_USERS:
                self._times.popitem(last=False)


def _duration(seconds: int) -> str:
    for size, name in ((3600, "hour"), (60, "minute")):
        if seconds >= size:
            count = math.ceil(seconds / size)
            return f"{count} {name}{'' if count == 1 else 's'}"
    return f"{seconds} second{'' if seconds == 1 else 's'}"
