"""A small in-memory rate limiter, so a public demo can't use up a free API quota."""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable


class RateLimiter:
    """Allow ``per_client`` requests per client per ``window`` seconds, and ``daily`` in total per day."""

    def __init__(
        self,
        per_client: int = 6,
        window: float = 60.0,
        daily: int | None = 500,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.per_client, self.window, self.daily = per_client, window, daily
        self._clock = clock
        self._hits: dict[str, deque[float]] = {}
        self._day = -1
        self._today = 0
        self._lock = threading.Lock()

    def check(self, client: str) -> str | None:
        """Record a request. Returns None if allowed, otherwise a reason to show the user."""
        now = self._clock()
        with self._lock:
            day = int(now // 86400)
            if day != self._day:
                self._day, self._today = day, 0
            if self.daily is not None and self._today >= self.daily:
                return "The demo has reached its daily limit of free model calls. Please try again tomorrow."
            hits = self._hits.setdefault(client, deque())
            while hits and hits[0] <= now - self.window:
                hits.popleft()
            if len(hits) >= self.per_client:
                return f"Too many questions. Please wait {int(hits[0] + self.window - now) + 1} s."
            hits.append(now)
            self._today += 1
            if len(self._hits) > 10_000:  # forget idle clients
                self._hits = {k: v for k, v in self._hits.items() if v and v[-1] > now - self.window}
            return None
