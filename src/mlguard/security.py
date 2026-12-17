"""Small process-local request limits for the single-process web server."""
from __future__ import annotations

import math
import os
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable


def _positive_int(name: str, default: int) -> int:
    try:
        return max(1, int(os.getenv(name, str(default))))
    except (TypeError, ValueError):
        return default


class SlidingWindowRateLimiter:
    """Bound requests globally and per client address over rolling windows."""

    def __init__(
        self,
        client_limit: int = 3,
        client_window_seconds: int = 600,
        global_limit: int = 10,
        global_window_seconds: int = 3600,
        *,
        max_clients: int = 4096,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        values = (client_limit, client_window_seconds, global_limit, global_window_seconds, max_clients)
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 1 for value in values):
            raise ValueError("rate limit settings must be positive integers")
        self.client_limit = client_limit
        self.client_window_seconds = client_window_seconds
        self.global_limit = global_limit
        self.global_window_seconds = global_window_seconds
        self.max_clients = max_clients
        self._clock = clock
        self._global_events: deque[float] = deque()
        self._client_events: OrderedDict[str, deque[float]] = OrderedDict()
        self._lock = threading.Lock()

    @classmethod
    def from_environment(cls) -> "SlidingWindowRateLimiter":
        return cls(
            client_limit=_positive_int("MLGUARD_RATE_LIMIT_CLIENT", 3),
            client_window_seconds=_positive_int("MLGUARD_RATE_LIMIT_CLIENT_WINDOW", 600),
            global_limit=_positive_int("MLGUARD_RATE_LIMIT_GLOBAL", 10),
            global_window_seconds=_positive_int("MLGUARD_RATE_LIMIT_GLOBAL_WINDOW", 3600),
        )

    @staticmethod
    def _prune(events: deque[float], cutoff: float) -> None:
        while events and events[0] <= cutoff:
            events.popleft()

    def allow(self, client_id: str) -> tuple[bool, int]:
        """Return (allowed, retry_after_seconds); rejected calls are not counted."""
        now = self._clock()
        with self._lock:
            self._prune(self._global_events, now - self.global_window_seconds)
            events = self._client_events.get(client_id)
            if events is None:
                if len(self._client_events) >= self.max_clients:
                    self._client_events.popitem(last=False)
                events = deque()
                self._client_events[client_id] = events
            else:
                self._client_events.move_to_end(client_id)
            self._prune(events, now - self.client_window_seconds)

            waits = []
            if len(events) >= self.client_limit:
                waits.append(events[0] + self.client_window_seconds - now)
            if len(self._global_events) >= self.global_limit:
                waits.append(self._global_events[0] + self.global_window_seconds - now)
            if waits:
                return False, max(1, math.ceil(max(waits)))

            events.append(now)
            self._global_events.append(now)
            return True, 0