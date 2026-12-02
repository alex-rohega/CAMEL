"""Async sliding-window rate limiter for Riot Games API limits."""

from __future__ import annotations

import asyncio
import time
from collections import deque


class DualWindowRateLimiter:
    """Enforces Riot's dual short/long request windows (e.g. 20/1s and 100/2m)."""

    def __init__(
        self,
        short_limit: int = 18,
        short_window: float = 1.1,
        long_limit: int = 90,
        long_window: float = 122.0,
    ) -> None:
        if short_limit <= 0 or long_limit <= 0:
            raise ValueError("Rate limits must be positive integers.")
        self._short_limit = short_limit
        self._short_window = short_window
        self._long_limit = long_limit
        self._long_window = long_window
        self._short_timestamps: deque[float] = deque()
        self._long_timestamps: deque[float] = deque()
        self._blocked_until: float = 0.0
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        """Wait until both sliding windows and any active 429 penalty allow a request."""
        async with self._lock:
            while True:
                now = time.monotonic()

                while (
                    self._short_timestamps
                    and now - self._short_timestamps[0] >= self._short_window
                ):
                    self._short_timestamps.popleft()

                while (
                    self._long_timestamps
                    and now - self._long_timestamps[0] >= self._long_window
                ):
                    self._long_timestamps.popleft()

                wait_times: list[float] = []
                if self._blocked_until > now:
                    wait_times.append(self._blocked_until - now)

                if len(self._short_timestamps) >= self._short_limit:
                    wait_times.append(
                        self._short_window - (now - self._short_timestamps[0]) + 0.01
                    )

                if len(self._long_timestamps) >= self._long_limit:
                    wait_times.append(
                        self._long_window - (now - self._long_timestamps[0]) + 0.01
                    )

                if not wait_times:
                    stamp = time.monotonic()
                    self._short_timestamps.append(stamp)
                    self._long_timestamps.append(stamp)
                    return

                await asyncio.sleep(max(wait_times))

    async def penalize(self, retry_after_seconds: float) -> None:
        """Pause all callers for at least `retry_after_seconds` after an HTTP 429."""
        delay = max(0.25, float(retry_after_seconds))
        target = time.monotonic() + delay
        async with self._lock:
            if target > self._blocked_until:
                self._blocked_until = target
