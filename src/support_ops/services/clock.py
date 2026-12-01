"""Injected time source: services never read the wall clock directly."""

import threading
import time
from datetime import UTC, datetime, timedelta
from typing import Protocol


class Clock(Protocol):
    def now(self) -> datetime: ...


class SystemClock:
    def now(self) -> datetime:
        return datetime.now(UTC)


class AnchoredClock:
    """Starts at ``anchor`` and advances with real elapsed (monotonic) time.

    Used only by the Phase 10 demo so synthetic scenarios keep their intended policy
    windows; production composition uses ``SystemClock``.
    """

    def __init__(self, anchor: datetime) -> None:
        if anchor.tzinfo is None:
            raise ValueError("AnchoredClock requires a timezone-aware datetime.")
        self._anchor = anchor.astimezone(UTC)
        self._started = time.monotonic()

    def now(self) -> datetime:
        return self._anchor + timedelta(seconds=time.monotonic() - self._started)


class FixedClock:
    """A settable, thread-safe clock for tests and deterministic expectations."""

    def __init__(self, at: datetime) -> None:
        if at.tzinfo is None:
            raise ValueError("FixedClock requires a timezone-aware datetime.")
        self._at = at.astimezone(UTC)
        self._lock = threading.Lock()

    def now(self) -> datetime:
        with self._lock:
            return self._at

    def advance(self, delta: timedelta) -> None:
        with self._lock:
            self._at += delta
