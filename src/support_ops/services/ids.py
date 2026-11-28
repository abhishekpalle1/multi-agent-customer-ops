"""Identifier generation.

One suffix is minted per authorized action and reused for every record derived from it
(``ACT-``, ``APR-``, ``CASE-``, ``REF-``, ``RET-``, ``RPL-``), so related rows are easy to
correlate and retries of the same action can never mint a second refund/return/replacement
ID. Suffixes are opaque: the production generator is random (uuid4), tests use a counter.
"""

import itertools
import threading
import uuid
from dataclasses import dataclass
from typing import Protocol


class IdGenerator(Protocol):
    def new_suffix(self) -> str: ...


class UuidIdGenerator:
    def new_suffix(self) -> str:
        return uuid.uuid4().hex.upper()


class SequentialIdGenerator:
    """Deterministic, thread-safe suffixes such as ``T000001`` (tests only)."""

    def __init__(self, prefix: str = "T") -> None:
        self._prefix = prefix
        self._counter = itertools.count(1)
        self._lock = threading.Lock()

    def new_suffix(self) -> str:
        with self._lock:
            return f"{self._prefix}{next(self._counter):06d}"


@dataclass(frozen=True, slots=True)
class ActionIds:
    suffix: str

    @property
    def action_id(self) -> str:
        return f"ACT-{self.suffix}"

    @property
    def approval_id(self) -> str:
        return f"APR-{self.suffix}"

    @property
    def case_id(self) -> str:
        return f"CASE-{self.suffix}"

    @property
    def refund_id(self) -> str:
        return f"REF-{self.suffix}"

    @property
    def return_id(self) -> str:
        return f"RET-{self.suffix}"

    @property
    def replacement_id(self) -> str:
        return f"RPL-{self.suffix}"

    @classmethod
    def for_action(cls, action_id: str) -> "ActionIds":
        return cls(action_id.removeprefix("ACT-"))
