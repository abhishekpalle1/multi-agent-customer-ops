"""Deterministic policy-version selection by effective date.

Each policy key is a step function over time. Version ``n`` is effective on the half-open
interval ``[effective_from_n, end_n)`` where ``end_n`` is the earlier of its own explicit
``effective_until`` and the next version's ``effective_from``. For a requested ``as_of``:

1. take the version with the latest ``effective_from <= as_of``;
2. if that version's own ``effective_until <= as_of`` it is retired: nothing is active
   (an older version is **not** resurrected).

Validation rejects, per key: duplicate versions, versions whose ``effective_from`` does not
strictly increase with the version number, ``effective_until <= effective_from``, and an
explicit ``effective_until`` that runs past the next version's start (an overlap). The SQL
in ``support_ops.db.repositories.policy_corpus`` mirrors this function.
"""

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from itertools import pairwise

from support_ops.rag.errors import PolicyVersionError


@dataclass(frozen=True, slots=True)
class VersionWindow:
    policy_key: str
    version: int
    effective_from: datetime
    effective_until: datetime | None


def _require_aware(value: datetime, what: str) -> None:
    if value.tzinfo is None:
        raise PolicyVersionError(f"{what} must be timezone-aware.")


def _by_key(windows: Iterable[VersionWindow]) -> dict[str, list[VersionWindow]]:
    grouped: dict[str, list[VersionWindow]] = defaultdict(list)
    for window in windows:
        grouped[window.policy_key].append(window)
    return {key: sorted(group, key=lambda w: w.version) for key, group in grouped.items()}


def validate_version_windows(windows: Iterable[VersionWindow]) -> None:
    for key, group in _by_key(windows).items():
        versions = [w.version for w in group]
        if len(versions) != len(set(versions)):
            raise PolicyVersionError(f"{key}: duplicate policy versions.")
        for window in group:
            _require_aware(window.effective_from, f"{key} v{window.version} effective_from")
            if window.effective_until is not None:
                _require_aware(window.effective_until, f"{key} v{window.version} effective_until")
                if window.effective_until <= window.effective_from:
                    raise PolicyVersionError(
                        f"{key} v{window.version}: effective_until must be after effective_from."
                    )
        for earlier, later in pairwise(group):
            if later.effective_from <= earlier.effective_from:
                raise PolicyVersionError(
                    f"{key}: v{later.version} must start after v{earlier.version}."
                )
            if (
                earlier.effective_until is not None
                and earlier.effective_until > later.effective_from
            ):
                raise PolicyVersionError(
                    f"{key}: v{earlier.version} overlaps v{later.version}; effective_until "
                    "must not run past the next version's effective_from."
                )


def active_window(windows: Iterable[VersionWindow], as_of: datetime) -> VersionWindow | None:
    """The single window of one policy key that is effective at ``as_of`` (or None)."""
    _require_aware(as_of, "as_of")
    started = [w for w in windows if w.effective_from <= as_of]
    if not started:
        return None
    latest = max(started, key=lambda w: (w.effective_from, w.version))
    if latest.effective_until is not None and latest.effective_until <= as_of:
        return None
    return latest


def active_versions(windows: Iterable[VersionWindow], as_of: datetime) -> Mapping[str, int]:
    """Policy key -> active version at ``as_of``; keys with no active version are omitted."""
    result: dict[str, int] = {}
    for key, group in sorted(_by_key(windows).items()):
        window = active_window(group, as_of)
        if window is not None:
            result[key] = window.version
    return result
