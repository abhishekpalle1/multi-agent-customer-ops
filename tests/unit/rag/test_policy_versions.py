"""Effective-date version resolution: half-open windows, retirement, overlap rejection."""

from datetime import UTC, datetime, timedelta

import pytest
from hypothesis import given
from hypothesis import strategies as st

from support_ops.rag.errors import PolicyVersionError
from support_ops.rag.versions import (
    VersionWindow,
    active_versions,
    active_window,
    validate_version_windows,
)

T0 = datetime(2026, 1, 1, tzinfo=UTC)
T1 = datetime(2026, 6, 1, tzinfo=UTC)
TICK = timedelta(microseconds=1)
V1 = VersionWindow("returns", 1, T0, None)
V2 = VersionWindow("returns", 2, T1, None)


def test_effective_from_is_inclusive_and_the_instant_before_is_not() -> None:
    assert active_window([V1], T0) == V1
    assert active_window([V1], T0 - TICK) is None


def test_a_later_version_takes_over_exactly_at_its_effective_from() -> None:
    assert active_window([V1, V2], T1 - TICK) == V1
    assert active_window([V1, V2], T1) == V2
    assert active_versions([V1, V2, VersionWindow("refunds", 1, T0, None)], T1) == {
        "refunds": 1,
        "returns": 2,
    }


def test_effective_until_is_exclusive_and_retirement_does_not_resurrect_older_versions() -> None:
    retired = VersionWindow("returns", 2, T1, T1 + timedelta(days=10))

    assert active_window([V1, retired], T1 + timedelta(days=10) - TICK) == retired
    assert active_window([V1, retired], T1 + timedelta(days=10)) is None


def test_future_versions_are_not_active_yet() -> None:
    assert active_window([V2], T0) is None


@pytest.mark.parametrize(
    ("windows", "message"),
    [
        ([V1, VersionWindow("returns", 1, T1, None)], "duplicate"),
        ([V1, VersionWindow("returns", 2, T0, None)], "must start after"),
        ([VersionWindow("returns", 1, T1, None), VersionWindow("returns", 2, T0, None)], "start"),
        ([VersionWindow("returns", 1, T0, T1 + TICK), V2], "overlaps"),
        ([VersionWindow("returns", 1, T0, T0)], "after effective_from"),
        ([VersionWindow("returns", 1, datetime(2026, 1, 1), None)], "timezone-aware"),
    ],
)
def test_invalid_or_overlapping_windows_are_rejected(
    windows: list[VersionWindow], message: str
) -> None:
    with pytest.raises(PolicyVersionError, match=message):
        validate_version_windows(windows)


def test_an_explicit_until_that_meets_the_next_start_is_valid() -> None:
    validate_version_windows([VersionWindow("returns", 1, T0, T1), V2])


@st.composite
def version_histories(draw: st.DrawFn) -> list[VersionWindow]:
    starts = sorted(set(draw(st.lists(st.integers(0, 1000), min_size=1, max_size=6))))
    windows: list[VersionWindow] = []
    for index, start in enumerate(starts):
        next_start = starts[index + 1] if index + 1 < len(starts) else 2000
        until = draw(st.one_of(st.none(), st.integers(start + 1, next_start)))
        windows.append(
            VersionWindow(
                "returns",
                index + 1,
                T0 + timedelta(days=start),
                None if until is None else T0 + timedelta(days=until),
            )
        )
    return windows


@given(version_histories(), st.integers(-10, 2100))
def test_at_most_one_version_is_active_and_it_contains_as_of(
    windows: list[VersionWindow], day: int
) -> None:
    validate_version_windows(windows)
    as_of = T0 + timedelta(days=day)
    window = active_window(windows, as_of)
    containing = [
        w
        for i, w in enumerate(windows)
        if w.effective_from <= as_of
        and (w.effective_until is None or as_of < w.effective_until)
        and (i + 1 == len(windows) or as_of < windows[i + 1].effective_from)
    ]

    assert containing == ([] if window is None else [window])
