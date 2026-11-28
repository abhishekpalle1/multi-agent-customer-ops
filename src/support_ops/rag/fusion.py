"""Reciprocal Rank Fusion (Cormack, Clarke & Buettcher, 2009).

``score(c) = sum over sources of 1 / (k + rank_source(c))`` with 1-based ranks. Raw lexical
and vector scores are never combined (they are not calibrated). Items are de-duplicated by
ID, and ties are broken deterministically by: higher fused score, then better (lower) best
component rank, then ID.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class FusedItem:
    item_id: str
    score: float
    ranks: Mapping[str, int] = field(default_factory=dict)
    """Source name -> 1-based rank in that source."""


def reciprocal_rank_fusion(
    rankings: Mapping[str, Sequence[str]], *, k: int
) -> tuple[FusedItem, ...]:
    if k < 1:
        raise ValueError("The RRF constant k must be positive.")
    ranks: dict[str, dict[str, int]] = {}
    for source, items in rankings.items():
        for position, item_id in enumerate(items, start=1):
            # A repeated ID within one source keeps its best (first) rank.
            ranks.setdefault(item_id, {}).setdefault(source, position)
    fused = [
        FusedItem(
            item_id=item_id,
            score=sum(1.0 / (k + rank) for _, rank in sorted(item_ranks.items())),
            ranks=dict(sorted(item_ranks.items())),
        )
        for item_id, item_ranks in ranks.items()
    ]
    fused.sort(key=lambda item: (-item.score, min(item.ranks.values()), item.item_id))
    return tuple(fused)
