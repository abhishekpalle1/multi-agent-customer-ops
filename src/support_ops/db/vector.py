"""Minimal pgvector column type for SQLAlchemy 2.0 + psycopg 3.

The official ``pgvector`` Python package was evaluated first (Phase 4). Public PyPI lists
``pgvector`` 0.5.1, but neither public package downloads nor the approved local package
source were reachable from the development environment, so it could not be installed or
locked reproducibly. This small type covers what Phase 4 needs: ``vector`` columns with or
without a declared dimension, explicit ``CAST(... AS VECTOR)`` binds, text parsing of
results, and reflection support so schema-drift checks recognize the column. It can be
replaced by ``pgvector.sqlalchemy.VECTOR`` later without a schema change.
"""

import math
from collections.abc import Callable, Sequence
from typing import Any

from sqlalchemy import cast
from sqlalchemy.dialects.postgresql.base import ischema_names
from sqlalchemy.engine import Dialect
from sqlalchemy.sql.elements import ColumnElement
from sqlalchemy.types import UserDefinedType

MAX_VECTOR_DIMENSION = 16000


def format_vector(values: Sequence[float]) -> str:
    """pgvector text form; rejects non-numeric, boolean, and non-finite values."""
    items: list[str] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise TypeError("Vector elements must be real numbers.")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("Vector elements must be finite.")
        items.append(repr(number))
    if not items:
        raise ValueError("A vector needs at least one element.")
    return "[" + ",".join(items) + "]"


def parse_vector(value: str) -> tuple[float, ...]:
    text = value.strip()
    if not (text.startswith("[") and text.endswith("]")):
        raise ValueError("Unexpected pgvector text representation.")
    body = text[1:-1].strip()
    return tuple(float(item) for item in body.split(",")) if body else ()


class Vector(UserDefinedType[tuple[float, ...]]):
    """``VECTOR`` (any dimension) or ``VECTOR(n)``."""

    cache_ok = True

    def __init__(self, dimension: int | None = None) -> None:
        if dimension is not None and not 1 <= dimension <= MAX_VECTOR_DIMENSION:
            raise ValueError("Vector dimension must be between 1 and 16000.")
        self.dimension = dimension

    def get_col_spec(self, **kw: Any) -> str:
        return "VECTOR" if self.dimension is None else f"VECTOR({self.dimension})"

    def bind_processor(self, dialect: Dialect) -> Callable[[Any], str | None]:
        def process(value: Any) -> str | None:
            return None if value is None else format_vector(value)

        return process

    def result_processor(
        self, dialect: Dialect, coltype: object
    ) -> Callable[[Any], tuple[float, ...] | None]:
        def process(value: Any) -> tuple[float, ...] | None:
            return None if value is None else parse_vector(str(value))

        return process

    def bind_expression(self, bindvalue: Any) -> ColumnElement[tuple[float, ...]]:
        return cast(bindvalue, self)


# Let reflection (and Alembic's schema-drift comparison) recognize the column type.
ischema_names["vector"] = Vector
