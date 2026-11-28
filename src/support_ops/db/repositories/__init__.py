"""Persistence functions for Phase 3 services.

Every function takes an open ``Session`` and **never commits**: services own transaction
boundaries. Functions return Pydantic contracts or small frozen dataclasses, never ORM rows,
and build SQL only from SQLAlchemy constructs with bound parameters (no dynamic SQL from
proposal or LLM input).

Lock order, used everywhere to avoid deadlocks:
``action -> order -> order_items (by ID) -> payment -> inventory (by product ID)``.
"""
