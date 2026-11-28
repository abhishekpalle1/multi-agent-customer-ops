"""Persistence functions for Phase 3 services and Phase 4 policy retrieval.

Every function takes an open ``Session`` (Phase 3) or ``Connection`` (Phase 4
``policy_corpus``) and **never commits**: callers own transaction boundaries. Functions
return Pydantic contracts or small frozen dataclasses, never ORM rows, and build SQL only
from SQLAlchemy constructs with bound parameters (no dynamic SQL from proposal, query, or
LLM input).

Lock order, used everywhere to avoid deadlocks:
``action -> order -> order_items (by ID) -> payment -> inventory (by product ID)``.
"""
