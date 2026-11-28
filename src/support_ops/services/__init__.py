"""Deterministic Phase 3 services: authorization, approval, execution, reconciliation.

Services own database transactions (``session_factory.begin()``); repositories never
commit. No service uses an LLM, and none decides anything from proposal text.
"""
