"""Policy retrieval (Phase 4): parsing, chunking, embeddings, hybrid search, evaluation.

Retrieved policy prose is evidence for explanation only. It never decides eligibility,
authorization, ownership, amounts, approval, state transitions, or side effects; the
executable ``support_ops.domain.policy_engine`` remains authoritative.
"""
