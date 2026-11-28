"""Service dependencies for API routes (overridable in tests)."""

from functools import lru_cache

from sqlalchemy.orm import Session, sessionmaker

from support_ops.db.session import create_session_factory, get_engine
from support_ops.services.approval_service import ApprovalService
from support_ops.services.clock import SystemClock


@lru_cache(maxsize=1)
def _session_factory() -> sessionmaker[Session]:
    return create_session_factory(get_engine())


def get_approval_service() -> ApprovalService:
    return ApprovalService(_session_factory(), clock=SystemClock())
