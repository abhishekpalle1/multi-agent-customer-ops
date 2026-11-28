"""Service-level errors. Messages never contain protected order facts or connection data."""


class ServiceError(Exception):
    """Base class for Phase 3 service errors."""


class ActionNotFoundError(ServiceError):
    """The action does not exist or is not visible to the caller (indistinguishable)."""


class ApprovalNotFoundError(ServiceError):
    """The approval task does not exist."""


class ApprovalForbiddenError(ServiceError):
    """The caller is not a supervisor."""


class ApprovalConflictError(ServiceError):
    """The approval was already decided, or its action is no longer awaiting approval."""
