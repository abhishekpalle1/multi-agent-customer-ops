"""Service-level errors. Messages never contain protected order facts or connection data."""


class ServiceError(Exception):
    """Base class for Phase 3 service errors."""


class ActionNotFoundError(ServiceError):
    """The action does not exist or is not visible to the caller (indistinguishable)."""


class OrderNotFoundError(ServiceError):
    """The order does not exist or is not visible to the caller (indistinguishable)."""


class CaseNotFoundError(ServiceError):
    """The case does not exist or is not visible to the caller (indistinguishable)."""


class ApprovalNotFoundError(ServiceError):
    """The approval task does not exist."""


class ApprovalForbiddenError(ServiceError):
    """The caller is not a supervisor."""


class ApprovalConflictError(ServiceError):
    """The approval was already decided, or its action is no longer awaiting approval."""


class EscalationRejectedError(ServiceError):
    """Escalation cannot be applied to the selected case context."""
