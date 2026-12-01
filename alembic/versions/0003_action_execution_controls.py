"""Phase 3 action execution controls.

Revision ID: 0003_action_execution_controls
Revises: 0002_create_domain_schema
Create Date: 2026-11-28

Hand-written and frozen like ``0002``: enum value lists are literal copies of the Python
enums at this revision. Adds to ``actions`` the authorized calculation (``currency``,
``shipping_amount``), the semantic fingerprint and its partial unique index, the
one-in-flight-action-per-order partial unique index, provider operation identity and
outcome columns, reconciliation bookkeeping, and the authorization policy version; adds
``action_items.amount``; relaxes the refund-amount CHECK so ``proposed``/``denied`` refunds
may have no amount; and makes ``audit_log`` append-only with a row-level trigger.

The upgrade refuses to run while ``actions`` has rows, because the semantic fingerprint of
an existing action cannot be reconstructed. Phase 2 databases have no actions. The
downgrade reverses every change and never touches the ``vector`` extension or the refund
ledger triggers owned by ``0002``.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0003_action_execution_controls"
down_revision: str | None = "0002_create_domain_schema"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

CURRENCY = ("USD",)
PROVIDER_OPERATION = ("payment_refund", "return_label", "replacement_shipment")
PROVIDER_DIAGNOSTIC = (
    "timeout",
    "indeterminate_error",
    "result_mismatch",
    "persistence_failed",
    "stale_execution",
    "invalid_request",
    "rate_limited",
    "unavailable",
    "fenced",
)
FAILURE_CODE = ("precondition_failed", "provider_rejected", "provider_not_committed")
SHA256_REGEX = "^[0-9a-f]{64}$"

AUDIT_FUNCTION = "reject_audit_log_mutation"
AUDIT_TRIGGER = "trg_audit_log_append_only"

OLD_REFUND_AMOUNT_CHECK = "action_type <> 'refund' OR (amount IS NOT NULL AND amount > 0)"
NEW_REFUND_AMOUNT_CHECK = (
    "action_type <> 'refund' OR status IN ('proposed', 'denied') "
    "OR (amount IS NOT NULL AND amount > 0)"
)

FINGERPRINT_INDEX = "uq_actions_semantic_fingerprint_active"
IN_FLIGHT_INDEX = "uq_actions_order_id_in_flight"


def _new_action_columns() -> tuple[sa.Column[object], ...]:
    return (
        sa.Column("semantic_fingerprint", sa.String(64), nullable=False),
        sa.Column("currency", sa.String(3), nullable=True),
        sa.Column("shipping_amount", sa.Numeric(12, 2), nullable=True),
        sa.Column("authorization_policy_version", sa.String(64), nullable=True),
        sa.Column("provider_operation", sa.String(32), nullable=True),
        sa.Column("provider_reference", sa.String(128), nullable=True),
        sa.Column("provider_diagnostic", sa.String(32), nullable=True),
        sa.Column("failure_code", sa.String(32), nullable=True),
        sa.Column(
            "reconciliation_attempts", sa.Integer(), nullable=False, server_default=sa.text("0")
        ),
        sa.Column("last_reconciled_at", sa.DateTime(timezone=True), nullable=True),
    )


def _in(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN ({', '.join(repr(value) for value in values)})"


NEW_ACTION_CHECKS: tuple[tuple[str, str], ...] = (
    ("semantic_fingerprint_format", f"semantic_fingerprint ~ '{SHA256_REGEX}'"),
    ("currency", _in("currency", CURRENCY)),
    ("currency_matches_amount", "(amount IS NULL) = (currency IS NULL)"),
    (
        "shipping_amount_within_amount",
        "shipping_amount IS NULL OR (amount IS NOT NULL "
        "AND shipping_amount >= 0 AND shipping_amount <= amount)",
    ),
    (
        "policy_version_matches_decision",
        "(authorization_decision IS NULL) = (authorization_policy_version IS NULL)",
    ),
    ("authorization_policy_version_not_blank", "btrim(authorization_policy_version) <> ''"),
    ("provider_operation", _in("provider_operation", PROVIDER_OPERATION)),
    (
        "provider_operation_matches_status",
        "status NOT IN ('executing', 'unknown', 'succeeded') OR provider_operation IS NOT NULL",
    ),
    (
        "provider_reference_matches_status",
        "(status = 'succeeded') = (provider_reference IS NOT NULL)",
    ),
    ("provider_reference_not_blank", "btrim(provider_reference) <> ''"),
    ("provider_diagnostic", _in("provider_diagnostic", PROVIDER_DIAGNOSTIC)),
    (
        "unknown_requires_provider_diagnostic",
        "status <> 'unknown' OR provider_diagnostic IS NOT NULL",
    ),
    ("failure_code", _in("failure_code", FAILURE_CODE)),
    ("failure_code_matches_status", "(status = 'failed') = (failure_code IS NOT NULL)"),
    ("reconciliation_attempts_non_negative", "reconciliation_attempts >= 0"),
    (
        "last_reconciled_at_matches_attempts",
        "(reconciliation_attempts = 0) = (last_reconciled_at IS NULL)",
    ),
)


def _ck(table: str, name: str) -> str:
    return op.f(f"ck_{table}_{name}")


def upgrade() -> None:
    op.execute(
        """
        DO $$
        BEGIN
            IF EXISTS (SELECT 1 FROM actions) THEN
                RAISE EXCEPTION USING
                    MESSAGE = 'migration 0003 requires an empty actions table',
                    ERRCODE = 'object_not_in_prerequisite_state';
            END IF;
        END
        $$
        """
    )
    for column in _new_action_columns():
        op.add_column("actions", column)

    op.drop_constraint(_ck("actions", "refund_requires_positive_amount"), "actions", "check")
    op.create_check_constraint(
        _ck("actions", "refund_requires_positive_amount"), "actions", NEW_REFUND_AMOUNT_CHECK
    )
    for name, condition in NEW_ACTION_CHECKS:
        op.create_check_constraint(_ck("actions", name), "actions", condition)

    op.create_index(
        op.f(FINGERPRINT_INDEX),
        "actions",
        ["semantic_fingerprint"],
        unique=True,
        postgresql_where=sa.text("status NOT IN ('denied', 'failed')"),
    )
    op.create_index(
        op.f(IN_FLIGHT_INDEX),
        "actions",
        ["order_id"],
        unique=True,
        postgresql_where=sa.text("status IN ('executing', 'unknown')"),
    )

    op.add_column("action_items", sa.Column("amount", sa.Numeric(12, 2), nullable=True))
    op.create_check_constraint(
        _ck("action_items", "amount_non_negative"),
        "action_items",
        "amount IS NULL OR amount >= 0",
    )

    # Row-level only: TRUNCATE by a guarded reset still works. The message names only the
    # table and operation, never row contents.
    op.execute(
        f"""
        CREATE FUNCTION {AUDIT_FUNCTION}() RETURNS trigger
        LANGUAGE plpgsql
        AS $$
        BEGIN
            RAISE EXCEPTION USING
                MESSAGE = 'audit table ' || TG_TABLE_NAME
                    || ' is append-only; ' || TG_OP || ' is not permitted',
                ERRCODE = 'integrity_constraint_violation';
        END;
        $$
        """
    )
    op.execute(
        f"CREATE TRIGGER {AUDIT_TRIGGER} BEFORE UPDATE OR DELETE ON audit_log "
        f"FOR EACH ROW EXECUTE FUNCTION {AUDIT_FUNCTION}()"
    )


def downgrade() -> None:
    op.execute(f"DROP TRIGGER IF EXISTS {AUDIT_TRIGGER} ON audit_log")
    op.execute(f"DROP FUNCTION IF EXISTS {AUDIT_FUNCTION}()")

    op.drop_constraint(_ck("action_items", "amount_non_negative"), "action_items", "check")
    op.drop_column("action_items", "amount")

    op.drop_index(op.f(IN_FLIGHT_INDEX), table_name="actions")
    op.drop_index(op.f(FINGERPRINT_INDEX), table_name="actions")
    for name, _ in reversed(NEW_ACTION_CHECKS):
        op.drop_constraint(_ck("actions", name), "actions", "check")
    op.drop_constraint(_ck("actions", "refund_requires_positive_amount"), "actions", "check")
    op.create_check_constraint(
        _ck("actions", "refund_requires_positive_amount"), "actions", OLD_REFUND_AMOUNT_CHECK
    )
    for column in reversed(_new_action_columns()):
        op.drop_column("actions", column.name)
