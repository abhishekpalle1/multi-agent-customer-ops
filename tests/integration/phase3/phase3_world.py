"""Helpers for the Phase 3 PostgreSQL integration tests."""

from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from sqlalchemy import Connection, func, insert, select, text
from sqlalchemy.orm import Session, sessionmaker

from support_ops.db.schema import Base
from support_ops.domain.actions import ProposedAction
from support_ops.domain.enums import Role
from support_ops.domain.models import AuthContext
from support_ops.providers.fakes import FakeProviders
from support_ops.services.action_authorization_service import ActionAuthorizationService
from support_ops.services.action_execution_service import ActionExecutionService
from support_ops.services.approval_service import ApprovalService
from support_ops.services.clock import FixedClock
from support_ops.services.ids import SequentialIdGenerator
from support_ops.services.reconciliation_service import ReconciliationService
from support_ops.synthetic.authorization_expectations import proposal_for
from support_ops.synthetic.dataset import PreparedDataset
from support_ops.synthetic.manifest import ManifestScenario
from support_ops.synthetic.records import SyntheticDataset, record_values

CUSTOMER = AuthContext(role=Role.CUSTOMER, customer_id="CUST-10")
OTHER_CUSTOMER = AuthContext(role=Role.CUSTOMER, customer_id="CUST-20")
SUPERVISOR = AuthContext(role=Role.SUPERVISOR, supervisor_id="SUP-1")

OPERATIONAL_TABLES = (
    "cases",
    "actions",
    "action_items",
    "action_policy_references",
    "action_triggered_rules",
    "approvals",
    "returns",
    "return_items",
    "replacements",
    "replacement_items",
    "audit_log",
    "outbox",
)


def golden_tables(dataset: SyntheticDataset) -> dict[str, list[dict[str, object]]]:
    """Only the golden world (two customers, nine products, 25 orders): fast to insert."""
    orders = dataset.golden_order_ids
    golden_products = {p.product_id for p in dataset.products if "GOLDEN" in p.product_id}
    keep: dict[str, Iterable[Any]] = {
        "customers": [c for c in dataset.customers if c.customer_id in {"CUST-10", "CUST-20"}],
        "products": [p for p in dataset.products if p.product_id in golden_products],
        "inventory": [i for i in dataset.inventory if i.product_id in golden_products],
        "orders": [o for o in dataset.orders if o.order_id in orders],
        "order_items": [i for i in dataset.order_items if i.order_id in orders],
        "shipments": [s for s in dataset.shipments if s.order_id in orders],
        "payments": [p for p in dataset.payments if p.order_id in orders],
        "refunds": [r for r in dataset.refunds if r.order_id in orders],
        "refund_items": [r for r in dataset.refund_items if r.order_id in orders],
    }
    return {name: [record_values(r) for r in records] for name, records in keep.items()}


def insert_golden_world(connection: Connection, dataset: SyntheticDataset) -> None:
    for name, rows in golden_tables(dataset).items():
        if rows:
            connection.execute(insert(Base.metadata.tables[name]), rows)


def joined_session_factory(connection: Connection) -> sessionmaker[Session]:
    """Sessions whose ``begin()``/commit become SAVEPOINT/RELEASE on ``connection``."""
    return sessionmaker(
        bind=connection, join_transaction_mode="create_savepoint", expire_on_commit=False
    )


@dataclass
class Phase3Services:
    authorization: ActionAuthorizationService
    approvals: ApprovalService
    execution: ActionExecutionService
    reconciliation: ReconciliationService
    clock: FixedClock
    fakes: FakeProviders


def build_services(
    factory: sessionmaker[Session], clock: FixedClock, fakes: FakeProviders, prefix: str = "T"
) -> Phase3Services:
    providers = fakes.as_providers()
    return Phase3Services(
        authorization=ActionAuthorizationService(
            factory, clock=clock, ids=SequentialIdGenerator(prefix)
        ),
        approvals=ApprovalService(factory, clock=clock),
        execution=ActionExecutionService(factory, clock=clock, providers=providers),
        reconciliation=ReconciliationService(factory, clock=clock, providers=providers),
        clock=clock,
        fakes=fakes,
    )


def scenario(prepared: PreparedDataset, scenario_id: str) -> ManifestScenario:
    return next(s for s in prepared.manifest.scenarios if s.scenario_id == scenario_id)


def golden_proposal(prepared: PreparedDataset, scenario_id: str) -> ProposedAction:
    return proposal_for(scenario(prepared, scenario_id))


def count(connection: Connection, table: str, **where: object) -> int:
    statement = select(func.count()).select_from(Base.metadata.tables[table])
    for column, value in where.items():
        statement = statement.where(Base.metadata.tables[table].c[column] == value)
    return int(connection.execute(statement).scalar_one())


def row(connection: Connection, sql: str, **params: object) -> Any:
    return connection.execute(text(sql), params).one()


def scalar(connection: Connection, sql: str, **params: object) -> Any:
    return connection.execute(text(sql), params).scalar()


def money(value: str) -> Decimal:
    return Decimal(value)
