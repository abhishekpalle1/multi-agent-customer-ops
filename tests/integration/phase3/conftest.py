"""Phase 3 integration fixtures (``TEST_DATABASE_URL`` only).

Non-destructive tests share one module-scoped connection whose outer transaction holds the
golden world and is **always rolled back**, so the shared test database never changes and
no row lock outlives a test module. Each test runs inside a SAVEPOINT that is rolled back
afterwards; services join that connection with ``join_transaction_mode="create_savepoint"``
so their commits become savepoint releases. If the test database already holds the exact
``p2-v1`` dataset (for example after ``seed-test``) the world reuses it; any other data
skips the tests rather than touching it.
"""

from collections.abc import Iterator

import pytest
from phase3_world import Phase3Services, build_services, insert_golden_world, joined_session_factory
from sqlalchemy import Connection, Engine, text
from sqlalchemy.orm import Session, sessionmaker

from support_ops.providers.fakes import FakeProviders
from support_ops.services.clock import FixedClock
from support_ops.synthetic.dataset import PreparedDataset, prepare_dataset
from support_ops.synthetic.dataset_config import SCENARIO_ANCHOR
from support_ops.synthetic.seeding import SeedError, SeedOutcome, owned_table_counts, seed_dataset


@pytest.fixture(scope="session")
def prepared() -> PreparedDataset:
    return prepare_dataset()


@pytest.fixture(scope="module")
def world(test_engine: Engine, prepared: PreparedDataset) -> Iterator[Connection]:
    connection = test_engine.connect()
    transaction = connection.begin()
    try:
        connection.execute(text("SET LOCAL lock_timeout = '30s'"))
        if any(owned_table_counts(connection).values()):
            try:
                if seed_dataset(connection, prepared) is not SeedOutcome.ALREADY_PRESENT:
                    pytest.fail("seed_dataset must not insert into a non-empty database")
            except SeedError as exc:
                pytest.skip(f"Test database holds other data: {exc}")
        else:
            insert_golden_world(connection, prepared.dataset)
        yield connection
    finally:
        transaction.rollback()
        connection.close()


@pytest.fixture
def db(world: Connection) -> Iterator[Connection]:
    savepoint = world.begin_nested()
    try:
        yield world
    finally:
        if savepoint.is_active:
            savepoint.rollback()


@pytest.fixture
def session_factory(db: Connection) -> sessionmaker[Session]:
    return joined_session_factory(db)


@pytest.fixture
def clock() -> FixedClock:
    return FixedClock(SCENARIO_ANCHOR)


@pytest.fixture
def fakes() -> FakeProviders:
    return FakeProviders()


@pytest.fixture
def services(
    session_factory: sessionmaker[Session], clock: FixedClock, fakes: FakeProviders
) -> Phase3Services:
    return build_services(session_factory, clock, fakes)
