"""Alembic helpers shared by the integration fixtures and migration tests."""

from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import Connection, Engine, text

REPO_ROOT = Path(__file__).resolve().parents[2]
PHASE_0_REVISION = "0001_enable_pgvector"
PHASE_1_REVISION = "0002_create_domain_schema"
PHASE_3_REVISION = "0003_action_execution_controls"
PHASE_4_REVISION = "0004_policy_retrieval"
HEAD_REVISION = PHASE_4_REVISION

_POLICY_CORPUS_COUNTS = {
    "policy_docs": "SELECT count(*) FROM policy_docs",
    "policy_chunks": "SELECT count(*) FROM policy_chunks",
    "policy_chunk_embeddings": "SELECT count(*) FROM policy_chunk_embeddings",
}


def policy_corpus_row_count(engine: Engine) -> int:
    """Rows in the policy-corpus tables that exist. Migration ``0004`` refuses to downgrade
    while any exist, so destructive migration tests skip instead of deleting them."""
    total = 0
    with engine.connect() as connection:
        for table, statement in _POLICY_CORPUS_COUNTS.items():
            if connection.execute(text("SELECT to_regclass(:t)"), {"t": table}).scalar():
                total += int(connection.execute(text(statement)).scalar_one())
    return total


def alembic_config(connection: Connection | None = None) -> Config:
    config = Config(str(REPO_ROOT / "alembic.ini"))
    config.attributes["configure_logger"] = False
    if connection is not None:
        config.attributes["connection"] = connection
    return config


def migrate(engine: Engine, direction: str, revision: str) -> None:
    """Run an Alembic upgrade/downgrade against ``engine`` in one transaction."""
    with engine.begin() as connection:
        getattr(command, direction)(alembic_config(connection), revision)


def current_revision(engine: Engine) -> str | None:
    with engine.connect() as connection:
        return connection.execute(text("SELECT version_num FROM alembic_version")).scalar()
