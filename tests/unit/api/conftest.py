import pytest

from support_ops.config import Settings
from support_ops.db import session


@pytest.fixture(autouse=True)
def _no_application_database(monkeypatch: pytest.MonkeyPatch) -> None:
    """API unit tests never resolve ``DATABASE_URL`` from ``.env``: any engine lookup sees
    empty settings and fails closed instead of connecting."""
    session.get_engine.cache_clear()
    monkeypatch.setattr(session, "get_settings", lambda: Settings(_env_file=None))  # type: ignore[call-arg]
