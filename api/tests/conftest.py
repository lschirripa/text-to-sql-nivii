"""Shared test configuration and path setup.

Ensures the api/ directory is importable from tests so that
`import main`, `import prompts`, etc. resolve correctly
regardless of where pytest is invoked.
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# Add the api/ directory to the import path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# ---------------------------------------------------------------------------
# Schema cache seed — autouse so every test sees a populated schema cache
# ---------------------------------------------------------------------------

_FAKE_SCHEMA_DDL = (
    "CREATE TABLE orders (\n"
    "    id INTEGER NOT NULL,\n"
    "    total NUMERIC NOT NULL\n"
    ");  -- 100 rows"
)


@pytest.fixture(autouse=True)
def seed_schema_cache():
    """Seed the schema_inspector module-level cache with a fake schema.

    This ensures that any test calling get_schema() directly (e.g. unit tests
    for _generate_sql and _retry_sql_generation) does not raise RuntimeError.
    TestClient-based tests override this via their own ``client`` fixture patches.
    """
    fake_schema = MagicMock()
    fake_schema.ddl_text = _FAKE_SCHEMA_DDL
    fake_schema.table_names = ["orders"]
    fake_schema.tables = [MagicMock()]

    with patch("main.get_schema", return_value=fake_schema):
        yield
