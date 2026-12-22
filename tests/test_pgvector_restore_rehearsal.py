"""Keep the isolated restore rehearsal aligned with the runtime migrations."""

import re

from scripts.rehearse_pgvector_restore import MIGRATIONS, ROOT


def test_rehearsal_applies_all_default_runtime_migrations_in_order() -> None:
    migration_script = (ROOT / "scripts/migrate_ai_runtime_schema.sh").read_text(
        encoding="utf-8"
    )
    referenced = re.findall(
        r"app/db/migrations/([0-9_]+[a-z_]+\.sql)", migration_script
    )
    assert [name for name in referenced if not name.startswith("002_")] == list(
        MIGRATIONS
    )
    assert all((ROOT / "app/db/migrations" / name).is_file() for name in MIGRATIONS)
