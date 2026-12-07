"""Lightweight SQLite schema upgrades for development (no Alembic)."""

from sqlalchemy import inspect, text
from sqlalchemy.engine import Engine


def _has_column(engine: Engine, table: str, column: str) -> bool:
    return column in {c["name"] for c in inspect(engine).get_columns(table)}


def apply_sqlite_migrations(engine: Engine) -> None:
    if not str(engine.url).startswith("sqlite"):
        return
    with engine.begin() as conn:
        if not _has_column(engine, "projects", "model_id"):
            conn.execute(text("ALTER TABLE projects ADD COLUMN model_id VARCHAR(36)"))
        if not _has_column(engine, "projects", "local_model_path"):
            conn.execute(text("ALTER TABLE projects ADD COLUMN local_model_path TEXT"))
        if not _has_column(engine, "projects", "check_requested_at"):
            conn.execute(text("ALTER TABLE projects ADD COLUMN check_requested_at DATETIME"))
        if not _has_column(engine, "projects", "last_check_json"):
            conn.execute(text("ALTER TABLE projects ADD COLUMN last_check_json JSON"))
        if not _has_column(engine, "projects", "agent_connected_at"):
            conn.execute(text("ALTER TABLE projects ADD COLUMN agent_connected_at DATETIME"))
        if not _has_column(engine, "monitoring_windows", "performance_json"):
            conn.execute(text("ALTER TABLE monitoring_windows ADD COLUMN performance_json JSON"))
        _relax_activity_details_nullability(conn)


def _relax_activity_details_nullability(conn) -> None:
    """Existing databases created details_json as NOT NULL, while inserts omit it."""
    row = conn.execute(text("SELECT sql FROM sqlite_master WHERE type='table' AND name='activity_events'")).scalar()
    if not row or "details_json JSON NOT NULL" not in row:
        return
    conn.execute(
        text(
            """
            CREATE TABLE activity_events_new (
                id INTEGER NOT NULL PRIMARY KEY,
                project_id INTEGER NOT NULL,
                kind VARCHAR(80) NOT NULL,
                message TEXT NOT NULL,
                details_json JSON,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL,
                FOREIGN KEY(project_id) REFERENCES projects (id)
            )
            """
        )
    )
    conn.execute(
        text(
            """
            INSERT INTO activity_events_new (id, project_id, kind, message, details_json, created_at)
            SELECT id, project_id, kind, message, details_json, created_at FROM activity_events
            """
        )
    )
    conn.execute(text("DROP TABLE activity_events"))
    conn.execute(text("ALTER TABLE activity_events_new RENAME TO activity_events"))
    conn.execute(text("CREATE INDEX IF NOT EXISTS ix_activity_events_project_id ON activity_events (project_id)"))
