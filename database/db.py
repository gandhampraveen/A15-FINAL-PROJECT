"""SQLAlchemy engine, connection pooling, health checks, and automatic migrations."""

from contextlib import contextmanager
from typing import Tuple

from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.orm import declarative_base, sessionmaker

from config import ADMIN_EMAILS, DATABASE_URL

_is_sqlite = DATABASE_URL.startswith("sqlite")

_engine_kwargs = {
    "pool_pre_ping": True,
    "future": True,
}
if _is_sqlite:
    _engine_kwargs["connect_args"] = {"check_same_thread": False}
else:
    _engine_kwargs.update({
        "pool_size": 5,
        "max_overflow": 10,
        "pool_timeout": 30,
        "pool_recycle": 1800,
    })

engine = create_engine(DATABASE_URL, **_engine_kwargs)

if _is_sqlite:
    @event.listens_for(engine, "connect")
    def _set_sqlite_pragma(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
    expire_on_commit=False,
)

Base = declarative_base()


@contextmanager
def get_session():
    """Provide a transactional scope around database operations."""
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def check_db_health() -> Tuple[bool, str]:
    """Verify live database connectivity."""
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        dialect = engine.dialect.name
        return True, f"Connected ({dialect})"
    except Exception as exc:
        return False, f"Database health check failed: {exc}"


def _ensure_column(conn, table_name: str, col_name: str, col_ddl: str) -> None:
    insp = inspect(conn)
    if not insp.has_table(table_name):
        return
    existing_cols = {c["name"] for c in insp.get_columns(table_name)}
    if col_name not in existing_cols:
        conn.execute(text(f'ALTER TABLE "{table_name}" ADD COLUMN {col_name} {col_ddl}'))


def init_db() -> None:
    """Create all tables and apply non-destructive forward migrations."""
    import database.models  # noqa: F401
    Base.metadata.create_all(bind=engine)

    # Non-destructive column migrations for existing deployments
    with engine.begin() as conn:
        _ensure_column(conn, "Users", "failed_login_attempts", "INTEGER NOT NULL DEFAULT 0")
        _ensure_column(conn, "Users", "locked_until", "TIMESTAMP NULL")
        _ensure_column(conn, "Users", "last_logout_at", "TIMESTAMP NULL")
        _ensure_column(conn, "Uploaded_Papers", "file_bytes", "BLOB NULL" if _is_sqlite else "BYTEA NULL")

        # Ensure configured admin emails carry Admin role
        if ADMIN_EMAILS:
            for admin_email in ADMIN_EMAILS:
                conn.execute(
                    text('UPDATE "Users" SET role = :role WHERE LOWER(email) = :email'),
                    {"role": "Admin", "email": admin_email},
                )
