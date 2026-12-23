"""SQLAlchemy engine and session helpers."""

from collections.abc import Generator
from functools import lru_cache

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import Session, sessionmaker

from backend.app.config import get_settings


def create_database_engine(database_url: str | None = None) -> Engine:
    """Create an engine from a URL or the DATABASE_URL environment setting."""
    resolved_url = database_url or get_settings().database_url
    if not resolved_url:
        raise RuntimeError("DATABASE_URL must be set before opening the database")

    options: dict[str, object] = {"pool_pre_ping": True}
    if resolved_url.startswith("sqlite"):
        options["connect_args"] = {"check_same_thread": False}

    engine = create_engine(resolved_url, **options)
    if resolved_url.startswith("sqlite"):
        @event.listens_for(engine, "connect")
        def _enable_sqlite_foreign_keys(dbapi_connection: object, _: object) -> None:
            cursor = dbapi_connection.cursor()  # type: ignore[attr-defined]
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    return engine


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Create a session factory bound to an engine."""
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    """Return the process-wide engine for the configured database URL."""
    return create_database_engine()


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency that yields and closes a database session."""
    session_factory = create_session_factory(get_engine())
    with session_factory() as session:
        yield session

