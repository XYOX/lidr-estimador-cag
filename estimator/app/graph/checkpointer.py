"""LangGraph checkpointer on the project's own PostgreSQL (the one that already holds pgvector).

The async saver matches the async stack of the service. It creates its own tables
(``checkpoints``, ``checkpoint_blobs``, ``checkpoint_writes``, ``checkpoint_migrations``) on the
first ``setup()`` and lives next to the embeddings tables; Alembic ignores them (see env.py).
The connection pool is opened lazily on the first estimation and closed at shutdown.
"""

from __future__ import annotations

import asyncio

import structlog
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from app.config import get_settings

log = structlog.get_logger()

_pool: AsyncConnectionPool | None = None
_saver: AsyncPostgresSaver | None = None
_lock = asyncio.Lock()


def checkpointer_conninfo() -> str:
    """psycopg takes a plain libpq URL, not the SQLAlchemy ``postgresql+asyncpg`` one."""
    return get_settings().DATABASE_URL.replace("postgresql+asyncpg://", "postgresql://", 1)


async def get_checkpointer() -> AsyncPostgresSaver:
    global _pool, _saver
    async with _lock:
        if _saver is None:
            pool = AsyncConnectionPool(
                checkpointer_conninfo(),
                min_size=1,
                max_size=5,
                # Settings the saver requires: autocommit DDL/writes, dict rows, no prepared statements.
                kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
                open=False,
            )
            await pool.open()
            saver = AsyncPostgresSaver(pool)
            await saver.setup()  # idempotent: creates the checkpoint tables on first run
            _pool, _saver = pool, saver
            log.info("checkpointer_ready")
        return _saver


async def close_checkpointer() -> None:
    global _pool, _saver
    async with _lock:
        if _pool is not None:
            await _pool.close()
        _pool, _saver = None, None
