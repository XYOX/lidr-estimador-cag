"""Logfire setup: spans for the HTTP request, every graph node, DB queries and OpenAI calls.

Without a ``LOGFIRE_TOKEN`` nothing is sent anywhere (``if-token-present``). Set
``LOGFIRE_CONSOLE=true`` to print the span tree locally.
"""

from __future__ import annotations

import logfire
from fastapi import FastAPI

from app.config import get_settings


def configure_observability(app: FastAPI | None = None) -> None:
    """Configure Logfire; pass ``app`` to also trace its HTTP requests (omit it in scripts)."""
    settings = get_settings()
    logfire.configure(
        service_name="estimator",
        environment=settings.APP_ENV,
        send_to_logfire="if-token-present",
        console=logfire.ConsoleOptions(min_log_level="info") if settings.LOGFIRE_CONSOLE else False,
    )
    if app is not None:
        logfire.instrument_fastapi(app)
    logfire.instrument_asyncpg()
    logfire.instrument_httpx()  # the OpenAI SDK uses httpx: every model call becomes a child span
