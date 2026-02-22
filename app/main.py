"""
FastAPI application entry point for the ee-multi-agent-system.

Configures:
- Structured JSON logging
- Request ID correlation middleware
- Governance graph initialisation
- API routing
"""

from __future__ import annotations

import logging
import sys
import time
import uuid
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router as governance_router
from app.config.settings import settings
from app.planner.governance_graph import create_governance_graph


# ---------------------------------------------------------------------------
# Logging configuration
# ---------------------------------------------------------------------------

def configure_logging() -> None:
    """Set up structured JSON-style logging."""
    log_format = (
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    )
    logging.basicConfig(
        level=logging.DEBUG if settings.debug else logging.INFO,
        format=log_format,
        stream=sys.stdout,
    )
    # Quieten noisy libraries
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
    logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)


configure_logging()
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Lifespan (startup / shutdown)
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialise and tear down application resources."""
    logger.info("Starting %s v%s", settings.service_name, settings.service_version)

    # Build the governance graph
    graph = create_governance_graph(
        policy_config_path=settings.policy_config_path,
        database_url=settings.database_url,
    )
    app.state.governance_graph = graph
    logger.info("Governance graph initialised")

    yield

    logger.info("Shutting down %s", settings.service_name)


# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Enterprise AI Governance Multi-Agent System",
    description=(
        "Production-grade governance layer that evaluates AI prompts "
        "through a multi-agent workflow using LangGraph."
    ),
    version=settings.service_version,
    lifespan=lifespan,
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Middleware: Request ID correlation + logging
# ---------------------------------------------------------------------------

@app.middleware("http")
async def request_id_middleware(request: Request, call_next) -> Response:
    """Inject a unique request ID and log request/response."""
    request_id = request.headers.get("X-Request-ID", uuid.uuid4().hex)
    request.state.request_id = request_id

    start = time.monotonic()
    logger.info(
        "→ %s %s [request_id=%s]",
        request.method,
        request.url.path,
        request_id,
    )

    response: Response = await call_next(request)

    elapsed = time.monotonic() - start
    response.headers["X-Request-ID"] = request_id
    logger.info(
        "← %s %s %d [%.1fms] [request_id=%s]",
        request.method,
        request.url.path,
        response.status_code,
        elapsed * 1000,
        request_id,
    )

    return response


# ---------------------------------------------------------------------------
# Register routers
# ---------------------------------------------------------------------------

app.include_router(governance_router)


# ---------------------------------------------------------------------------
# Root
# ---------------------------------------------------------------------------

@app.get("/")
async def root():
    return {
        "service": settings.service_name,
        "version": settings.service_version,
        "docs": "/docs",
    }
