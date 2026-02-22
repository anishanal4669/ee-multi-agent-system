"""
AuditDBTool — writes immutable audit records to PostgreSQL.

Uses SQLAlchemy async engine. Falls back to in-memory storage when
the database is unavailable (e.g., during testing).
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any

from app.tools.base_tool import BaseTool

logger = logging.getLogger(__name__)

# Try SQLAlchemy async imports
try:
    from sqlalchemy import Column, String, Text, DateTime, Float
    from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
    from sqlalchemy.orm import sessionmaker, declarative_base

    SQLALCHEMY_AVAILABLE = True
except ImportError:
    SQLALCHEMY_AVAILABLE = False
    logger.warning("SQLAlchemy not installed — audit records stored in-memory only")


if SQLALCHEMY_AVAILABLE:
    Base = declarative_base()

    class AuditRecordDB(Base):  # type: ignore[misc]
        """SQLAlchemy model for audit records."""
        __tablename__ = "audit_records"

        audit_id = Column(String(50), primary_key=True)
        request_id = Column(String(100), nullable=False, index=True)
        timestamp = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
        user_id = Column(String(100), nullable=False)
        prompt_hash = Column(String(64), nullable=False)
        agent_outputs = Column(Text, nullable=True)
        decision = Column(String(10), nullable=False)
        reason = Column(Text, nullable=True)
        estimated_cost = Column(Float, nullable=True)


class AuditDBTool(BaseTool):
    """Writes immutable governance audit records."""

    name: str = "audit_db"

    def __init__(self, database_url: str | None = None) -> None:
        self._database_url = database_url
        self._engine: Any = None
        self._session_factory: Any = None
        self._in_memory_store: list[dict[str, Any]] = []
        self._initialised = False

    async def _init_db(self) -> None:
        """Lazy-initialise database engine and create tables."""
        if self._initialised:
            return

        if SQLALCHEMY_AVAILABLE and self._database_url:
            try:
                self._engine = create_async_engine(self._database_url, echo=False)
                self._session_factory = sessionmaker(
                    self._engine, class_=AsyncSession, expire_on_commit=False,
                )
                async with self._engine.begin() as conn:
                    await conn.run_sync(Base.metadata.create_all)
                self._initialised = True
                logger.info("Audit database initialised: %s", self._database_url)
            except Exception as exc:
                logger.warning("Database init failed, using in-memory fallback: %s", exc)
                self._engine = None
                self._initialised = True
        else:
            self._initialised = True
            logger.info("Audit tool using in-memory storage")

    async def execute(self, input_data: dict[str, Any]) -> dict[str, Any]:
        """
        Write an audit record.

        Input:
            audit_id: str
            request_id: str
            user_id: str
            prompt_hash: str
            agent_outputs: dict
            decision: str
            reason: str
            estimated_cost: float

        Returns:
            audit_id: str
            stored: bool
            storage: str   — "database" | "in-memory"
        """
        await self._init_db()

        audit_id = input_data.get("audit_id", "")
        record = {
            "audit_id": audit_id,
            "request_id": input_data.get("request_id", ""),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "user_id": input_data.get("user_id", ""),
            "prompt_hash": input_data.get("prompt_hash", ""),
            "agent_outputs": json.dumps(input_data.get("agent_outputs", {})),
            "decision": input_data.get("decision", ""),
            "reason": input_data.get("reason", ""),
            "estimated_cost": input_data.get("estimated_cost", 0.0),
        }

        storage = "in-memory"

        if self._engine and SQLALCHEMY_AVAILABLE:
            try:
                async with self._session_factory() as session:
                    db_record = AuditRecordDB(
                        audit_id=record["audit_id"],
                        request_id=record["request_id"],
                        user_id=record["user_id"],
                        prompt_hash=record["prompt_hash"],
                        agent_outputs=record["agent_outputs"],
                        decision=record["decision"],
                        reason=record["reason"],
                        estimated_cost=record["estimated_cost"],
                    )
                    session.add(db_record)
                    await session.commit()
                    storage = "database"
                    logger.info("Audit record %s written to database", audit_id)
            except Exception as exc:
                logger.warning("Database write failed, falling back to in-memory: %s", exc)
                self._in_memory_store.append(record)
        else:
            self._in_memory_store.append(record)

        return {
            "audit_id": audit_id,
            "stored": True,
            "storage": storage,
        }

    def get_in_memory_records(self) -> list[dict[str, Any]]:
        """Return in-memory audit records (used in testing)."""
        return list(self._in_memory_store)
