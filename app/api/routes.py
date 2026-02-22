"""
API routes for the ee-multi-agent-system governance service.
"""

from __future__ import annotations

import logging
import time
import uuid
from typing import Any

from fastapi import APIRouter, Request, HTTPException

from app.models.schemas import (
    GovernanceRequest,
    GovernanceResponse,
    GovernanceDecision,
)
from app.planner.governance_graph import GovernanceGraphBuilder

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/governance", tags=["governance"])


def _get_graph(request: Request) -> GovernanceGraphBuilder:
    """Retrieve the governance graph from app state."""
    graph = getattr(request.app.state, "governance_graph", None)
    if graph is None:
        raise HTTPException(status_code=503, detail="Governance graph not initialised")
    return graph


@router.post("/evaluate", response_model=GovernanceResponse)
async def evaluate_prompt(
    governance_request: GovernanceRequest,
    request: Request,
) -> GovernanceResponse:
    """
    Evaluate a prompt through the multi-agent governance workflow.

    This endpoint:
    1. Receives a prompt from the AI Gateway
    2. Runs it through Policy → Safety/Compliance/Cost → Decision → Audit
    3. Returns ALLOW, MODIFY, or BLOCK with audit trail
    """
    request_id = request.state.request_id if hasattr(request.state, "request_id") else uuid.uuid4().hex
    start_time = time.monotonic()

    logger.info(
        "Governance evaluation started",
        extra={
            "request_id": request_id,
            "user_id": governance_request.user_id,
            "model": governance_request.model,
            "environment": governance_request.environment.value,
        },
    )

    try:
        graph = _get_graph(request)
        state = await graph.evaluate(governance_request)

        elapsed = time.monotonic() - start_time

        audit_id = ""
        if state.audit_record:
            audit_id = state.audit_record.audit_id

        response = GovernanceResponse(
            decision=state.decision or GovernanceDecision.ALLOW,
            reason=state.reason,
            audit_id=audit_id,
            modified_prompt=state.modified_prompt,
            metadata={
                "request_id": state.request_id,
                "elapsed_ms": round(elapsed * 1000, 2),
                "errors": state.errors if state.errors else None,
            },
        )

        logger.info(
            "Governance evaluation completed",
            extra={
                "request_id": request_id,
                "decision": response.decision.value,
                "audit_id": response.audit_id,
                "elapsed_ms": response.metadata.get("elapsed_ms"),
            },
        )

        return response

    except Exception as exc:
        logger.exception("Governance evaluation failed", extra={"request_id": request_id})
        raise HTTPException(status_code=500, detail=f"Governance evaluation failed: {exc}") from exc


@router.get("/health")
async def health_check() -> dict[str, Any]:
    """Health check endpoint."""
    from app.config.settings import settings

    return {
        "status": "healthy",
        "service": settings.service_name,
        "version": settings.service_version,
    }
