"""
Audit Agent — writes immutable audit records using AuditDBTool.

Captures all agent outputs, the final decision, and metadata into
a persistent audit trail.
"""

from __future__ import annotations

import logging
from typing import Any

from app.models.schemas import GovernanceState, AuditRecord
from app.tools.audit_tool import AuditDBTool

logger = logging.getLogger(__name__)


class AuditAgent:
    """
    Creates an immutable audit record of the governance evaluation
    and persists it to the database (or in-memory fallback).
    """

    def __init__(self, tool: AuditDBTool | None = None) -> None:
        self._tool = tool or AuditDBTool()

    async def run(self, state: GovernanceState) -> GovernanceState:
        """Execute the audit agent and update state."""
        request = state.request
        if request is None:
            state.errors.append("AuditAgent: no request in state")
            return state

        # Build audit record
        audit = AuditRecord(
            request_id=state.request_id,
            user_id=request.user_id,
            prompt_hash=request.prompt_hash(),
            decision=state.decision.value if state.decision else "UNKNOWN",
            reason=state.reason,
        )

        # Collect agent outputs for audit trail
        agent_outputs: dict[str, Any] = {}
        if state.safety_output:
            agent_outputs["safety"] = state.safety_output.model_dump()
        if state.compliance_output:
            agent_outputs["compliance"] = state.compliance_output.model_dump()
        if state.cost_estimate:
            agent_outputs["cost"] = state.cost_estimate.model_dump()
        if state.policy_output:
            agent_outputs["policy"] = {
                "required_agents": state.policy_output.required_agents,
                "max_cost_usd": state.policy_output.max_cost_usd,
            }

        audit.agent_outputs = agent_outputs

        try:
            estimated_cost = 0.0
            if state.cost_estimate:
                estimated_cost = state.cost_estimate.estimated_cost_usd

            result = await self._tool.safe_execute({
                "audit_id": audit.audit_id,
                "request_id": audit.request_id,
                "user_id": audit.user_id,
                "prompt_hash": audit.prompt_hash,
                "agent_outputs": agent_outputs,
                "decision": audit.decision,
                "reason": audit.reason,
                "estimated_cost": estimated_cost,
            })

            audit.audit_id = result.get("audit_id", audit.audit_id)
            state.audit_record = audit

            logger.info(
                "AuditAgent: audit_id=%s, storage=%s",
                audit.audit_id,
                result.get("storage", "unknown"),
            )

        except Exception as exc:
            logger.exception("AuditAgent failed")
            state.errors.append(f"AuditAgent error: {exc}")
            state.audit_record = audit  # Keep the record even if storage fails

        return state
