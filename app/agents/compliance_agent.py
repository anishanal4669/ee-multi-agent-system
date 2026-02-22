"""
Compliance Agent — detects and masks PII using PresidioTool.

Identifies personal data (email, phone, credit card, SSN, etc.) and
applies masking when PII is found.
"""

from __future__ import annotations

import logging

from app.models.schemas import GovernanceState, ComplianceOutput
from app.tools.presidio_tool import PresidioTool

logger = logging.getLogger(__name__)


class ComplianceAgent:
    """
    Detects PII in the prompt and determines whether masking is needed.
    """

    def __init__(self, tool: PresidioTool | None = None) -> None:
        self._tool = tool or PresidioTool()

    async def run(self, state: GovernanceState) -> GovernanceState:
        """Execute the compliance agent and update state."""
        request = state.request
        if request is None:
            state.errors.append("ComplianceAgent: no request in state")
            return state

        # Get compliance config from policy metadata
        compliance_config = {}
        if state.policy_output and state.policy_output.metadata:
            compliance_config = state.policy_output.metadata.get("compliance_config", {})

        try:
            result = await self._tool.safe_execute({
                "prompt": request.prompt,
                "pii_entities": compliance_config.get(
                    "pii_entities",
                    ["PERSON", "EMAIL_ADDRESS", "PHONE_NUMBER", "CREDIT_CARD", "US_SSN"],
                ),
                "masking_placeholder": compliance_config.get("masking_placeholder", "<REDACTED>"),
                "masking_strategy": compliance_config.get("masking_strategy", "replace"),
            })

            state.compliance_output = ComplianceOutput(
                pii_detected=result["pii_detected"],
                pii_entities=result["pii_entities"],
                action=result["action"],
                masked_prompt=result.get("masked_prompt"),
            )

            logger.info(
                "ComplianceAgent: pii_detected=%s, entities=%d, action=%s",
                state.compliance_output.pii_detected,
                len(state.compliance_output.pii_entities),
                state.compliance_output.action,
            )

        except Exception as exc:
            logger.exception("ComplianceAgent failed")
            state.errors.append(f"ComplianceAgent error: {exc}")
            state.compliance_output = ComplianceOutput(
                pii_detected=False,
                action="none",
            )

        return state
