"""
Policy Agent — determines which governance checks must run.

Reads governance policies via the PolicyLoaderTool and builds an
execution plan for the orchestrator.
"""

from __future__ import annotations

import logging

from app.models.schemas import GovernanceState, PolicyOutput
from app.tools.policy_tool import PolicyLoaderTool

logger = logging.getLogger(__name__)


class PolicyAgent:
    """
    Evaluates the request context against governance policies
    and outputs an execution plan listing required agents.
    """

    def __init__(self, tool: PolicyLoaderTool | None = None) -> None:
        self._tool = tool or PolicyLoaderTool()

    async def run(self, state: GovernanceState) -> GovernanceState:
        """Execute the policy agent and update state."""
        request = state.request
        if request is None:
            state.errors.append("PolicyAgent: no request in state")
            return state

        try:
            result = await self._tool.safe_execute({
                "environment": request.environment.value,
                "user_role": request.user_role,
            })

            state.policy_output = PolicyOutput(
                required_agents=result["required_agents"],
                max_cost_usd=result["max_cost_usd"],
                environment_restrictions=result.get("environment_restrictions", []),
                metadata={
                    "safety_config": result.get("safety_config", {}),
                    "compliance_config": result.get("compliance_config", {}),
                    "cost_config": result.get("cost_config", {}),
                },
            )

            logger.info(
                "PolicyAgent: required_agents=%s, max_cost=$%.2f",
                state.policy_output.required_agents,
                state.policy_output.max_cost_usd,
            )

        except Exception as exc:
            logger.exception("PolicyAgent failed")
            state.errors.append(f"PolicyAgent error: {exc}")
            # Fallback: run all agents
            state.policy_output = PolicyOutput(
                required_agents=["safety", "compliance", "cost", "audit"],
                max_cost_usd=1.0,
            )

        return state
