"""
Cost Monitoring Agent — estimates token usage and cost.

Uses the TokenEstimatorTool to calculate estimated cost, checks against
the budget from the policy, and recommends a fallback model if needed.
"""

from __future__ import annotations

import logging

from app.models.schemas import GovernanceState, CostEstimate
from app.tools.token_tool import TokenEstimatorTool

logger = logging.getLogger(__name__)


class CostAgent:
    """
    Estimates the cost of processing a prompt with the requested model
    and checks it against the configured budget.
    """

    def __init__(self, tool: TokenEstimatorTool | None = None) -> None:
        self._tool = tool or TokenEstimatorTool()

    async def run(self, state: GovernanceState) -> GovernanceState:
        """Execute the cost agent and update state."""
        request = state.request
        if request is None:
            state.errors.append("CostAgent: no request in state")
            return state

        # Get cost config from policy metadata
        cost_config = {}
        if state.policy_output and state.policy_output.metadata:
            cost_config = state.policy_output.metadata.get("cost_config", {})

        max_cost = 1.0
        if state.policy_output:
            max_cost = state.policy_output.max_cost_usd

        try:
            result = await self._tool.safe_execute({
                "prompt": request.prompt,
                "model": request.model,
                "max_cost_usd": max_cost,
                "model_pricing": cost_config.get("model_pricing", {}),
                "fallback_model": cost_config.get("fallback_model", "gpt-3.5-turbo"),
                "estimated_output_ratio": cost_config.get("estimated_output_ratio", 1.5),
            })

            state.cost_estimate = CostEstimate(
                estimated_tokens=result["estimated_tokens"],
                estimated_cost_usd=result["estimated_cost_usd"],
                model=result["model"],
                within_budget=result["within_budget"],
                recommended_model=result.get("recommended_model"),
            )

            logger.info(
                "CostAgent: model=%s, tokens=%d, cost=$%.6f, within_budget=%s",
                state.cost_estimate.model,
                state.cost_estimate.estimated_tokens,
                state.cost_estimate.estimated_cost_usd,
                state.cost_estimate.within_budget,
            )

        except Exception as exc:
            logger.exception("CostAgent failed")
            state.errors.append(f"CostAgent error: {exc}")
            state.cost_estimate = CostEstimate(
                estimated_tokens=0,
                estimated_cost_usd=0.0,
                model=request.model,
                within_budget=True,
            )

        return state
