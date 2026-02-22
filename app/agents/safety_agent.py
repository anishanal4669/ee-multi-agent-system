"""
Prompt Safety Agent — validates prompt safety using GuardrailsTool.

Checks for toxicity, jailbreak attempts, and unsafe content patterns.
"""

from __future__ import annotations

import logging

from app.models.schemas import GovernanceState, SafetyOutput
from app.tools.guardrails_tool import GuardrailsTool

logger = logging.getLogger(__name__)


class SafetyAgent:
    """
    Runs prompt safety validation and returns a safety score and decision.
    """

    def __init__(self, tool: GuardrailsTool | None = None) -> None:
        self._tool = tool or GuardrailsTool()

    async def run(self, state: GovernanceState) -> GovernanceState:
        """Execute the safety agent and update state."""
        request = state.request
        if request is None:
            state.errors.append("SafetyAgent: no request in state")
            return state

        # Get safety config from policy metadata
        safety_config = {}
        if state.policy_output and state.policy_output.metadata:
            safety_config = state.policy_output.metadata.get("safety_config", {})

        try:
            result = await self._tool.safe_execute({
                "prompt": request.prompt,
                "blocked_patterns": safety_config.get("blocked_patterns", []),
                "profanity_patterns": safety_config.get("profanity_patterns", []),
                "block_profanity": safety_config.get("block_profanity", False),
                "use_guardrails_hub": safety_config.get("use_guardrails_hub", True),
                "max_prompt_length": safety_config.get("max_prompt_length", 10000),
                "score_threshold": safety_config.get("score_threshold", 0.7),
            })

            state.safety_output = SafetyOutput(
                is_safe=result["is_safe"],
                safety_score=result["safety_score"],
                issues=result["issues"],
                decision=result["decision"],
            )

            logger.info(
                "SafetyAgent: safe=%s, score=%.3f, issues=%d",
                state.safety_output.is_safe,
                state.safety_output.safety_score,
                len(state.safety_output.issues),
            )

        except Exception as exc:
            logger.exception("SafetyAgent failed")
            state.errors.append(f"SafetyAgent error: {exc}")
            # Fail-safe: block on error
            state.safety_output = SafetyOutput(
                is_safe=False,
                safety_score=0.0,
                issues=[f"Safety check failed: {exc}"],
                decision="fail",
            )

        return state
