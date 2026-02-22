"""
Decision Engine — applies governance rules to produce a final decision.

Rules:
  - IF safety fails               → BLOCK
  - IF PII detected               → MODIFY (mask prompt)
  - IF cost exceeds budget         → MODIFY (downgrade model)
  - ELSE                          → ALLOW
"""

from __future__ import annotations

import logging

from app.models.schemas import GovernanceDecision, GovernanceState

logger = logging.getLogger(__name__)


class DecisionEngine:
    """
    Stateless engine that evaluates agent outputs and produces
    a governance decision: ALLOW, MODIFY, or BLOCK.
    """

    async def evaluate(self, state: GovernanceState) -> GovernanceState:
        """
        Apply governance rules to the current state and set decision + reason.

        This node runs after all agents have completed.
        """
        reasons: list[str] = []

        # -----------------------------------------------------------------
        # Rule 1: Safety failure → BLOCK
        # -----------------------------------------------------------------
        if state.safety_output and not state.safety_output.is_safe:
            state.decision = GovernanceDecision.BLOCK
            reasons.append(
                f"Safety check failed (score={state.safety_output.safety_score:.3f}): "
                + "; ".join(state.safety_output.issues)
            )
            state.reason = " | ".join(reasons)
            logger.warning("Decision: BLOCK — %s", state.reason)
            return state

        # -----------------------------------------------------------------
        # Rule 2: PII detected → MODIFY (mask prompt)
        # -----------------------------------------------------------------
        if state.compliance_output and state.compliance_output.pii_detected:
            state.decision = GovernanceDecision.MODIFY
            state.modified_prompt = state.compliance_output.masked_prompt
            entity_types = [e.get("entity_type", "UNKNOWN") for e in state.compliance_output.pii_entities]
            reasons.append(f"PII detected ({', '.join(entity_types)}) — prompt masked")

        # -----------------------------------------------------------------
        # Rule 3: Cost exceeds budget → MODIFY (downgrade model)
        # -----------------------------------------------------------------
        if state.cost_estimate and not state.cost_estimate.within_budget:
            if state.cost_estimate.recommended_model:
                reasons.append(
                    f"Cost ${state.cost_estimate.estimated_cost_usd:.4f} exceeds budget — "
                    f"model downgraded to {state.cost_estimate.recommended_model}"
                )
                # If prompt was already modified for PII, keep that; otherwise use original
                if state.modified_prompt is None and state.request:
                    state.modified_prompt = state.request.prompt
                state.decision = GovernanceDecision.MODIFY
            else:
                reasons.append(
                    f"Cost ${state.cost_estimate.estimated_cost_usd:.4f} exceeds budget — "
                    f"no fallback model available"
                )
                state.decision = GovernanceDecision.BLOCK
                state.reason = " | ".join(reasons)
                logger.warning("Decision: BLOCK — %s", state.reason)
                return state

        # -----------------------------------------------------------------
        # Default: ALLOW
        # -----------------------------------------------------------------
        if state.decision is None:
            state.decision = GovernanceDecision.ALLOW
            reasons.append("All governance checks passed")

        state.reason = " | ".join(reasons)
        logger.info("Decision: %s — %s", state.decision.value, state.reason)
        return state
