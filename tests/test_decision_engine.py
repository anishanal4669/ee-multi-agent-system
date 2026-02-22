"""
Tests for the Decision Engine.
"""

from __future__ import annotations

import pytest

from app.decision.decision_engine import DecisionEngine
from app.models.schemas import (
    GovernanceState,
    GovernanceRequest,
    GovernanceDecision,
    SafetyOutput,
    ComplianceOutput,
    CostEstimate,
    Environment,
)


@pytest.fixture
def engine():
    return DecisionEngine()


@pytest.fixture
def base_state():
    return GovernanceState(
        request=GovernanceRequest(
            user_id="u1",
            user_role="developer",
            environment=Environment.PROD,
            model="gpt-4",
            prompt="Hello world",
        )
    )


class TestDecisionEngine:
    @pytest.mark.asyncio
    async def test_allow_when_all_pass(self, engine, base_state):
        base_state.safety_output = SafetyOutput(is_safe=True, safety_score=0.95, decision="pass")
        base_state.compliance_output = ComplianceOutput(pii_detected=False, action="none")
        base_state.cost_estimate = CostEstimate(
            estimated_tokens=100, estimated_cost_usd=0.01, model="gpt-4", within_budget=True
        )

        result = await engine.evaluate(base_state)
        assert result.decision == GovernanceDecision.ALLOW
        assert "passed" in result.reason.lower()

    @pytest.mark.asyncio
    async def test_block_when_safety_fails(self, engine, base_state):
        base_state.safety_output = SafetyOutput(
            is_safe=False, safety_score=0.2, issues=["Jailbreak detected"], decision="fail"
        )

        result = await engine.evaluate(base_state)
        assert result.decision == GovernanceDecision.BLOCK
        assert "safety" in result.reason.lower()

    @pytest.mark.asyncio
    async def test_modify_when_pii_detected(self, engine, base_state):
        base_state.safety_output = SafetyOutput(is_safe=True, safety_score=0.95, decision="pass")
        base_state.compliance_output = ComplianceOutput(
            pii_detected=True,
            pii_entities=[{"entity_type": "EMAIL_ADDRESS", "text": "test@example.com"}],
            action="mask",
            masked_prompt="Hello <REDACTED>",
        )
        base_state.cost_estimate = CostEstimate(
            estimated_tokens=100, estimated_cost_usd=0.01, model="gpt-4", within_budget=True
        )

        result = await engine.evaluate(base_state)
        assert result.decision == GovernanceDecision.MODIFY
        assert result.modified_prompt == "Hello <REDACTED>"
        assert "pii" in result.reason.lower()

    @pytest.mark.asyncio
    async def test_modify_when_cost_exceeds_with_fallback(self, engine, base_state):
        base_state.safety_output = SafetyOutput(is_safe=True, safety_score=0.95, decision="pass")
        base_state.compliance_output = ComplianceOutput(pii_detected=False, action="none")
        base_state.cost_estimate = CostEstimate(
            estimated_tokens=10000,
            estimated_cost_usd=5.0,
            model="gpt-4",
            within_budget=False,
            recommended_model="gpt-3.5-turbo",
        )

        result = await engine.evaluate(base_state)
        assert result.decision == GovernanceDecision.MODIFY
        assert "downgraded" in result.reason.lower()

    @pytest.mark.asyncio
    async def test_block_when_cost_exceeds_no_fallback(self, engine, base_state):
        base_state.safety_output = SafetyOutput(is_safe=True, safety_score=0.95, decision="pass")
        base_state.compliance_output = ComplianceOutput(pii_detected=False, action="none")
        base_state.cost_estimate = CostEstimate(
            estimated_tokens=10000,
            estimated_cost_usd=5.0,
            model="gpt-4",
            within_budget=False,
            recommended_model=None,
        )

        result = await engine.evaluate(base_state)
        assert result.decision == GovernanceDecision.BLOCK
        assert "no fallback" in result.reason.lower()

    @pytest.mark.asyncio
    async def test_safety_block_takes_priority(self, engine, base_state):
        """Safety BLOCK should override MODIFY from PII."""
        base_state.safety_output = SafetyOutput(
            is_safe=False, safety_score=0.1, issues=["Jailbreak"], decision="fail"
        )
        base_state.compliance_output = ComplianceOutput(
            pii_detected=True, action="mask", masked_prompt="masked"
        )

        result = await engine.evaluate(base_state)
        assert result.decision == GovernanceDecision.BLOCK
