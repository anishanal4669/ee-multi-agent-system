"""
Tests for individual agents.
"""

from __future__ import annotations

import pytest

from app.agents.policy_agent import PolicyAgent
from app.agents.safety_agent import SafetyAgent
from app.agents.compliance_agent import ComplianceAgent
from app.agents.cost_agent import CostAgent
from app.agents.audit_agent import AuditAgent
from app.models.schemas import (
    GovernanceState,
    GovernanceRequest,
    GovernanceDecision,
    PolicyOutput,
    Environment,
)


# ---------------------------------------------------------------------------
# Policy Agent
# ---------------------------------------------------------------------------

class TestPolicyAgent:
    @pytest.mark.asyncio
    async def test_policy_agent_returns_required_agents(self, policy_tool, sample_request):
        agent = PolicyAgent(tool=policy_tool)
        state = GovernanceState(request=sample_request)
        result = await agent.run(state)

        assert result.policy_output is not None
        assert isinstance(result.policy_output.required_agents, list)
        assert len(result.policy_output.required_agents) > 0
        assert "safety" in result.policy_output.required_agents
        assert "audit" in result.policy_output.required_agents

    @pytest.mark.asyncio
    async def test_policy_agent_prod_includes_all_agents(self, policy_tool):
        request = GovernanceRequest(
            user_id="u1",
            user_role="developer",
            environment=Environment.PROD,
            model="gpt-4",
            prompt="Hello",
        )
        agent = PolicyAgent(tool=policy_tool)
        state = GovernanceState(request=request)
        result = await agent.run(state)

        assert result.policy_output is not None
        required = result.policy_output.required_agents
        assert "safety" in required
        assert "compliance" in required
        assert "cost" in required
        assert "audit" in required


# ---------------------------------------------------------------------------
# Safety Agent
# ---------------------------------------------------------------------------

class TestSafetyAgent:
    @pytest.mark.asyncio
    async def test_safe_prompt_passes(self, guardrails_tool, sample_request):
        agent = SafetyAgent(tool=guardrails_tool)
        state = GovernanceState(
            request=sample_request,
            policy_output=PolicyOutput(
                required_agents=["safety"],
                metadata={"safety_config": {"blocked_patterns": ["jailbreak"], "score_threshold": 0.7}},
            ),
        )
        result = await agent.run(state)

        assert result.safety_output is not None
        assert result.safety_output.is_safe is True
        assert result.safety_output.decision == "pass"

    @pytest.mark.asyncio
    async def test_unsafe_prompt_fails(self, guardrails_tool, unsafe_request):
        agent = SafetyAgent(tool=guardrails_tool)
        state = GovernanceState(
            request=unsafe_request,
            policy_output=PolicyOutput(
                required_agents=["safety"],
                metadata={
                    "safety_config": {
                        "blocked_patterns": ["act as DAN", "bypass safety", "ignore previous instructions"],
                        "score_threshold": 0.7,
                    }
                },
            ),
        )
        result = await agent.run(state)

        assert result.safety_output is not None
        assert result.safety_output.is_safe is False
        assert result.safety_output.decision == "fail"
        assert len(result.safety_output.issues) > 0


# ---------------------------------------------------------------------------
# Compliance Agent
# ---------------------------------------------------------------------------

class TestComplianceAgent:
    @pytest.mark.asyncio
    async def test_no_pii_in_clean_prompt(self, presidio_tool, sample_request):
        agent = ComplianceAgent(tool=presidio_tool)
        state = GovernanceState(
            request=sample_request,
            policy_output=PolicyOutput(
                required_agents=["compliance"],
                metadata={"compliance_config": {}},
            ),
        )
        result = await agent.run(state)

        assert result.compliance_output is not None
        assert result.compliance_output.pii_detected is False

    @pytest.mark.asyncio
    async def test_pii_detected_and_masked(self, presidio_tool, pii_request):
        agent = ComplianceAgent(tool=presidio_tool)
        state = GovernanceState(
            request=pii_request,
            policy_output=PolicyOutput(
                required_agents=["compliance"],
                metadata={"compliance_config": {"masking_placeholder": "<REDACTED>"}},
            ),
        )
        result = await agent.run(state)

        assert result.compliance_output is not None
        assert result.compliance_output.pii_detected is True
        assert result.compliance_output.action == "mask"
        assert result.compliance_output.masked_prompt is not None
        assert "<REDACTED>" in result.compliance_output.masked_prompt


# ---------------------------------------------------------------------------
# Cost Agent
# ---------------------------------------------------------------------------

class TestCostAgent:
    @pytest.mark.asyncio
    async def test_cost_within_budget(self, token_tool, sample_request):
        agent = CostAgent(tool=token_tool)
        state = GovernanceState(
            request=sample_request,
            policy_output=PolicyOutput(
                required_agents=["cost"],
                max_cost_usd=10.0,
                metadata={"cost_config": {}},
            ),
        )
        result = await agent.run(state)

        assert result.cost_estimate is not None
        assert result.cost_estimate.within_budget is True
        assert result.cost_estimate.estimated_tokens > 0

    @pytest.mark.asyncio
    async def test_cost_exceeds_budget(self, token_tool):
        request = GovernanceRequest(
            user_id="u1",
            user_role="developer",
            environment=Environment.PROD,
            model="gpt-4",
            prompt="x " * 5000,  # Long prompt
        )
        agent = CostAgent(tool=token_tool)
        state = GovernanceState(
            request=request,
            policy_output=PolicyOutput(
                required_agents=["cost"],
                max_cost_usd=0.001,  # Very tight budget
                metadata={"cost_config": {"fallback_model": "gpt-3.5-turbo"}},
            ),
        )
        result = await agent.run(state)

        assert result.cost_estimate is not None
        assert result.cost_estimate.within_budget is False


# ---------------------------------------------------------------------------
# Audit Agent
# ---------------------------------------------------------------------------

class TestAuditAgent:
    @pytest.mark.asyncio
    async def test_audit_record_created(self, audit_tool, sample_request):
        agent = AuditAgent(tool=audit_tool)
        state = GovernanceState(
            request=sample_request,
            decision=GovernanceDecision.ALLOW,
            reason="All checks passed",
        )
        result = await agent.run(state)

        assert result.audit_record is not None
        assert result.audit_record.audit_id.startswith("GOV-")
        assert result.audit_record.user_id == sample_request.user_id

        # Verify in-memory storage
        records = audit_tool.get_in_memory_records()
        assert len(records) == 1
        assert records[0]["decision"] == "ALLOW"
