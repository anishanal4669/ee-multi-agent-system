"""
Governance Graph — LangGraph workflow orchestrating the multi-agent system.

Workflow steps:
  1. Planner node   → calls Policy Agent to build execution plan
  2. Parallel agents → Safety, Compliance, Cost (conditionally, based on plan)
  3. Decision node   → applies governance rules
  4. Audit node      → writes immutable audit record

The graph uses LangGraph's StateGraph with typed dict state.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from typing import Any, TypedDict

from langgraph.graph import StateGraph, END

from app.agents.policy_agent import PolicyAgent
from app.agents.safety_agent import SafetyAgent
from app.agents.compliance_agent import ComplianceAgent
from app.agents.cost_agent import CostAgent
from app.agents.audit_agent import AuditAgent
from app.decision.decision_engine import DecisionEngine
from app.models.schemas import (
    GovernanceState,
    GovernanceRequest,
    GovernanceDecision,
    PolicyOutput,
    SafetyOutput,
    ComplianceOutput,
    CostEstimate,
    AuditRecord,
)
from app.tools.policy_tool import PolicyLoaderTool
from app.tools.guardrails_tool import GuardrailsTool
from app.tools.presidio_tool import PresidioTool
from app.tools.token_tool import TokenEstimatorTool
from app.tools.audit_tool import AuditDBTool

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# State schema for LangGraph (TypedDict for compatibility)
# ---------------------------------------------------------------------------

class GraphState(TypedDict, total=False):
    """Typed dict state flowing through the graph."""
    request_id: str
    request: dict[str, Any]
    policy_output: dict[str, Any] | None
    safety_output: dict[str, Any] | None
    compliance_output: dict[str, Any] | None
    cost_estimate: dict[str, Any] | None
    audit_record: dict[str, Any] | None
    decision: str | None
    reason: str
    modified_prompt: str | None
    errors: list[str]


# ---------------------------------------------------------------------------
# Governance Graph Builder
# ---------------------------------------------------------------------------

class GovernanceGraphBuilder:
    """
    Builds and manages the LangGraph workflow.

    All agents and tools are injected at construction time,
    supporting clean dependency injection and testability.
    """

    def __init__(
        self,
        policy_tool: PolicyLoaderTool | None = None,
        guardrails_tool: GuardrailsTool | None = None,
        presidio_tool: PresidioTool | None = None,
        token_tool: TokenEstimatorTool | None = None,
        audit_tool: AuditDBTool | None = None,
    ) -> None:
        # Tools
        self._policy_tool = policy_tool or PolicyLoaderTool()
        self._guardrails_tool = guardrails_tool or GuardrailsTool()
        self._presidio_tool = presidio_tool or PresidioTool()
        self._token_tool = token_tool or TokenEstimatorTool()
        self._audit_tool = audit_tool or AuditDBTool()

        # Agents (injected with tools)
        self._policy_agent = PolicyAgent(tool=self._policy_tool)
        self._safety_agent = SafetyAgent(tool=self._guardrails_tool)
        self._compliance_agent = ComplianceAgent(tool=self._presidio_tool)
        self._cost_agent = CostAgent(tool=self._token_tool)
        self._audit_agent = AuditAgent(tool=self._audit_tool)
        self._decision_engine = DecisionEngine()

        # Build graph
        self._graph = self._build_graph()

    # ------------------------------------------------------------------
    # Node functions
    # ------------------------------------------------------------------

    async def _planner_node(self, state: GraphState) -> GraphState:
        """Run the Policy Agent to determine required agents."""
        gs = self._to_governance_state(state)
        gs = await self._policy_agent.run(gs)
        return self._from_governance_state(gs)

    async def _parallel_agents_node(self, state: GraphState) -> GraphState:
        """Run safety, compliance, and cost agents in parallel based on policy."""
        gs = self._to_governance_state(state)
        required = []
        if gs.policy_output:
            required = gs.policy_output.required_agents

        tasks = []
        agent_names = []

        if "safety" in required:
            tasks.append(self._safety_agent.run(self._copy_state(gs)))
            agent_names.append("safety")
        if "compliance" in required:
            tasks.append(self._compliance_agent.run(self._copy_state(gs)))
            agent_names.append("compliance")
        if "cost" in required:
            tasks.append(self._cost_agent.run(self._copy_state(gs)))
            agent_names.append("cost")

        if not tasks:
            logger.info("No agents required by policy")
            return state

        logger.info("Running agents in parallel: %s", agent_names)
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Merge results back into main state
        for name, result in zip(agent_names, results):
            if isinstance(result, Exception):
                gs.errors.append(f"{name} agent failed: {result}")
                logger.exception("Agent %s failed", name, exc_info=result)
                continue

            if name == "safety":
                gs.safety_output = result.safety_output
            elif name == "compliance":
                gs.compliance_output = result.compliance_output
            elif name == "cost":
                gs.cost_estimate = result.cost_estimate

            # Merge errors
            gs.errors.extend(result.errors)

        return self._from_governance_state(gs)

    async def _decision_node(self, state: GraphState) -> GraphState:
        """Run the Decision Engine."""
        gs = self._to_governance_state(state)
        gs = await self._decision_engine.evaluate(gs)
        return self._from_governance_state(gs)

    async def _audit_node(self, state: GraphState) -> GraphState:
        """Run the Audit Agent."""
        gs = self._to_governance_state(state)
        gs = await self._audit_agent.run(gs)
        return self._from_governance_state(gs)

    # ------------------------------------------------------------------
    # Graph construction
    # ------------------------------------------------------------------

    def _build_graph(self) -> Any:
        """Build the LangGraph state graph."""
        graph = StateGraph(GraphState)

        # Add nodes (note: node names cannot collide with state keys)
        graph.add_node("planner", self._planner_node)
        graph.add_node("parallel_agents", self._parallel_agents_node)
        graph.add_node("decision_engine", self._decision_node)
        graph.add_node("audit", self._audit_node)

        # Define edges
        graph.set_entry_point("planner")
        graph.add_edge("planner", "parallel_agents")
        graph.add_edge("parallel_agents", "decision_engine")
        graph.add_edge("decision_engine", "audit")
        graph.add_edge("audit", END)

        return graph.compile()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def evaluate(self, request: GovernanceRequest) -> GovernanceState:
        """
        Run the full governance workflow for a request.

        Returns the final GovernanceState with decision, reason, and audit record.
        """
        initial_state: GraphState = {
            "request_id": uuid.uuid4().hex,
            "request": request.model_dump(),
            "policy_output": None,
            "safety_output": None,
            "compliance_output": None,
            "cost_estimate": None,
            "audit_record": None,
            "decision": None,
            "reason": "",
            "modified_prompt": None,
            "errors": [],
        }

        logger.info("Starting governance evaluation for request_id=%s", initial_state["request_id"])

        final_state = await self._graph.ainvoke(initial_state)

        return self._to_governance_state(final_state)

    # ------------------------------------------------------------------
    # State conversion helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _to_governance_state(state: GraphState | dict) -> GovernanceState:
        """Convert graph dict state to GovernanceState model."""
        gs = GovernanceState()
        gs.request_id = state.get("request_id", gs.request_id)
        gs.errors = list(state.get("errors", []))
        gs.reason = state.get("reason", "")
        gs.modified_prompt = state.get("modified_prompt")

        # Request
        req_data = state.get("request")
        if req_data and isinstance(req_data, dict):
            gs.request = GovernanceRequest(**req_data)
        elif isinstance(req_data, GovernanceRequest):
            gs.request = req_data

        # Policy
        po = state.get("policy_output")
        if po and isinstance(po, dict):
            gs.policy_output = PolicyOutput(**po)
        elif isinstance(po, PolicyOutput):
            gs.policy_output = po

        # Safety
        so = state.get("safety_output")
        if so and isinstance(so, dict):
            gs.safety_output = SafetyOutput(**so)
        elif isinstance(so, SafetyOutput):
            gs.safety_output = so

        # Compliance
        co = state.get("compliance_output")
        if co and isinstance(co, dict):
            gs.compliance_output = ComplianceOutput(**co)
        elif isinstance(co, ComplianceOutput):
            gs.compliance_output = co

        # Cost
        ce = state.get("cost_estimate")
        if ce and isinstance(ce, dict):
            gs.cost_estimate = CostEstimate(**ce)
        elif isinstance(ce, CostEstimate):
            gs.cost_estimate = ce

        # Audit
        ar = state.get("audit_record")
        if ar and isinstance(ar, dict):
            gs.audit_record = AuditRecord(**ar)
        elif isinstance(ar, AuditRecord):
            gs.audit_record = ar

        # Decision
        dec = state.get("decision")
        if dec and isinstance(dec, str):
            gs.decision = GovernanceDecision(dec)
        elif isinstance(dec, GovernanceDecision):
            gs.decision = dec

        return gs

    @staticmethod
    def _from_governance_state(gs: GovernanceState) -> GraphState:
        """Convert GovernanceState model to graph dict state."""
        result: GraphState = {
            "request_id": gs.request_id,
            "request": gs.request.model_dump() if gs.request else None,
            "policy_output": gs.policy_output.model_dump() if gs.policy_output else None,
            "safety_output": gs.safety_output.model_dump() if gs.safety_output else None,
            "compliance_output": gs.compliance_output.model_dump() if gs.compliance_output else None,
            "cost_estimate": gs.cost_estimate.model_dump() if gs.cost_estimate else None,
            "audit_record": gs.audit_record.model_dump() if gs.audit_record else None,
            "decision": gs.decision.value if gs.decision else None,
            "reason": gs.reason,
            "modified_prompt": gs.modified_prompt,
            "errors": gs.errors,
        }
        return result

    @staticmethod
    def _copy_state(gs: GovernanceState) -> GovernanceState:
        """Create a shallow copy of the state for parallel execution."""
        return GovernanceState(
            request_id=gs.request_id,
            request=gs.request,
            policy_output=gs.policy_output,
            safety_output=gs.safety_output,
            compliance_output=gs.compliance_output,
            cost_estimate=gs.cost_estimate,
            audit_record=gs.audit_record,
            decision=gs.decision,
            reason=gs.reason,
            modified_prompt=gs.modified_prompt,
            errors=list(gs.errors),
        )


# ---------------------------------------------------------------------------
# Module-level factory
# ---------------------------------------------------------------------------

def create_governance_graph(
    policy_config_path: str = "app/config/policies.yaml",
    database_url: str | None = None,
) -> GovernanceGraphBuilder:
    """
    Factory function to create a fully-wired GovernanceGraphBuilder.

    Args:
        policy_config_path: Path to the policies YAML config.
        database_url: Async database URL for audit storage.

    Returns:
        Configured GovernanceGraphBuilder instance.
    """
    return GovernanceGraphBuilder(
        policy_tool=PolicyLoaderTool(config_path=policy_config_path),
        guardrails_tool=GuardrailsTool(),
        presidio_tool=PresidioTool(),
        token_tool=TokenEstimatorTool(),
        audit_tool=AuditDBTool(database_url=database_url),
    )
