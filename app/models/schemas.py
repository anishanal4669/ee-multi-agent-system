"""
Pydantic models and schemas for the ee-multi-agent-system.

Defines request/response models, agent output schemas, and internal state types.
"""

from __future__ import annotations

import hashlib
import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------

class GovernanceDecision(str, Enum):
    """Final governance decision returned by the decision engine."""
    ALLOW = "ALLOW"
    MODIFY = "MODIFY"
    BLOCK = "BLOCK"


class Environment(str, Enum):
    DEV = "dev"
    STAGING = "staging"
    PROD = "prod"


# ---------------------------------------------------------------------------
# API Request / Response
# ---------------------------------------------------------------------------

class GovernanceRequest(BaseModel):
    """Incoming request from the AI Gateway."""
    user_id: str = Field(..., description="User identifier")
    user_role: str = Field(..., description="Role of the user (developer, admin, analyst, etc.)")
    environment: Environment = Field(default=Environment.DEV, description="Target environment")
    model: str = Field(default="gpt-4", description="Target LLM model identifier")
    prompt: str = Field(..., min_length=1, description="The prompt text to evaluate")

    def prompt_hash(self) -> str:
        """Return a SHA-256 hash of the prompt for audit purposes."""
        return hashlib.sha256(self.prompt.encode("utf-8")).hexdigest()


class GovernanceResponse(BaseModel):
    """Response sent back to the AI Gateway."""
    decision: GovernanceDecision
    reason: str
    audit_id: str
    modified_prompt: Optional[str] = None
    metadata: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Agent Output Schemas
# ---------------------------------------------------------------------------

class PolicyOutput(BaseModel):
    """Output of the Policy Agent."""
    required_agents: list[str] = Field(default_factory=list)
    max_cost_usd: float = Field(default=1.0)
    environment_restrictions: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class SafetyOutput(BaseModel):
    """Output of the Prompt Safety Agent."""
    is_safe: bool = True
    safety_score: float = Field(default=1.0, ge=0.0, le=1.0)
    issues: list[str] = Field(default_factory=list)
    decision: str = "pass"  # pass | fail


class ComplianceOutput(BaseModel):
    """Output of the Compliance Agent."""
    pii_detected: bool = False
    pii_entities: list[dict[str, Any]] = Field(default_factory=list)
    action: str = "none"  # none | mask
    masked_prompt: Optional[str] = None


class CostEstimate(BaseModel):
    """Output of the Cost Monitoring Agent."""
    estimated_tokens: int = 0
    estimated_cost_usd: float = 0.0
    model: str = ""
    within_budget: bool = True
    recommended_model: Optional[str] = None


class AuditRecord(BaseModel):
    """Immutable audit record."""
    audit_id: str = Field(default_factory=lambda: f"GOV-{uuid.uuid4().hex[:8].upper()}")
    request_id: str = ""
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    user_id: str = ""
    prompt_hash: str = ""
    agent_outputs: dict[str, Any] = Field(default_factory=dict)
    decision: str = ""
    reason: str = ""


# ---------------------------------------------------------------------------
# Graph State (LangGraph)
# ---------------------------------------------------------------------------

class GovernanceState(BaseModel):
    """
    Shared state passed through the LangGraph workflow.

    Every node reads and writes to this state dict.
    """
    # Input
    request_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    request: Optional[GovernanceRequest] = None

    # Agent outputs
    policy_output: Optional[PolicyOutput] = None
    safety_output: Optional[SafetyOutput] = None
    compliance_output: Optional[ComplianceOutput] = None
    cost_estimate: Optional[CostEstimate] = None
    audit_record: Optional[AuditRecord] = None

    # Decision
    decision: Optional[GovernanceDecision] = None
    reason: str = ""
    modified_prompt: Optional[str] = None

    # Errors
    errors: list[str] = Field(default_factory=list)
