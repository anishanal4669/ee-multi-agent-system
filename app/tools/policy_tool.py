"""
PolicyLoaderTool — loads governance policies from YAML configuration.

This tool reads the policies.yaml file and returns the appropriate policy
configuration for a given environment and user role.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

from app.tools.base_tool import BaseTool

logger = logging.getLogger(__name__)


class PolicyLoaderTool(BaseTool):
    """Loads and resolves governance policies from YAML config."""

    name: str = "policy_loader"

    def __init__(self, config_path: str = "app/config/policies.yaml") -> None:
        self._config_path = config_path
        self._config: dict[str, Any] | None = None

    def _load_config(self) -> dict[str, Any]:
        """Load and cache the YAML configuration."""
        if self._config is None:
            path = Path(self._config_path)
            if not path.exists():
                raise FileNotFoundError(f"Policy config not found: {path}")
            with open(path) as f:
                self._config = yaml.safe_load(f)
            logger.info("Loaded policy config from %s", path)
        return self._config

    async def execute(self, input_data: dict[str, Any]) -> dict[str, Any]:
        """
        Resolve policy for a given environment and role.

        Input:
            environment: str  — dev | staging | prod
            user_role: str    — admin | developer | analyst

        Returns:
            required_agents: list[str]
            max_cost_usd: float
        """
        config = self._load_config()
        governance = config.get("governance", {})
        environment = input_data.get("environment", "dev")
        user_role = input_data.get("user_role", "developer")

        # Start with defaults
        default_agents = governance.get("default_agents", ["safety", "compliance", "cost", "audit"])

        # Environment overrides
        env_config = governance.get("environments", {}).get(environment, {})
        required_agents = env_config.get("required_agents", default_agents)
        max_cost_usd = env_config.get("max_cost_usd", 1.0)

        # Role overrides for cost limit
        role_config = governance.get("roles", {}).get(user_role, {})
        if role_config.get("max_cost_usd") is not None:
            max_cost_usd = min(max_cost_usd, role_config["max_cost_usd"])

        # Remove skipped agents
        skip_agents = role_config.get("skip_agents", [])
        required_agents = [a for a in required_agents if a not in skip_agents]

        return {
            "required_agents": required_agents,
            "max_cost_usd": max_cost_usd,
            "environment_restrictions": env_config.get("restrictions", []),
            "safety_config": config.get("safety", {}),
            "compliance_config": config.get("compliance", {}),
            "cost_config": config.get("cost", {}),
        }
