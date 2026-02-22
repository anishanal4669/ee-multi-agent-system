"""
TokenEstimatorTool — estimates token count and cost for a prompt.

Uses tiktoken for accurate token counting when available, otherwise
falls back to a simple word-based heuristic.
"""

from __future__ import annotations

import logging
from typing import Any

from app.tools.base_tool import BaseTool

logger = logging.getLogger(__name__)

try:
    import tiktoken

    TIKTOKEN_AVAILABLE = True
except ImportError:
    TIKTOKEN_AVAILABLE = False
    logger.warning("tiktoken not installed — using heuristic token estimation")


# Default pricing per 1K tokens
DEFAULT_PRICING: dict[str, dict[str, float]] = {
    "gpt-4": {"input_per_1k_tokens": 0.03, "output_per_1k_tokens": 0.06},
    "gpt-4-turbo": {"input_per_1k_tokens": 0.01, "output_per_1k_tokens": 0.03},
    "gpt-3.5-turbo": {"input_per_1k_tokens": 0.0005, "output_per_1k_tokens": 0.0015},
}


class TokenEstimatorTool(BaseTool):
    """Token count and cost estimation tool."""

    name: str = "token_estimator"

    async def execute(self, input_data: dict[str, Any]) -> dict[str, Any]:
        """
        Estimate tokens and cost for a prompt.

        Input:
            prompt: str
            model: str
            max_cost_usd: float
            model_pricing: dict                — per-model pricing config
            fallback_model: str
            estimated_output_ratio: float       — output tokens ≈ ratio × input tokens

        Returns:
            estimated_tokens: int
            estimated_cost_usd: float
            model: str
            within_budget: bool
            recommended_model: str | None
        """
        prompt: str = input_data.get("prompt", "")
        model: str = input_data.get("model", "gpt-4")
        max_cost_usd: float = input_data.get("max_cost_usd", 1.0)
        model_pricing: dict = input_data.get("model_pricing", DEFAULT_PRICING)
        fallback_model: str = input_data.get("fallback_model", "gpt-3.5-turbo")
        output_ratio: float = input_data.get("estimated_output_ratio", 1.5)

        # Count input tokens
        input_tokens = self._count_tokens(prompt, model)
        estimated_output_tokens = int(input_tokens * output_ratio)
        total_tokens = input_tokens + estimated_output_tokens

        # Get pricing
        pricing = model_pricing.get(model, model_pricing.get("gpt-4", DEFAULT_PRICING["gpt-4"]))
        input_cost = (input_tokens / 1000) * pricing.get("input_per_1k_tokens", 0.03)
        output_cost = (estimated_output_tokens / 1000) * pricing.get("output_per_1k_tokens", 0.06)
        total_cost = round(input_cost + output_cost, 6)

        within_budget = total_cost <= max_cost_usd
        recommended_model = None

        if not within_budget and fallback_model != model:
            # Estimate cost with fallback model
            fb_pricing = model_pricing.get(fallback_model, DEFAULT_PRICING.get(fallback_model, DEFAULT_PRICING["gpt-3.5-turbo"]))
            fb_input_cost = (input_tokens / 1000) * fb_pricing.get("input_per_1k_tokens", 0.0005)
            fb_output_cost = (estimated_output_tokens / 1000) * fb_pricing.get("output_per_1k_tokens", 0.0015)
            fb_total = fb_input_cost + fb_output_cost
            if fb_total <= max_cost_usd:
                recommended_model = fallback_model

        logger.info(
            "Token estimation: model=%s, tokens=%d, cost=$%.6f, within_budget=%s",
            model, total_tokens, total_cost, within_budget,
        )

        return {
            "estimated_tokens": total_tokens,
            "estimated_cost_usd": total_cost,
            "model": model,
            "within_budget": within_budget,
            "recommended_model": recommended_model,
        }

    @staticmethod
    def _count_tokens(text: str, model: str) -> int:
        """Count tokens using tiktoken or fallback heuristic."""
        if TIKTOKEN_AVAILABLE:
            try:
                encoding = tiktoken.encoding_for_model(model)
            except KeyError:
                encoding = tiktoken.get_encoding("cl100k_base")
            return len(encoding.encode(text))
        else:
            # Rough heuristic: ~4 chars per token for English
            return max(1, len(text) // 4)
