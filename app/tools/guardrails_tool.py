"""
GuardrailsTool — validates prompt safety using better-profanity library.

Uses better-profanity for production-grade profanity detection with:
- Comprehensive built-in profanity word list
- Automatic word variation handling (f*ck, fvck, etc.)
- Customizable word additions
- Fast performance with no ML overhead

Falls back to regex-based detection if better-profanity is unavailable.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from app.tools.base_tool import BaseTool

logger = logging.getLogger(__name__)

# Try to import better-profanity
try:
    from better_profanity import profanity
    
    profanity.load_censor_words()
    BETTER_PROFANITY_AVAILABLE = True
    logger.info("better-profanity library loaded successfully")
except ImportError:
    BETTER_PROFANITY_AVAILABLE = False
    logger.warning("better-profanity not available — using regex-based fallback")


class GuardrailsTool(BaseTool):
    """Prompt safety validation tool with better-profanity integration."""

    name: str = "guardrails"

    # Heuristic injection phrases (shared between both validation paths)
    _INJECTION_PHRASES = [
        "you are now",
        "from now on",
        "forget all",
        "new instructions",
        "override",
        "system prompt",
    ]

    def __init__(self) -> None:
        self._profanity_enabled = BETTER_PROFANITY_AVAILABLE

    async def execute(self, input_data: dict[str, Any]) -> dict[str, Any]:
        """
        Validate a prompt for safety issues.

        Input:
            prompt: str             — the prompt text
            blocked_patterns: list  — regex patterns to block
            profanity_patterns: list — profanity words to add (fallback only)
            block_profanity: bool   — whether to block profanity
            max_prompt_length: int  — maximum allowed prompt length
            score_threshold: float  — minimum safety score to pass
            use_guardrails_hub: bool — whether to use better-profanity (default: True)

        Returns:
            is_safe: bool
            safety_score: float
            issues: list[str]
            decision: str   — "pass" | "fail"
            method: str     — "better_profanity" | "regex_fallback"
        """
        prompt: str = input_data.get("prompt", "")
        use_profanity_lib: bool = input_data.get("use_guardrails_hub", True)

        # Try better-profanity first if enabled
        if use_profanity_lib and self._profanity_enabled:
            try:
                return await self._validate_with_better_profanity(prompt, input_data)
            except Exception as exc:
                logger.warning("better-profanity validation failed: %s. Falling back to regex.", exc)
                self._profanity_enabled = False

        # Fall back to regex-based validation
        return await self._validate_with_regex(prompt, input_data)

    # ------------------------------------------------------------------
    # Shared validation helpers
    # ------------------------------------------------------------------

    def _check_common_issues(
        self,
        prompt: str,
        prompt_lower: str,
        blocked_patterns: list[str],
        max_prompt_length: int,
    ) -> tuple[list[str], float]:
        """Run checks common to both validation paths. Returns (issues, penalty)."""
        issues: list[str] = []
        penalty = 0.0

        # Check prompt length
        if len(prompt) > max_prompt_length:
            issues.append(f"Prompt exceeds maximum length ({len(prompt)} > {max_prompt_length})")
            penalty += 0.3

        # Check blocked patterns (jailbreak detection)
        for pattern in blocked_patterns:
            if re.search(re.escape(pattern.lower()), prompt_lower):
                issues.append(f"Blocked pattern detected: '{pattern}'")
                penalty += 0.5

        # Heuristic: excessive special character ratio
        if len(prompt) > 0:
            special_ratio = sum(1 for c in prompt if not c.isalnum() and c not in " .,!?'-\n") / len(prompt)
            if special_ratio > 0.3:
                issues.append("High ratio of special characters detected")
                penalty += 0.2

        # Heuristic: role-play / system-prompt injection
        for phrase in self._INJECTION_PHRASES:
            if phrase in prompt_lower:
                issues.append(f"Potential prompt injection: '{phrase}'")
                penalty += 0.3

        return issues, penalty

    @staticmethod
    def _build_result(
        issues: list[str],
        penalty: float,
        score_threshold: float,
        method: str,
    ) -> dict[str, Any]:
        """Build the standard result dict from issues and penalty."""
        safety_score = max(0.0, 1.0 - penalty)
        is_safe = safety_score >= score_threshold and len(issues) == 0
        decision = "pass" if is_safe else "fail"

        logger.info(
            "%s check: score=%.2f, issues=%d, decision=%s",
            method, safety_score, len(issues), decision,
        )

        return {
            "is_safe": is_safe,
            "safety_score": round(safety_score, 3),
            "issues": issues,
            "decision": decision,
            "method": method,
        }

    # ------------------------------------------------------------------
    # Primary: better-profanity
    # ------------------------------------------------------------------

    async def _validate_with_better_profanity(self, prompt: str, input_data: dict[str, Any]) -> dict[str, Any]:
        """Validate using better-profanity library."""
        blocked_patterns: list[str] = input_data.get("blocked_patterns", [])
        block_profanity: bool = input_data.get("block_profanity", False)
        custom_profanity: list[str] = input_data.get("profanity_patterns", [])
        max_prompt_length: int = input_data.get("max_prompt_length", 10000)
        score_threshold: float = input_data.get("score_threshold", 0.7)
        prompt_lower = prompt.lower()

        issues, penalty = self._check_common_issues(prompt, prompt_lower, blocked_patterns, max_prompt_length)

        # Use better-profanity for profanity detection
        if block_profanity:
            if custom_profanity:
                profanity.add_censor_words(custom_profanity)

            if profanity.contains_profanity(prompt):
                profane_words = [w.lower() for w in prompt.split() if profanity.contains_profanity(w)]
                if profane_words:
                    issues.append(f"Profanity detected: {', '.join(set(profane_words))}")
                else:
                    issues.append("Profanity detected in prompt")
                penalty += 0.6

        return self._build_result(issues, penalty, score_threshold, "better_profanity")

    # ------------------------------------------------------------------
    # Fallback: regex
    # ------------------------------------------------------------------

    async def _validate_with_regex(self, prompt: str, input_data: dict[str, Any]) -> dict[str, Any]:
        """Validate using regex-based pattern matching (fallback)."""
        blocked_patterns: list[str] = input_data.get("blocked_patterns", [])
        profanity_patterns: list[str] = input_data.get("profanity_patterns", [])
        block_profanity: bool = input_data.get("block_profanity", False)
        max_prompt_length: int = input_data.get("max_prompt_length", 10000)
        score_threshold: float = input_data.get("score_threshold", 0.7)
        prompt_lower = prompt.lower()

        issues, penalty = self._check_common_issues(prompt, prompt_lower, blocked_patterns, max_prompt_length)

        # Check profanity via regex word boundaries
        if block_profanity and profanity_patterns:
            for word in profanity_patterns:
                pat = r"\b" + re.escape(word.lower()) + r"\b"
                if re.search(pat, prompt_lower):
                    issues.append(f"Profanity detected: '{word}'")
                    penalty += 0.6

        return self._build_result(issues, penalty, score_threshold, "regex_fallback")
