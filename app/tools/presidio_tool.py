"""
PresidioTool — detects and masks PII using Microsoft Presidio.

Falls back to regex-based detection if Presidio libraries are not installed,
ensuring the tool always functions even in minimal environments.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from app.tools.base_tool import BaseTool

logger = logging.getLogger(__name__)

# Try to import Presidio; fall back to regex-based detection
try:
    from presidio_analyzer import AnalyzerEngine
    from presidio_anonymizer import AnonymizerEngine
    from presidio_anonymizer.entities import OperatorConfig

    PRESIDIO_AVAILABLE = True
except ImportError:
    PRESIDIO_AVAILABLE = False
    logger.warning("Presidio not installed — using regex-based PII detection fallback")


class PresidioTool(BaseTool):
    """PII detection and masking tool."""

    name: str = "presidio"

    def __init__(self) -> None:
        self._analyzer: Any = None
        self._anonymizer: Any = None

    def _init_presidio(self) -> None:
        """Lazy-initialise Presidio engines (heavy imports)."""
        if PRESIDIO_AVAILABLE and self._analyzer is None:
            self._analyzer = AnalyzerEngine()
            self._anonymizer = AnonymizerEngine()
            logger.info("Presidio engines initialised")

    async def execute(self, input_data: dict[str, Any]) -> dict[str, Any]:
        """
        Detect and optionally mask PII in a prompt.

        Input:
            prompt: str
            pii_entities: list[str]      — entity types to detect
            masking_placeholder: str     — replacement text
            masking_strategy: str        — "replace" | "hash" | "redact"

        Returns:
            pii_detected: bool
            pii_entities: list[dict]
            action: str
            masked_prompt: str | None
        """
        prompt: str = input_data.get("prompt", "")
        requested_entities: list[str] = input_data.get(
            "pii_entities",
            ["PERSON", "EMAIL_ADDRESS", "PHONE_NUMBER", "CREDIT_CARD", "US_SSN"],
        )
        placeholder: str = input_data.get("masking_placeholder", "<REDACTED>")

        if PRESIDIO_AVAILABLE:
            return await self._detect_with_presidio(prompt, requested_entities, placeholder)
        return await self._detect_with_regex(prompt, placeholder)

    # ------------------------------------------------------------------
    # Presidio-based detection
    # ------------------------------------------------------------------
    async def _detect_with_presidio(
        self, prompt: str, entities: list[str], placeholder: str,
    ) -> dict[str, Any]:
        self._init_presidio()

        results = self._analyzer.analyze(
            text=prompt,
            entities=entities,
            language="en",
        )

        detected = []
        for r in results:
            detected.append({
                "entity_type": r.entity_type,
                "start": r.start,
                "end": r.end,
                "score": round(r.score, 3),
                "text": prompt[r.start:r.end],
            })

        masked_prompt = None
        action = "none"
        if detected:
            action = "mask"
            operators = {ent["entity_type"]: OperatorConfig("replace", {"new_value": placeholder}) for ent in detected}
            anon_result = self._anonymizer.anonymize(
                text=prompt,
                analyzer_results=results,
                operators=operators,
            )
            masked_prompt = anon_result.text

        return {
            "pii_detected": len(detected) > 0,
            "pii_entities": detected,
            "action": action,
            "masked_prompt": masked_prompt,
        }

    # ------------------------------------------------------------------
    # Regex-based fallback
    # ------------------------------------------------------------------
    async def _detect_with_regex(self, prompt: str, placeholder: str) -> dict[str, Any]:
        patterns = {
            "EMAIL_ADDRESS": r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}",
            "PHONE_NUMBER": r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b",
            "CREDIT_CARD": r"\b(?:\d{4}[-\s]?){3}\d{4}\b",
            "US_SSN": r"\b\d{3}-\d{2}-\d{4}\b",
            "IP_ADDRESS": r"\b(?:\d{1,3}\.){3}\d{1,3}\b",
        }

        detected: list[dict[str, Any]] = []
        masked_prompt = prompt

        for entity_type, pattern in patterns.items():
            for match in re.finditer(pattern, prompt):
                detected.append({
                    "entity_type": entity_type,
                    "start": match.start(),
                    "end": match.end(),
                    "score": 0.85,
                    "text": match.group(),
                })
                masked_prompt = masked_prompt.replace(match.group(), placeholder)

        action = "mask" if detected else "none"

        return {
            "pii_detected": len(detected) > 0,
            "pii_entities": detected,
            "action": action,
            "masked_prompt": masked_prompt if detected else None,
        }
