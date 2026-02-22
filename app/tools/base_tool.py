"""
Base tool interface for the Adapter pattern.

All tools must inherit from BaseTool and implement the `execute` method.
Agents interact with external libraries exclusively through tools.
"""

from __future__ import annotations

import abc
import logging
from typing import Any

from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

logger = logging.getLogger(__name__)


class BaseTool(abc.ABC):
    """
    Abstract base class for all governance tools.

    Provides:
    - Consistent interface (``execute``)
    - Built-in retry logic via ``safe_execute``
    - Structured logging around tool calls
    """

    name: str = "base_tool"

    @abc.abstractmethod
    async def execute(self, input_data: dict[str, Any]) -> dict[str, Any]:
        """
        Execute the tool with the given input.

        Args:
            input_data: Tool-specific input dictionary.

        Returns:
            Tool-specific output dictionary.
        """
        ...

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=0.5, min=0.5, max=5),
        retry=retry_if_exception_type(Exception),
        reraise=True,
    )
    async def safe_execute(self, input_data: dict[str, Any]) -> dict[str, Any]:
        """
        Execute with automatic retry and logging.

        Retries up to 3 times with exponential backoff on any exception.
        """
        logger.info("Tool %s executing with input keys: %s", self.name, list(input_data.keys()))
        try:
            result = await self.execute(input_data)
            logger.info("Tool %s completed successfully", self.name)
            return result
        except Exception:
            logger.exception("Tool %s failed", self.name)
            raise
