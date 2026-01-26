"""Base abstractions for inference services."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict


class InferenceService(BaseModel, ABC):
    """Abstract base class for LLM inference services."""

    model_config = ConfigDict(arbitrary_types_allowed=True)
    
    data_inserter: Optional[Any] = None

    @abstractmethod
    async def generate(
        self,
        *,
        messages: List[Dict[str, str]],
        system_prompt: Optional[str] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> str:
        """Generate a response from an LLM.

        Args:
            messages: List of chat messages (role/content)
            system_prompt: Optional system prompt
            model: Optional model override
            temperature: Optional temperature override
            max_tokens: Optional token limit override
            **kwargs: Implementation-specific options

        Returns:
            Generated text response
        """
        ...

    @abstractmethod
    async def batch_generate(
        self,
        *,
        prompts: List[str],
        system_prompt: Optional[str] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> List[str]:
        """Generate responses for multiple prompts in parallel.

        Args:
            prompts: List of user prompts
            system_prompt: Optional system prompt for all calls
            model: Optional model override
            temperature: Optional temperature override
            max_tokens: Optional token limit override

        Returns:
            List of generated responses
        """
        ...
