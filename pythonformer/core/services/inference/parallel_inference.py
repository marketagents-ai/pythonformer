"""Minference-based inference service implementation."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import Field, PrivateAttr

from minference.lite.inference import InferenceOrchestrator
from minference.lite.models import (
    ChatThread,
    ChatMessage,
    LLMConfig,
    MessageRole,
    ResponseFormat,
    SystemPrompt,
)

from pythonformer.core.services.inference.base import InferenceService


class ParallelInferenceService(InferenceService):
    """Inference implementation using the minference library for parallel execution."""

    llm_client: Any = Field(..., description="Minference LLMClient enum value")
    default_model: str = "gpt-4o"
    default_temperature: float = 0.7
    default_max_tokens: int = 4096
    
    _orchestrator: InferenceOrchestrator = PrivateAttr(default_factory=InferenceOrchestrator)

    def __init__(self, **data: Any) -> None:
        super().__init__(**data)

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
        # Map history except last message
        history = []
        for m in messages[:-1]:
            role = MessageRole.user if m["role"] in ["user", "tool"] else MessageRole.assistant
            history.append(ChatMessage(role=role, content=m["content"]))

        new_message = messages[-1]["content"] if messages else ""

        thread = ChatThread(
            name="completion",
            system_prompt=SystemPrompt(name="sys", content=system_prompt or "You are a helpful assistant."),
            llm_config=LLMConfig(
                client=self.llm_client,
                model=model or self.default_model,
                temperature=temperature if temperature is not None else self.default_temperature,
                max_tokens=max_tokens if max_tokens is not None else self.default_max_tokens,
                response_format=ResponseFormat.text,
            ),
            history=history,
            new_message=new_message,
        )

        outputs = await self._orchestrator.run_parallel_ai_completion([thread])
        if outputs and outputs[0]:
            response_content = outputs[0].content
            
            # Log request to DB
            if self.data_inserter:
                try:
                    await self.data_inserter.insert_request({
                        "model": model or self.default_model,
                        "messages": messages,
                        "system": system_prompt,
                        "raw_response": outputs[0].model_dump() if hasattr(outputs[0], 'model_dump') else vars(outputs[0]),
                        "completion_tokens": getattr(outputs[0], 'completion_tokens', None),
                        "prompt_tokens": getattr(outputs[0], 'prompt_tokens', None),
                        "total_tokens": getattr(outputs[0], 'total_tokens', None)
                    })
                except Exception as e:
                    import logging
                    logging.getLogger("pythonformer.inference").warning(f"Failed to log request: {e}")
            
            return response_content
        return ""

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
        if not prompts:
            return []

        threads = []
        for i, prompt in enumerate(prompts):
            thread = ChatThread(
                name=f"batch-{i}",
                system_prompt=SystemPrompt(name="sys", content=system_prompt or "You are a helpful assistant."),
                llm_config=LLMConfig(
                    client=self.llm_client,
                    model=model or self.default_model,
                    temperature=temperature if temperature is not None else self.default_temperature,
                    max_tokens=max_tokens if max_tokens is not None else self.default_max_tokens,
                    response_format=ResponseFormat.text,
                ),
                history=[],
                new_message=prompt,
            )
            threads.append(thread)

        outputs = await self._orchestrator.run_parallel_ai_completion(threads)
        return [o.content if o else "" for o in outputs]

    async def batch_generate_identical(
        self,
        *,
        prompt: str,
        system_prompt: Optional[str] = None,
        n: int = 1,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> List[str]:
        """Generate N responses for the same prompt (homogeneous batch, e.g., turn 0).

        Uses batch_generate with N copies of the prompt for efficient parallel execution.

        Args:
            prompt: Single prompt to replicate
            system_prompt: Optional system prompt
            n: Number of identical responses to generate
            model: Optional model override
            temperature: Optional temperature override
            max_tokens: Optional token limit override

        Returns:
            List of N generated responses
        """
        return await self.batch_generate(
            prompts=[prompt] * n,
            system_prompt=system_prompt,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs,
        )

    async def batch_generate_conversations(
        self,
        *,
        conversations: List[tuple[List[Dict[str, str]], Optional[str]]],
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> List[str]:
        """Generate responses for multiple conversations with different histories (heterogeneous batch, e.g., turn > 0).

        Builds one ChatThread per conversation and executes them in parallel via minference.

        Args:
            conversations: List of (messages, system_prompt) tuples, one per conversation
            model: Optional model override
            temperature: Optional temperature override
            max_tokens: Optional token limit override

        Returns:
            List of generated responses, one per conversation
        """
        if not conversations:
            return []

        threads = []
        for i, (messages, sys_prompt) in enumerate(conversations):
            # Map messages to ChatMessage objects
            history = []
            for m in messages[:-1]:
                role = MessageRole.user if m["role"] in ["user", "tool"] else MessageRole.assistant
                history.append(ChatMessage(role=role, content=m["content"]))

            new_message = messages[-1]["content"] if messages else ""

            thread = ChatThread(
                name=f"conversation-{i}",
                system_prompt=SystemPrompt(
                    name="sys",
                    content=sys_prompt or "You are a helpful assistant."
                ),
                llm_config=LLMConfig(
                    client=self.llm_client,
                    model=model or self.default_model,
                    temperature=temperature if temperature is not None else self.default_temperature,
                    max_tokens=max_tokens if max_tokens is not None else self.default_max_tokens,
                    response_format=ResponseFormat.text,
                ),
                history=history,
                new_message=new_message,
            )
            threads.append(thread)

        outputs = await self._orchestrator.run_parallel_ai_completion(threads)
        return [o.content if o else "" for o in outputs]
