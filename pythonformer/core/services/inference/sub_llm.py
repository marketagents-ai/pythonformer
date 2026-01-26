"""Orchestrated sub-LLM calls for the Reasoning Agent (RLM)."""

from __future__ import annotations

import asyncio
from typing import Any, Callable, Dict, List, Optional

from pydantic import Field, PrivateAttr

from minference.lite.models import (
    ChatThread,
    LLMClient,
    LLMConfig,
    ResponseFormat,
    SystemPrompt,
    StructuredTool,
)
from minference.lite.inference import InferenceOrchestrator

from pythonformer.core.services.inference.base import InferenceService


class SubLLMOrchestrator(InferenceService):
    """
    Orchestrates parallel sub-LLM calls with tool support.
    
    Sub-LLMs are fresh instances that don't share context with the main agent.
    Provides a high-level interface for parallel semantic processing.
    """

    llm_client: Any = Field(default=LLMClient.openai, description="Minference LLMClient enum value")
    model: str = "gpt-4o-mini"
    max_parallel: int = 8
    timeout_seconds: int = 60
    default_max_tokens: int = 4096
    default_temperature: float = 0.7
    
    _orchestrator: InferenceOrchestrator = PrivateAttr(default_factory=InferenceOrchestrator)
    _tools: Dict[str, Callable] = PrivateAttr(default_factory=dict)
    _tool_schemas: Dict[str, StructuredTool] = PrivateAttr(default_factory=dict)

    def register_tool(
        self,
        name: str,
        func: Callable,
        description: str,
        parameters: Dict[str, Any]
    ) -> None:
        """Register a tool that sub-LLMs can use."""
        self._tools[name] = func
        self._tool_schemas[name] = StructuredTool(
            name=name,
            description=description,
            json_schema=parameters
        )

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
        """Execute a single LLM call."""
        # Simple mapping for SubLLM specific use case
        prompt = messages[-1]["content"] if messages else ""
        results = await self.batch_generate(
            prompts=[prompt],
            system_prompt=system_prompt,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs
        )
        return results[0] if results else ""

    async def batch_generate(
        self,
        *,
        prompts: List[str],
        system_prompt: Optional[str] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        tools: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> List[str]:
        """Execute multiple LLM calls in parallel."""
        if not prompts:
            return []

        # Build tool list
        available_tools = []
        if tools:
            for tool_name in tools:
                if tool_name in self._tool_schemas:
                    available_tools.append(self._tool_schemas[tool_name])

        sys_prompt = system_prompt or (
            "You are a helpful assistant. Provide concise, accurate responses. "
            "If you use tools, extract and summarize the key information."
        )

        chat_threads = []
        for i, prompt in enumerate(prompts):
            thread = ChatThread(
                name=f"sub-llm-{i}",
                system_prompt=SystemPrompt(name="sys", content=sys_prompt),
                llm_config=LLMConfig(
                    client=self.llm_client,
                    model=model or self.model,
                    temperature=temperature if temperature is not None else self.default_temperature,
                    max_tokens=max_tokens if max_tokens is not None else self.default_max_tokens,
                    response_format=ResponseFormat.text
                ),
                tools=available_tools if available_tools else [],
                history=[],
                new_message=prompt
            )
            chat_threads.append(thread)

        results = []
        for i in range(0, len(chat_threads), self.max_parallel):
            batch = chat_threads[i:i + self.max_parallel]
            try:
                batch_outputs = await asyncio.wait_for(
                    self._orchestrator.run_parallel_ai_completion(batch),
                    timeout=self.timeout_seconds
                )
                for j, output in enumerate(batch_outputs):
                    response_text = output.content if output else "[No response]"
                    results.append(response_text)
                    
                    # Log request to DB
                    if self.data_inserter:
                        try:
                            # Map prompt from matching thread
                            thread = batch[j]
                            await self.data_inserter.insert_request({
                                "model": model or self.model,
                                "messages": [{"role": "user", "content": thread.new_message}],
                                "system": sys_prompt,
                                "raw_response": output.model_dump() if hasattr(output, 'model_dump') else vars(output),
                                "completion_tokens": getattr(output, 'completion_tokens', None),
                                "prompt_tokens": getattr(output, 'prompt_tokens', None),
                                "total_tokens": getattr(output, 'total_tokens', None)
                            })
                        except Exception as e:
                            import logging
                            logging.getLogger("pythonformer.inference").warning(f"Failed to log sub-agent request: {e}")
                            
            except asyncio.TimeoutError:
                results.extend([f"[Sub-LLM timeout after {self.timeout_seconds}s]"] * len(batch))
            except Exception as e:
                results.extend([f"[Sub-LLM error: {str(e)}]"] * len(batch))
        
        return results
