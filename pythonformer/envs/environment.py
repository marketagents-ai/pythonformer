"""Environment abstractions for Pythonformer.

This module introduces a pluggable RL-style environment interface that unifies
pipeline, REPL, inference, and reward handling across task types. The goal is to
allow new environments (math puzzles, long-context reasoning, SWE, games, etc.)
to reuse a shared execution core while customizing context ingestion and rollout
strategy.
"""

from __future__ import annotations

import asyncio
import logging
import re
from abc import ABC, abstractmethod
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Sequence, Tuple, Type, TypeVar, Union

from pydantic import BaseModel, Field, PrivateAttr

from .config import EnvConfig, EnvironmentType
from pythonformer.core.models import (
    AnswerParser,
    AnswerVerifier,
    BoxedAnswerParser,
    PipelineStats,
    SimpleEqualityVerifier,
    TrajectoryResult,
    Turn,
    RolloutStatus,
    RolloutState,
    RolloutGroup,
)
from pythonformer.core.services import ServiceContainer, SandboxService, InferenceService
if False:  # Type checking only
    from pythonformer.core.models.execution import ExecutionResult
from .prompts import BASE_SYSTEM_PROMPT
from . import parsers

# Debug utilities for pretty printing
try:
    from ..utils.debug import (
        print_repl_output, print_state, print_final_answer,
        print_task_start, print_task_result, print_messages,
        print_code_block, print_sub_agent_calls
    )
except ImportError:
    # Fallbacks if debug utils unavailable
    def print_repl_output(*args, **kwargs): pass
    def print_state(*args, **kwargs): pass
    def print_final_answer(*args, **kwargs): pass
    def print_task_start(*args, **kwargs): pass
    def print_task_result(*args, **kwargs): pass
    def print_messages(*args, **kwargs): pass
    def print_code_block(*args, **kwargs): pass

from minference.enregistry import EntityRegistry
from minference.lite.inference import InferenceOrchestrator
from minference.lite.models import (
    ChatMessage,
    ChatThread,
    LLMConfig,
    MessageRole,
    ResponseFormat,
    SystemPrompt,
)

try:  # Database inserter is optional
    from ..core.services.storage.env_storage import EnvStorageService as PythonformerDataInserter
except ImportError:  # pragma: no cover - optional dependency
    PythonformerDataInserter = None  # type: ignore

from pythonformer.core import RewardFunction, TrajectoryMetrics, get_reward_function

try:
    from ..core.models.execution import ExecutionResult
except ImportError:
    ExecutionResult = None  # type: ignore

EntityRegistry()
logger = logging.getLogger(__name__)


class SandboxSession:
    """Proxy for a specific sandbox session."""

    def __init__(self, service: SandboxService, session_id: str):
        self.service = service
        self.session_id = session_id

    async def execute(self, code: str) -> "ExecutionResult":
        return await self.service.execute(code, session_id=self.session_id)

    async def execute_bash(self, code: str, timeout: Optional[int] = None) -> "ExecutionResult":
        return await self.service.execute_bash(code, timeout=timeout, session_id=self.session_id)

    @property
    def state(self) -> Any:
        """Get the current state of the sandbox session."""
        try:
            return self.service.get_session_state(self.session_id)
        except Exception:
            return None


class EnvironmentError(RuntimeError):
    """Raised when an environment encounters a non-recoverable issue."""


class Task(BaseModel):
    """Description of a single dataset task to be processed."""

    id: str
    prompt: str
    context: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class TrajectoryState(BaseModel):
    """Mutable rollout state tracked across environment steps."""

    task: Task
    turns: List[Dict[str, Any]] = Field(default_factory=list)
    result: Optional[TrajectoryResult] = None
    extras: Dict[str, Any] = Field(default_factory=dict)


class EnvironmentRunSummary(BaseModel):
    """Aggregated results for a batch of tasks."""

    environment: str
    total_tasks: int
    successful: int
    failed: int
    num_errors: int = 0
    stats: PipelineStats
    results: List[TrajectoryResult] = Field(default_factory=list)

    class Config:
        arbitrary_types_allowed = True


EnvironmentFactory = Callable[[EnvConfig, Optional[Any]], "Environment"]
EnvT = TypeVar("EnvT", bound="Environment")


class EnvironmentRegistry:
    """Global registry for available environment classes."""

    def __init__(self) -> None:
        self._by_name: Dict[str, Type[Environment]] = {}
        self._by_type: Dict[EnvironmentType, Type[Environment]] = {}

    def register(
        self,
        *,
        name: Optional[str] = None,
        env_type: Optional[EnvironmentType] = None,
    ) -> Callable[[Type[EnvT]], Type[EnvT]]:
        """Decorator for registering Environment subclasses."""

        def _decorator(cls: Type[EnvT]) -> Type[EnvT]:
            key_name = name or cls.__name__.lower()
            if key_name in self._by_name:
                raise EnvironmentError(f"Environment '{key_name}' is already registered")
            self._by_name[key_name] = cls

            if env_type is not None:
                if env_type in self._by_type:
                    raise EnvironmentError(
                        f"EnvironmentType '{env_type.value}' already registered with "
                        f"{self._by_type[env_type].__name__}"
                    )
                self._by_type[env_type] = cls
            return cls

        return _decorator

    def create(
        self,
        identifier: Union[str, EnvironmentType],
        config: EnvConfig,
        data_inserter: Optional[PythonformerDataInserter] = None,
        **extra,
    ) -> "Environment":
        """Instantiate an environment by name or EnvironmentType."""

        cls: Optional[Type[Environment]] = None
        if isinstance(identifier, EnvironmentType):
            cls = self._by_type.get(identifier)
        else:
            cls = self._by_name.get(identifier)

        if cls is None:
            raise EnvironmentError(f"Unknown environment '{identifier}'")

        return cls(config=config, data_inserter=data_inserter, **extra)

    def get(self, identifier: Union[str, EnvironmentType]) -> Type[Environment]:
        if isinstance(identifier, EnvironmentType):
            cls = self._by_type.get(identifier)
        else:
            cls = self._by_name.get(identifier)
        if cls is None:
            raise EnvironmentError(f"Unknown environment '{identifier}'")
        return cls

    def available(self) -> List[str]:
        return sorted(self._by_name.keys())


ENVIRONMENTS = EnvironmentRegistry()


def get_environment(identifier: Union[str, EnvironmentType]) -> Type[Environment]:
    """Convenience wrapper around the global environment registry."""
    return ENVIRONMENTS.get(identifier)


class Environment(BaseModel, ABC):
    """Base class for all Pythonformer environments."""

    config: EnvConfig
    data_inserter: Optional[Any] = Field(default=None, exclude=True)
    max_parallel_rollouts: int = Field(default=4, ge=1)
    num_rollouts: int = Field(default=1, ge=1)
    """Number of parallel rollouts per task (best-of-N, GRPO). 1 = single trajectory."""
    reward_function_name: Optional[str] = None
    enable_rewards: bool = True

    stats: PipelineStats = Field(default_factory=PipelineStats)
    name: str = Field(default_factory=lambda: "environment")
    services: Optional[ServiceContainer] = Field(default=None, description="Injected services")

    # Internal caches / runtime-only attributes
    _orchestrator: Optional[Any] = PrivateAttr(default=None)
    _inference_service: Optional[InferenceService] = PrivateAttr(default=None)
    _reward_function: Optional[RewardFunction] = PrivateAttr(default=None)
    _answer_parser: AnswerParser = PrivateAttr(default_factory=BoxedAnswerParser)
    _answer_verifier: AnswerVerifier = PrivateAttr(default_factory=SimpleEqualityVerifier)

    class Config:
        arbitrary_types_allowed = True
        validate_assignment = True

    def __init__(self, **data: Any) -> None:  # type: ignore[override]
        answer_parser = data.pop("answer_parser", BoxedAnswerParser())
        answer_verifier = data.pop("answer_verifier", SimpleEqualityVerifier())

        config = data.get("config")
        if config is None:
            raise ValueError("Environment requires an 'config' argument of type EnvConfig")
        if not isinstance(config, EnvConfig):
            raise TypeError("config must be an instance of EnvConfig")

        super().__init__(**data)
        self._answer_parser = answer_parser
        self._answer_verifier = answer_verifier
        if self.reward_function_name and get_reward_function:
            self._reward_function = get_reward_function(self.reward_function_name)
        elif self.enable_rewards and get_reward_function:
            # Fall back to dataset setting when available
            reward_name = getattr(self.config.dataset, "reward_function", None)
            if reward_name:
                self._reward_function = get_reward_function(reward_name)
            else:
                self._reward_function = None

    # ------------------------------------------------------------------
    # Parser & verifier accessors
    # ------------------------------------------------------------------
    @property
    def answer_parser(self) -> AnswerParser:
        return self._answer_parser

    @answer_parser.setter
    def answer_parser(self, parser: AnswerParser) -> None:
        self._answer_parser = parser

    @property
    def answer_verifier(self) -> AnswerVerifier:
        return self._answer_verifier

    @answer_verifier.setter
    def answer_verifier(self, verifier: AnswerVerifier) -> None:
        self._answer_verifier = verifier

    # ---------------------------------------------------------------------
    # Lifecycle hooks
    # ---------------------------------------------------------------------
    async def setup(self) -> None:
        """Prepare environment resources (REPL sessions, orchestrators, etc.)."""
        self._ensure_orchestrator()
        
        # Link storage to legacy data_inserter if not already set
        if self.data_inserter is None and self.services and self.services.storage:
            self.data_inserter = self.services.storage
            
        await self.on_setup()

    async def on_setup(self) -> None:
        """Subclass hook executed during :meth:`setup`."""
        return None

    async def finalize(self) -> None:
        """Tear down resources. Subclasses should override as needed."""
        await self.on_finalize()

    async def on_finalize(self) -> None:
        return None

    # ---------------------------------------------------------------------
    # Dataset / task handling
    # ---------------------------------------------------------------------
    def load_tasks(self, limit: Optional[int] = None) -> Sequence[Task]:
        """Return Task objects to process. Must be implemented by subclass."""

        raise NotImplementedError("load_tasks must be implemented by Environment subclasses")

    async def run_task(self, task: Task) -> TrajectoryResult:
        """Execute a full trajectory for the supplied task. When num_rollouts > 1, runs G parallel rollouts and returns the best by total_reward."""
        G = getattr(self.config.dataset, "num_rollouts", None) or self.num_rollouts
        if G > 1:
            return await self._run_multi_rollout_task(task, num_rollouts=G)
        return await self._run_standard_task(task)

    # ------------------------------------------------------------------
    # Hooks for subclasses to customize behaviour
    # ------------------------------------------------------------------
    def build_system_prompt(self, task: Task) -> str:
        instructions = self.get_environment_instructions(task)
        reasoning_instructions = ""
        
        # Determine allowed tags based on config
        from .prompts import (
            REASONING_INSTRUCTIONS,
            ALLOWED_TAGS_WITH_REASONING_AND_BASH,
            ALLOWED_TAGS_WITH_REASONING_NO_BASH,
            ALLOWED_TAGS_NO_REASONING_WITH_BASH,
            ALLOWED_TAGS_NO_REASONING_NO_BASH,
        )
        
        if self.config.enable_reasoning:
            reasoning_instructions = REASONING_INSTRUCTIONS
            if self.enable_bash_for_task(task):
                allowed_tags = ALLOWED_TAGS_WITH_REASONING_AND_BASH
            else:
                allowed_tags = ALLOWED_TAGS_WITH_REASONING_NO_BASH
        else:
            if self.enable_bash_for_task(task):
                allowed_tags = ALLOWED_TAGS_NO_REASONING_WITH_BASH
            else:
                allowed_tags = ALLOWED_TAGS_NO_REASONING_NO_BASH
        
        return BASE_SYSTEM_PROMPT.format(
            max_output=self.config.repl.max_output_chars,
            reasoning_instructions=reasoning_instructions,
            environment_instructions=instructions.strip() if instructions else "(No additional instructions.)",
            allowed_tags=allowed_tags,
        )

    def get_environment_instructions(self, task: Task) -> str:
        return ""

    def format_initial_message(self, task: Task) -> str:
        return task.prompt

    def prepare_repl_context(self, task: Task) -> Optional[str]:
        return task.context

    def enable_bash_for_task(self, task: Task) -> bool:
        return False

    def build_sub_agent_config(self) -> Dict[str, Any]:
        return {
            "model": self.config.sub_llm.model,
            "client": self.config.sub_llm.client.value,
            "temperature": self.config.sub_llm.temperature,
            "max_tokens": self.config.sub_llm.max_tokens,
        }

    def extract_inline_answers(self, response: str) -> List[str]:
        """Extract candidate answers directly from an assistant response."""

        return self.answer_parser.extract_inline(response)

    def accept_response_without_code(self, response: str, *, num_code_blocks: int) -> Optional[str]:
        if num_code_blocks > 0 and self.extract_inline_answers(response):
            return response
        return None

    def format_tool_response(self, execution: Any, code: str) -> str:
        output = getattr(execution, "output", "")
        execution_time_ms = getattr(execution, "execution_time_ms", 0) or 0
        error = getattr(execution, "error", None)
        truncated = getattr(execution, "truncated", False)
        files_created = getattr(execution, "files_created", None) or []

        lines: List[str] = []
        if output:
            lines.append(str(output))
        if execution_time_ms:
            lines.append(f"[Execution: {execution_time_ms}ms]")
        if error:
            lines.append(f"[Error: {error}]")
        if truncated:
            lines.append("[Output truncated]")
        if files_created:
            lines.append(f"[Files created: {', '.join(files_created)}]")

        tool_payload = "\n".join(lines) if lines else "(no output)"
        response = f"<repl>\n{tool_payload}\n</repl>"

        sub_agent_calls = getattr(execution, "sub_agent_calls", None) or []
        for call in sub_agent_calls:
            task_preview = getattr(call, "task", "")
            if len(task_preview) > 100:
                task_preview = task_preview[:100] + "..."
            response += f"\n<sub_agent task=\"{task_preview}\">\n{getattr(call, 'response', '')}\n</sub_agent>"

        state_formatted = getattr(execution, "state_formatted", None)
        if state_formatted and state_formatted != "(empty state)":
            response += f"\n<state>\n{state_formatted}\n</state>"

        return response

    def get_expected_answer(self, task: Task) -> Optional[str]:
        meta = task.metadata or {}
        expected = meta.get("expected_answer") if isinstance(meta, dict) else None
        if isinstance(expected, str):
            return expected
        return None

    def extract_candidate_answers(self, result: TrajectoryResult) -> List[str]:
        """Collect candidate answers from a finished trajectory."""

        return self.answer_parser.extract_from_result(result)

    def normalize_expected_answer(self, expected: str) -> str:
        return self.answer_parser.normalize(expected)

    def normalize_candidate_answer(self, candidate: str) -> str:
        return self.answer_parser.normalize(candidate)

    def evaluate_answer(self, task: Task, result: TrajectoryResult) -> Optional[bool]:
        expected = self.get_expected_answer(task)
        if not expected or not result.final_answer:
            return None

        candidates = self.extract_candidate_answers(result)
        if not candidates:
            return None

        return self.answer_verifier.verify(
            expected=expected,
            candidates=[self.normalize_candidate_answer(candidate) for candidate in candidates],
            task_metadata=task.metadata if isinstance(task.metadata, dict) else None,
            trajectory=result,
        )

    # ------------------------------------------------------------------
    # Rollout termination policy checker
    # ------------------------------------------------------------------
    def _check_termination_policy(
        self,
        state: RolloutState,
        all_states: List[RolloutState],
        turn_idx: int,
    ) -> Tuple[bool, Optional[str]]:
        """Check if rollout should be terminated based on policy.
        
        Focuses on clear, actionable rules to avoid training on erroneous trajectories.
        
        Args:
            state: Current rollout state
            all_states: All rollout states in batch (for comparative policies)
            turn_idx: Current turn index
        
        Returns:
            (should_terminate, reason)
        """
        policy = self.config.rollout_termination_policy
        
        # 0. FORMAT VIOLATIONS (highest priority - bare minimum quality)
        if policy.terminate_on_format_violation and state.num_format_violations > 0:
            return True, f"Format violation: hallucinated system tags (count: {state.num_format_violations})"
        
        if state.num_format_violations >= policy.max_format_violations:
            return True, f"Format violations: {state.num_format_violations}/{policy.max_format_violations}"
        
        # 1. CONSECUTIVE ERRORS (Primary policy)
        if state.consecutive_errors >= policy.max_consecutive_errors:
            return True, f"Consecutive errors: {state.consecutive_errors}/{policy.max_consecutive_errors}"
        
        # 2. TOTAL ERRORS (Primary policy)
        if state.num_errors >= policy.max_total_errors:
            return True, f"Total errors: {state.num_errors}/{policy.max_total_errors}"
        
        # 3. MAX TURNS WITHOUT PROGRESS (Implicit, tracked for metadata)
        if policy.enable_max_turns_termination and turn_idx >= self.config.repl.max_turns - 1:
            if state.num_code_blocks == 0:
                return True, "Max turns reached without any successful code execution"
        
        # 4. COMPARATIVE TERMINATION (TODO - Future Enhancement)
        # Not implemented in MVP. Placeholder for future work.
        # Potential rules:
        # - Terminate if significantly more errors than best rollout
        # - Terminate if a rollout completed and this one is far behind
        # - Terminate if reward gap exceeds threshold
        
        return False, None

    # ------------------------------------------------------------------
    # Default execution loop
    # ------------------------------------------------------------------
    async def _run_standard_task(self, task: Task) -> TrajectoryResult:
        system_prompt = self.build_system_prompt(task)
        initial_message = self.format_initial_message(task)

        turns: List[Turn] = [Turn(role="user", content=initial_message, turn_index=0)]
        messages: List[Dict[str, str]] = [{"role": "user", "content": initial_message}]

        step_rewards: List[float] = []
        total_reward = 0.0
        num_errors = 0
        num_code_blocks = 0
        final_answer_text = None

        sub_agent_config = self.build_sub_agent_config()
        
        session_id = None
        sandbox_state = None

        async with self.repl_session(
            context=self.prepare_repl_context(task),
            sub_agent_config=sub_agent_config,
            enable_bash=self.enable_bash_for_task(task),
        ) as repl:
            session_id = getattr(repl, "session_id", None)
            try:
                for _ in range(self.config.repl.max_turns):
                    response = await self.generate_response(messages=messages, system_prompt=system_prompt)
                    if not response:
                        break

                    # Strip hallucinated system tags (allow <think> if enabled)
                    if parsers.has_hallucinated_repl(response, allow_think=self.config.enable_reasoning):
                        response = parsers.strip_hallucinated_repl(response, allow_think=self.config.enable_reasoning)

                    final_answer = parsers.extract_final_answer(response)
                    code_blocks = parsers.extract_code_blocks(response)

                    # CRITICAL: If both final_answer and code_blocks present, strip final_answer
                    # This prevents the model from continuing after providing an answer
                    if final_answer and code_blocks:
                        response = parsers.strip_final_answer(response)
                        final_answer = None

                    # Reject final_answer if no code has been executed yet
                    if final_answer and num_code_blocks == 0:
                        continue

                    # If reasoning is enabled and response ONLY contains <think> without code or final_answer,
                    # this is an invalid format - terminate the rollout
                    if self.config.enable_reasoning and not code_blocks and not final_answer:
                        think_blocks = parsers.extract_think_blocks(response)
                        if think_blocks:
                            # Invalid format: <think> must be followed by <python> or <final_answer> in same response
                            logger.warning(f"Invalid format: response contains only <think> blocks without code or final_answer")
                            break
                    
                    # If reasoning is enabled and response has code/final_answer but NO <think>, this is invalid
                    # PRODUCTION APPROACH: Terminate immediately, don't try to recover (format violation for RL training)
                    if self.config.enable_reasoning and (code_blocks or final_answer):
                        think_blocks = parsers.extract_think_blocks(response)
                        if not think_blocks:
                            # Invalid format: when reasoning enabled, <think> is REQUIRED before <python> or <final_answer>
                            logger.warning(f"Format violation: response has code/final_answer but missing required <think> block")
                            # Terminate rollout - this trajectory will be filtered from training data
                            break

                    turns.append(Turn(role="assistant", content=response, turn_index=len(turns)))
                    messages.append({"role": "assistant", "content": response})

                    # BREAK IMMEDIATELY if we have a valid final answer
                    if final_answer and num_code_blocks > 0:
                        final_answer_text = final_answer
                        break

                    if not code_blocks:
                        accepted = self.accept_response_without_code(response, num_code_blocks=num_code_blocks)
                        if accepted is not None:
                            final_answer_text = accepted
                            break
                        
                        # Check if correction feedback is enabled
                        if self.config.enable_correction_feedback:
                            # Add correction prompt to help model recover
                            messages.append({"role": "user", "content": "[System] Please provide executable code in <python> tags to make progress, or use <final_answer> if you are finished."})
                            continue
                        else:
                            # Terminate rollout immediately (recommended for RL training)
                            logger.debug("Rollout terminated: model responded without code blocks (enable_correction_feedback=False)")
                            break

                    for block_type, code in code_blocks:
                        if block_type not in ("python", "bash"):
                            continue

                        # Pretty print code block in debug mode
                        if self.config.debug:
                            print_code_block(code, language=block_type)

                        if block_type == "python":
                            execution = await repl.execute(code)
                        elif block_type == "bash":
                            execution = await repl.execute_bash(code)
                        
                        num_code_blocks += 1

                        reward = getattr(execution, "reward", 0.0) or 0.0
                        step_rewards.append(reward)
                        total_reward += reward
                        if getattr(execution, "error", None):
                            num_errors += 1

                        tool_response = self.format_tool_response(execution, code)
                        turns.append(Turn(
                            role="tool",
                            content=tool_response,
                            code=code,
                            execution=execution,
                            turn_index=len(turns),
                        ))
                        messages.append({"role": "tool", "content": tool_response})

                        # Pretty print REPL output in debug mode
                        if self.config.debug:
                            print_repl_output(
                                output=execution.output,
                                error=getattr(execution, "error", None),
                                execution_time_ms=getattr(execution, "execution_time_ms", 0),
                                truncated=getattr(execution, "truncated", False)
                            )
                            if getattr(execution, "sub_agent_calls", None):
                                print_sub_agent_calls([{"task": c.task, "response": c.response} for c in execution.sub_agent_calls])
                                
                            if getattr(execution, "state_formatted", None) and execution.state_formatted != "(empty state)":
                                print_state(execution.state_formatted)

            except Exception as e:
                logger.error(f"Error in task rollout {task.id}: {e}", exc_info=True)
                # Don't set final_answer_text - let it remain None to mark as failure
                # final_answer_text should only be set when model provides <final_answer>
            
            finally:
                # Capture final sandbox state
                if 'repl' in locals() and repl:
                    sandbox_state = getattr(repl, "state", None)

        was_concluded = final_answer_text is not None
        result = TrajectoryResult(
            success=was_concluded,
            final_answer=final_answer_text or "",
            turns=turns,
            num_code_blocks=num_code_blocks,
            system_prompt=system_prompt,
            total_reward=total_reward,
            step_rewards=step_rewards,
            num_errors=num_errors,
            session_id=str(session_id) if session_id is not None else None,
            sandbox_state=sandbox_state,
        )

        answer_correct = self.evaluate_answer(task, result)
        self.compute_reward(result, answer_correct=answer_correct)
        
        # Pretty print final answer and result in debug mode
        if self.config.debug:
            if result.final_answer:
                boxed_answers = self._answer_parser.extract_from_result(result)
                print_final_answer(result.final_answer, boxed_answers, answer_correct)
            print_task_result(result.success, len(result.turns), result.num_code_blocks, answer_correct)
        
        return result

    async def _run_multi_rollout_task(self, task: Task, num_rollouts: int) -> TrajectoryResult:
        """Run G parallel rollouts for one task with batched inference; persist all, return best by total_reward."""
        G = num_rollouts
        system_prompt = self.build_system_prompt(task)
        initial_message = self.format_initial_message(task)
        sub_agent_config = self.build_sub_agent_config()

        # Per-rollout state
        turns: List[List[Turn]] = [[Turn(role="user", content=initial_message, turn_index=0)] for _ in range(G)]
        messages: List[List[Dict[str, str]]] = [[{"role": "user", "content": initial_message}] for _ in range(G)]
        step_rewards: List[List[float]] = [[] for _ in range(G)]
        total_reward: List[float] = [0.0] * G
        num_code_blocks: List[int] = [0] * G
        num_errors: List[int] = [0] * G
        final_answer_text: List[Optional[str]] = [None] * G
        session_ids: List[Optional[str]] = [None] * G
        sandbox_states: List[Any] = [None] * G
        
        # Phase 4: Create rollout group and rollout states for tracking
        rollout_group_id = None
        rollout_states: List[RolloutState] = []
        if self.data_inserter and hasattr(self.data_inserter, 'insert_rollout_group'):
            try:
                group = RolloutGroup(
                    task_id=task.id,
                    environment=self.name,
                    num_rollouts=G,
                    config={
                        "termination_policy": self.config.rollout_termination_policy.model_dump() if hasattr(self.config, 'rollout_termination_policy') else {},
                        "reward_function": self.reward_function_name or getattr(self.config.dataset, "reward_function", None),
                        "max_turns": self.config.repl.max_turns,
                    }
                )
                rollout_group_id = await self.data_inserter.insert_rollout_group(group)
                logger.info(f"Created rollout group {rollout_group_id} for task {task.id}")
            except Exception as e:
                logger.warning(f"Failed to create rollout group: {e}")
                rollout_group_id = None

        if self._inference_service is None:
            self._ensure_orchestrator()
        if self._inference_service is None:
            raise EnvironmentError("Inference service is not available")

        batch_identical = getattr(
            self._inference_service, "batch_generate_identical", None
        )
        batch_conversations = getattr(
            self._inference_service, "batch_generate_conversations", None
        )
        if not callable(batch_identical):
            batch_identical = None
        if not callable(batch_conversations):
            batch_conversations = None

        async with self.repl_sessions(
            context=self.prepare_repl_context(task),
            sub_agent_config=sub_agent_config,
            enable_bash=self.enable_bash_for_task(task),
            num_sessions=G,
        ) as repls:
            for g in range(G):
                session_ids[g] = getattr(repls[g], "session_id", None)
            
            # Phase 4: Create rollout states for each rollout
            if rollout_group_id and self.data_inserter and hasattr(self.data_inserter, 'insert_rollout'):
                try:
                    for g in range(G):
                        state = RolloutState(
                            rollout_id=g,
                            status=RolloutStatus.ACTIVE,
                            session_id=session_ids[g],
                            started_at=datetime.now(timezone.utc)
                        )
                        state_id = await self.data_inserter.insert_rollout(state, rollout_group_id)
                        rollout_states.append(state)
                        logger.debug(f"Created rollout state {state_id} for rollout {g}")
                except Exception as e:
                    logger.warning(f"Failed to create rollout states: {e}")
                    rollout_states = []

            try:
                for turn_index in range(self.config.repl.max_turns):
                    # Batched inference
                    if turn_index == 0:
                        if batch_identical:
                            responses_list = await batch_identical(
                                prompt=initial_message,
                                system_prompt=system_prompt,
                                n=G,
                            )
                        else:
                            responses_list = []
                            for _ in range(G):
                                r = await self.generate_response(
                                    messages=[{"role": "user", "content": initial_message}],
                                    system_prompt=system_prompt,
                                )
                                responses_list.append(r)
                    else:
                        # Only generate responses for rollouts that haven't concluded
                        active_indices = [g for g in range(G) if final_answer_text[g] is None]
                        
                        if not active_indices:
                            # All rollouts concluded
                            break
                            
                        convs = [(messages[g], system_prompt) for g in active_indices]
                        if batch_conversations:
                            active_responses = await batch_conversations(conversations=convs)
                            # Map responses back to their rollout indices
                            responses_list = [""] * G
                            for idx, g in enumerate(active_indices):
                                if idx < len(active_responses):
                                    responses_list[g] = active_responses[idx]
                        else:
                            responses_list = [""] * G
                            for g in active_indices:
                                r = await self.generate_response(
                                    messages=messages[g],
                                    system_prompt=system_prompt,
                                )
                                responses_list[g] = r

                    all_done = True
                    for g in range(G):
                        # Skip rollouts that have already concluded (either success or failure)
                        if final_answer_text[g] is not None:
                            continue
                            
                        response = responses_list[g] if g < len(responses_list) else ""
                        if not response:
                            continue

                        if parsers.has_hallucinated_repl(response, allow_think=self.config.enable_reasoning):
                            response = parsers.strip_hallucinated_repl(response, allow_think=self.config.enable_reasoning)
                        fa = parsers.extract_final_answer(response)
                        code_blocks = parsers.extract_code_blocks(response)
                        if fa and code_blocks:
                            response = parsers.strip_final_answer(response)
                            fa = None

                        if fa and num_code_blocks[g] == 0:
                            all_done = False
                            continue

                        # If reasoning is enabled and response ONLY contains <think> without code or final_answer,
                        # this is an invalid format - mark this rollout as done (failed)
                        if self.config.enable_reasoning and not code_blocks and not fa:
                            think_blocks = parsers.extract_think_blocks(response)
                            if think_blocks:
                                # Invalid format: <think> must be followed by <python> or <final_answer> in same response
                                logger.warning(f"Rollout {g}: Invalid format - response contains only <think> blocks")
                                
                                # Track format violation in rollout state
                                if rollout_states and g < len(rollout_states):
                                    rollout_states[g].num_format_violations += 1
                                    rollout_states[g].consecutive_format_violations += 1
                                    rollout_states[g].last_format_violation_type = "think_only"
                                    rollout_states[g].format_violation_history.append("think_only")
                                    rollout_states[g].mark_failed("Format violation: <think> without code or final_answer")
                                    
                                    # Persist rollout state
                                    if self.data_inserter and hasattr(self.data_inserter, 'update_rollout'):
                                        try:
                                            await self.data_inserter.update_rollout(rollout_states[g])
                                        except Exception as e:
                                            logger.warning(f"Failed to update rollout state: {e}")
                                
                                final_answer_text[g] = "Format violation: <think> without code or final_answer"
                                continue
                        
                        # If reasoning is enabled and response has code/final_answer but NO <think>, this is invalid
                        # PRODUCTION APPROACH: Mark as failed immediately, don't try to recover (format violation for RL training)
                        if self.config.enable_reasoning and (code_blocks or fa):
                            think_blocks = parsers.extract_think_blocks(response)
                            if not think_blocks:
                                # Invalid format: when reasoning enabled, <think> is REQUIRED before <python> or <final_answer>
                                logger.warning(f"Rollout {g}: Format violation - response has code/final_answer but missing required <think> block")
                                
                                # Track format violation in rollout state
                                if rollout_states and g < len(rollout_states):
                                    rollout_states[g].num_format_violations += 1
                                    rollout_states[g].consecutive_format_violations += 1
                                    rollout_states[g].last_format_violation_type = "missing_think_block"
                                    rollout_states[g].format_violation_history.append("missing_think_block")
                                    rollout_states[g].mark_failed("Format violation: missing required <think> block")
                                    
                                    # Persist rollout state
                                    if self.data_inserter and hasattr(self.data_inserter, 'update_rollout'):
                                        try:
                                            await self.data_inserter.update_rollout(rollout_states[g])
                                        except Exception as e:
                                            logger.warning(f"Failed to update rollout state: {e}")
                                
                                # Mark rollout as failed - this trajectory will be filtered from training data
                                final_answer_text[g] = "Format violation: missing required <think> block"
                                continue

                        turns[g].append(Turn(role="assistant", content=response, turn_index=len(turns[g])))
                        messages[g].append({"role": "assistant", "content": response})

                        if fa and num_code_blocks[g] > 0:
                            final_answer_text[g] = fa
                            continue

                        if not code_blocks:
                            accepted = self.accept_response_without_code(
                                response, num_code_blocks=num_code_blocks[g]
                            )
                            if accepted is not None:
                                final_answer_text[g] = accepted
                            else:
                                # Check if correction feedback is enabled
                                if self.config.enable_correction_feedback:
                                    # Add correction prompt to help model recover
                                    messages[g].append({
                                        "role": "user",
                                        "content": "[System] Please provide executable code in <python> tags to make progress, or use <final_answer> if you are finished.",
                                    })
                                else:
                                    # Terminate this rollout immediately (recommended for RL training)
                                    logger.debug(f"Rollout {g} terminated: model responded without code blocks (enable_correction_feedback=False)")
                                    final_answer_text[g] = ""  # Mark as failed
                            all_done = False
                            continue

                        # Execute code blocks for this rollout
                        for block_type, code in code_blocks:
                            if block_type not in ("python", "bash"):
                                continue
                            if self.config.debug:
                                print_code_block(code, language=block_type)
                            if block_type == "python":
                                execution = await repls[g].execute(code)
                            else:
                                execution = await repls[g].execute_bash(code)
                            num_code_blocks[g] += 1
                            reward = getattr(execution, "reward", 0.0) or 0.0
                            step_rewards[g].append(reward)
                            total_reward[g] += reward
                            has_error = getattr(execution, "error", None) is not None
                            if has_error:
                                num_errors[g] += 1
                            
                            # Phase 4: Update rollout state after execution
                            if rollout_states and g < len(rollout_states):
                                # Check for format violations
                                has_format_violation = parsers.has_hallucinated_repl(response, allow_think=self.config.enable_reasoning)
                                format_violation_type = "hallucinated_tags" if has_format_violation else None
                                
                                rollout_states[g].record_execution(
                                    success=not has_error,
                                    reward=reward,
                                    has_format_violation=has_format_violation,
                                    format_violation_type=format_violation_type
                                )
                                rollout_states[g].num_turns = turn_index + 1
                                
                                # Check termination policy
                                should_terminate, reason = self._check_termination_policy(
                                    rollout_states[g], rollout_states, turn_index
                                )
                                if should_terminate:
                                    rollout_states[g].mark_failed(reason)
                                    final_answer_text[g] = f"Terminated: {reason}"
                                    logger.info(f"Rollout {g} terminated: {reason}")
                                
                                # Persist rollout state update
                                if self.data_inserter and hasattr(self.data_inserter, 'update_rollout'):
                                    try:
                                        await self.data_inserter.update_rollout(rollout_states[g])
                                    except Exception as e:
                                        logger.warning(f"Failed to update rollout state: {e}")
                            
                            tool_response = self.format_tool_response(execution, code)
                            turns[g].append(Turn(role="tool", content=tool_response, code=code, execution=execution, turn_index=len(turns[g])))
                            messages[g].append({"role": "tool", "content": tool_response})

                        if final_answer_text[g] is None:
                            all_done = False

                    if all_done:
                        break

            except Exception as e:
                logger.error("Error in multi-rollout task %s: %s", task.id, e, exc_info=True)
                # Don't set final_answer_text - let it remain None to mark as failure
                # final_answer_text should only be set when model provides <final_answer>
            finally:
                for g in range(G):
                    if "repls" in locals() and g < len(repls):
                        sandbox_states[g] = getattr(repls[g], "state", None)

        # Build TrajectoryResult for each rollout
        results: List[TrajectoryResult] = []
        for g in range(G):
            was_concluded = final_answer_text[g] is not None
            
            # Phase 4: Mark rollout as completed if it finished successfully
            if rollout_states and g < len(rollout_states):
                if was_concluded and rollout_states[g].status == RolloutStatus.ACTIVE:
                    rollout_states[g].mark_completed()
                elif not was_concluded and rollout_states[g].status == RolloutStatus.ACTIVE:
                    rollout_states[g].mark_timeout()
                
                # Update final state
                if self.data_inserter and hasattr(self.data_inserter, 'update_rollout'):
                    try:
                        await self.data_inserter.update_rollout(rollout_states[g])
                    except Exception as e:
                        logger.warning(f"Failed to update final rollout state: {e}")
            
            results.append(TrajectoryResult(
                success=was_concluded,
                final_answer=final_answer_text[g] or "",
                turns=turns[g],
                num_code_blocks=num_code_blocks[g],
                system_prompt=system_prompt,
                total_reward=total_reward[g],
                step_rewards=step_rewards[g],
                num_errors=num_errors[g],
                session_id=str(session_ids[g]) if session_ids[g] is not None else None,
                sandbox_state=sandbox_states[g],
                rollout_id=rollout_states[g].id if rollout_states and g < len(rollout_states) else None,
                rollout_group_id=rollout_group_id,
                rollout_index=g,
            ))

        # Evaluate and compute rewards for ALL rollouts BEFORE persisting
        for g, res in enumerate(results):
            answer_correct = self.evaluate_answer(task, res)
            self.compute_reward(res, answer_correct=answer_correct)
            res.answer_correct = answer_correct

        # Persist all G rollouts for GRPO (same task_id); store rollout metadata for training
        if self.data_inserter:
            for g, res in enumerate(results):
                try:
                    # Merge task metadata (includes expected_answer) with rollout metadata
                    merged_metadata = {
                        "environment": self.name,
                        "model": self.config.main_model,
                        "num_rollouts": G,
                        "rollout_index": g,
                    }
                    if task.metadata:
                        merged_metadata.update(task.metadata)
                    
                    trajectory_id = await self.data_inserter.insert_trajectory(
                        result=res,
                        task_id=task.id,
                        env_name=self.name,
                        metadata=merged_metadata,
                        rollout_id=res.rollout_id,
                        rollout_group_id=rollout_group_id,
                    )
                    
                    # Phase 4: Link rollout to trajectory
                    if rollout_states and g < len(rollout_states) and hasattr(self.data_inserter, 'link_rollout_to_trajectory'):
                        try:
                            await self.data_inserter.link_rollout_to_trajectory(
                                rollout_states[g].id,
                                trajectory_id
                            )
                            logger.debug(f"Linked rollout {rollout_states[g].id} to trajectory {trajectory_id}")
                        except Exception as e:
                            logger.warning(f"Failed to link rollout to trajectory: {e}")
                    
                    if trajectory_id and res.session_id and res.sandbox_state and hasattr(self.data_inserter, "insert_sandbox_session"):
                        try:
                            await self.data_inserter.insert_sandbox_session(
                                session_state=res.sandbox_state,
                                environment=self.name,
                                trajectory_id=trajectory_id,
                                rollout_id=res.rollout_id,
                                rollout_group_id=rollout_group_id,
                            )
                        except Exception:
                            pass
                    if self.config.dataset.output_sharegpt and hasattr(self.data_inserter, "insert_sharegpt_dataset"):
                        # Only insert ShareGPT for successful rollouts with correct answers
                        # For tasks with expected answers: skip if answer_correct=False
                        # For tasks without expected answers (e.g., SWE): use reward threshold
                        should_export = False
                        if res.success and res.final_answer:
                            expected_answer = self.get_expected_answer(task)
                            if expected_answer is not None:
                                # Task has expected answer - check correctness
                                should_export = res.answer_correct is not False
                            else:
                                # Task has no expected answer (e.g., SWE) - use reward threshold
                                # Export if total_reward > 0.5 (indicates good quality trajectory)
                                should_export = res.total_reward > 0.5
                        
                        if should_export:
                            conversations = [{"from": "system", "value": res.system_prompt}]
                            role_map = {"user": "human", "assistant": "gpt", "tool": "tool"}
                            
                            # Convert turns to ShareGPT format, filtering out correction prompts and their preceding bad responses
                            prev_role = "system"
                            skip_next_assistant = False
                            
                            for i, turn in enumerate(res.turns):
                                sharegpt_role = role_map.get(turn.role, "unknown")
                                
                                # Check if this is a correction prompt
                                if turn.role == "user" and "[System]" in turn.content:
                                    # Skip this correction prompt
                                    # Also mark to skip the next assistant response (which was the bad one before this)
                                    # Actually, the bad assistant response is BEFORE this, so we need to remove it
                                    if conversations and conversations[-1]["from"] == "gpt":
                                        # Remove the previous assistant message that triggered the correction
                                        removed = conversations.pop()
                                        logger.debug(
                                            f"Removed assistant message before correction prompt for task {task.id}"
                                        )
                                        # Update prev_role to the new last message
                                        prev_role = conversations[-1]["from"] if conversations else "system"
                                    # Skip adding this correction prompt
                                    continue
                                
                                # Reject assistant messages with markdown code blocks (should use XML tags)
                                if turn.role == "assistant":
                                    import re
                                    if re.search(r"```(?:python|py|bash|sh)", turn.content):
                                        logger.warning(
                                            f"ShareGPT validation failed for task {task.id}: "
                                            f"assistant message contains markdown code blocks (should use XML tags). Skipping insertion."
                                        )
                                        break
                                    
                                    # Reject assistant messages with leading plain text (should start with tags)
                                    # Allow: <python>, <bash>, <think>, <final_answer>
                                    # Reject: Plain text before any tags
                                    content_stripped = turn.content.lstrip()
                                    if content_stripped and not content_stripped.startswith(('<python>', '<bash>', '<think>', '<final_answer>')):
                                        # Check if there are any valid tags later in the content
                                        has_code_tags = bool(re.search(r'<(?:python|bash)>', content_stripped))
                                        has_final_answer = bool(re.search(r'<final_answer>', content_stripped))
                                        
                                        if has_code_tags or has_final_answer:
                                            logger.warning(
                                                f"ShareGPT validation failed for task {task.id}: "
                                                f"assistant message has plain text before tags (should start with <python>, <bash>, <think>, or <final_answer>). Skipping insertion."
                                            )
                                            break
                                
                                # Handle consecutive tool messages (multiple code blocks in one response)
                                # Merge them into a single tool message for ShareGPT format
                                if sharegpt_role == "tool" and prev_role == "tool":
                                    # Append to the previous tool message
                                    if conversations and conversations[-1]["from"] == "tool":
                                        conversations[-1]["value"] += "\n\n" + turn.content
                                    continue
                                
                                # Validate: consecutive messages from same role should not happen (except tool, handled above)
                                if sharegpt_role == prev_role:
                                    logger.warning(
                                        f"ShareGPT validation failed for task {task.id}: "
                                        f"consecutive {sharegpt_role} messages detected. Skipping insertion."
                                    )
                                    break
                                
                                conversations.append({
                                    "from": sharegpt_role,
                                    "value": turn.content
                                })
                                prev_role = sharegpt_role
                            else:
                                # Additional validation: ensure conversation ends with gpt message containing <final_answer>
                                if len(conversations) > 1:  # More than just system prompt
                                    last_msg = conversations[-1]
                                    if last_msg["from"] != "gpt":
                                        logger.warning(
                                            f"ShareGPT validation failed for task {task.id}: "
                                            f"conversation ends with '{last_msg['from']}' instead of 'gpt'. Skipping insertion."
                                        )
                                    elif "<final_answer>" not in last_msg["value"]:
                                        logger.warning(
                                            f"ShareGPT validation failed for task {task.id}: "
                                            f"last gpt message missing <final_answer> tag. Skipping insertion."
                                        )
                                    else:
                                        # All validations passed - insert to ShareGPT
                                        try:
                                            await self.data_inserter.insert_sharegpt_dataset(
                                                task_id=task.id,
                                                conversations=conversations,
                                                metadata={
                                                    "env": self.name,
                                                    "success": res.success,
                                                    "final_answer": res.final_answer,
                                                    "num_code_blocks": res.num_code_blocks,
                                                    "trajectory_id": str(trajectory_id),
                                                    "num_rollouts": G,
                                                    "rollout_index": g,
                                                },
                                            )
                                        except Exception as e:
                                            logger.warning("Failed to persist ShareGPT for rollout %s task %s: %s", g, task.id, e)
                except Exception as e:
                    logger.warning("Failed to persist rollout for task %s: %s", task.id, e)
            
            # Update rollout states with final rewards (answer evaluation already done above)
            for g, res in enumerate(results):
                if rollout_states and g < len(rollout_states):
                    rollout_states[g].total_reward = res.total_reward
                    if self.data_inserter and hasattr(self.data_inserter, 'update_rollout'):
                        try:
                            await self.data_inserter.update_rollout(rollout_states[g])
                        except Exception as e:
                            logger.warning(f"Failed to update rollout reward: {e}")
            
            # Phase 4: Update rollout group statistics after all rollouts complete
            if rollout_group_id and rollout_states and hasattr(self.data_inserter, 'update_rollout_group_statistics'):
                try:
                    rewards = [state.total_reward for state in rollout_states]
                    status_counts = {
                        'completed': sum(1 for s in rollout_states if s.status == RolloutStatus.COMPLETED),
                        'failed': sum(1 for s in rollout_states if s.status == RolloutStatus.FAILED),
                        'error': sum(1 for s in rollout_states if s.status == RolloutStatus.ERROR),
                        'timeout': sum(1 for s in rollout_states if s.status == RolloutStatus.TIMEOUT),
                    }
                    await self.data_inserter.update_rollout_group_statistics(
                        rollout_group_id, rewards, status_counts
                    )
                    logger.info(f"Updated rollout group {rollout_group_id} statistics")
                except Exception as e:
                    logger.warning(f"Failed to update rollout group statistics: {e}")

        # Select best by total_reward (after rewards are computed)
        best_g = max(range(G), key=lambda g: results[g].total_reward)
        best_result = results[best_g]

        if self.config.debug:
            if best_result.final_answer:
                boxed = self._answer_parser.extract_from_result(best_result)
                print_final_answer(best_result.final_answer, boxed, best_result.answer_correct)
            print_task_result(best_result.success, len(best_result.turns), best_result.num_code_blocks, best_result.answer_correct)

        return best_result

    # ---------------------------------------------------------------------
    # Orchestration helpers
    # ---------------------------------------------------------------------
    def _ensure_orchestrator(self) -> None:
        """Initialize inference service and orchestrator."""
        # Prioritize services container
        if self.services and self.services.inference:
            self._inference_service = self.services.inference
            return

        # Fallback to direct minference orchestration
        if self._orchestrator is not None:
            return

        try:
            from minference.lite.inference import InferenceOrchestrator
            self._orchestrator = InferenceOrchestrator()
            
            # Create a wrapper service for the direct orchestrator to maintain consistent API
            from pythonformer.core.services.inference import ParallelInferenceService
            self._inference_service = ParallelInferenceService(
                llm_client=self.config.get_llm_client(),
                default_model=self.config.main_model,
                default_temperature=self.config.main_temperature,
                default_max_tokens=self.config.main_max_tokens,
                data_inserter=self.data_inserter
            )
        except Exception as exc:  # pragma: no cover
            logger.warning("Failed to initialize Inference: %s", exc)
            self._orchestrator = None
            self._inference_service = None

    async def generate(self, limit: Optional[int] = None) -> EnvironmentRunSummary:
        """Run the environment over tasks selected by :meth:`load_tasks`."""

        await self.setup()
        try:
            tasks = list(self.load_tasks(limit))
            results = await self._run_tasks(tasks)
            successful = sum(1 for r in results if r and r.success)
            failed = sum(1 for r in results if not r or not r.success)
            return EnvironmentRunSummary(
                environment=self.name,
                total_tasks=len(tasks),
                successful=successful,
                failed=failed,
                stats=self.stats,
                results=[r for r in results if r],
            )
        finally:
            await self.finalize()

    async def _run_tasks(self, tasks: Sequence[Task]) -> List[Optional[TrajectoryResult]]:
        semaphore = asyncio.Semaphore(self.max_parallel_rollouts)

        async def _run(task: Task) -> Optional[TrajectoryResult]:
            async with semaphore:
                try:
                    result = await self.run_task(task)
                    self.stats.record(result)
                    return result
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.exception("Task %s failed: %s", task.id, exc)
                    return None

        return list(await asyncio.gather(*[_run(task) for task in tasks]))

    # ---------------------------------------------------------------------
    # Inference utilities
    # ---------------------------------------------------------------------
    async def generate_response(
        self,
        *,
        messages: List[Dict[str, str]],
        system_prompt: str,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """Shared helper for subclasses to invoke the main LLM."""

        if self._inference_service is None:
            raise EnvironmentError("Inference service is not available")

        response = await self._inference_service.generate(
            messages=messages,
            system_prompt=system_prompt,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens
        )

        return response

    # ---------------------------------------------------------------------
    # Reward + verification hooks
    # ---------------------------------------------------------------------
    def compute_reward(
        self,
        result: TrajectoryResult,
        *,
        answer_correct: Optional[bool] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        if not self.enable_rewards or not self._reward_function:
            return None
        metrics = TrajectoryMetrics(
            answer_correct=answer_correct,
            num_turns=len(result.turns),
            num_code_blocks=result.num_code_blocks,
            num_errors=result.num_errors,
            max_turns=self.config.repl.max_turns,
            intermediate_rewards=result.step_rewards,
            success=result.success,
        )
        reward_result = self._reward_function.compute(metrics)
        result.total_reward = reward_result.get("total_reward", result.total_reward)
        final_step = reward_result.get("final_step_reward")
        if final_step is not None:
            result.step_rewards.append(final_step)
        return reward_result.get("metadata")

    def verify_answer(self, result: TrajectoryResult, task: Task) -> Optional[bool]:
        """Optional hook for subclasses to validate final answers."""

        return None

    # ---------------------------------------------------------------------
    # REPL helpers (optional default implementation)
    # ---------------------------------------------------------------------
    @asynccontextmanager
    async def repl_session(
        self,
        *,
        context: Optional[str] = None,
        enable_bash: bool = False,
        sub_agent_config: Optional[Dict[str, Any]] = None,
    ) -> AsyncIterator[SandboxSession]:
        """Create a single async sandbox session. Requires services.sandbox (inject via ServiceContainer)."""
        if not self.services or not self.services.sandbox:
            raise EnvironmentError(
                "Sandbox service is required. Pass services=ServiceContainer(sandbox=...) when creating the environment."
            )
        session_id = await self.services.sandbox.create_session(
            context=context,
            max_output_chars=self.config.repl.max_output_chars,
            sub_agent_config=sub_agent_config,
            enable_bash=enable_bash,
        )
        try:
            yield SandboxSession(self.services.sandbox, session_id)
        finally:
            await self.services.sandbox.delete_session(session_id)

    @asynccontextmanager
    async def repl_sessions(
        self,
        *,
        context: Optional[str] = None,
        enable_bash: bool = False,
        sub_agent_config: Optional[Dict[str, Any]] = None,
        num_sessions: int = 1,
    ) -> AsyncIterator[List[SandboxSession]]:
        """Create multiple async sandbox sessions (e.g. for parallel rollouts). Requires services.sandbox."""
        if num_sessions < 1:
            yield []
            return
        if not self.services or not self.services.sandbox:
            raise EnvironmentError(
                "Sandbox service is required. Pass services=ServiceContainer(sandbox=...) when creating the environment."
            )
        session_ids: List[str] = []
        try:
            # Create sessions with small delay to avoid overwhelming server
            for i in range(num_sessions):
                sid = await self.services.sandbox.create_session(
                    context=context,
                    max_output_chars=self.config.repl.max_output_chars,
                    sub_agent_config=sub_agent_config,
                    enable_bash=enable_bash,
                )
                session_ids.append(sid)
                # Small delay every 10 sessions to avoid rate limiting
                if (i + 1) % 10 == 0 and i + 1 < num_sessions:
                    await asyncio.sleep(0.1)
            yield [SandboxSession(self.services.sandbox, sid) for sid in session_ids]
        finally:
            for sid in session_ids:
                try:
                    await self.services.sandbox.delete_session(sid)
                except Exception as e:
                    logger.warning("Failed to delete session %s: %s", sid, e)

    # ------------------------------------------------------------------
    # Response parsing utilities (ported from legacy pipeline)
    # ------------------------------------------------------------------
    @staticmethod
    def _extract_python_blocks(text: str) -> List[str]:
        return parsers.extract_python_blocks(text)

    @staticmethod
    def _extract_boxed_answers(text: str) -> List[str]:
        return parsers.extract_boxed_answers(text)

    @staticmethod
    def _extract_final_answer(text: str) -> Optional[str]:
        return parsers.extract_final_answer(text)

    @staticmethod
    def _has_hallucinated_repl(text: str) -> bool:
        return parsers.has_hallucinated_repl(text)

    async def run(self, limit: Optional[int] = None) -> EnvironmentRunSummary:
        """Run the environment on a batch of tasks."""
        await self.setup()
        tasks = list(self.load_tasks(limit))
        
        if self.config.debug and tasks:
            task = tasks[0]
            print_task_start(task.id, task.prompt, getattr(task, 'expected_answer', None))
            print_messages([{"role": "system", "content": self.build_system_prompt(task)},
                           {"role": "user", "content": self.format_initial_message(task)}],
                           title="Initial Messages", truncate=False)
        
        # Run tasks in parallel
        results = await self._run_tasks(tasks)
        
        # Filter out None results and handle persistence
        valid_results = [r for r in results if r is not None]
        
        async def persist_result(task: Task, result: TrajectoryResult):
            if not self.data_inserter:
                return
            
            # Merge task metadata (includes expected_answer) with environment metadata
            merged_metadata = {"environment": self.name, "model": self.config.main_model}
            if task.metadata:
                merged_metadata.update(task.metadata)
                
            trajectory_id = await self.data_inserter.insert_trajectory(
                result=result,
                task_id=task.id,
                env_name=self.name,
                metadata=merged_metadata
            )
            
            # Record sandbox session if available
            if result.session_id and result.sandbox_state:
                try:
                    await self.data_inserter.insert_sandbox_session(
                        session_state=result.sandbox_state,
                        environment=self.name,
                        trajectory_id=trajectory_id
                    )
                except Exception as e:
                    logging.getLogger("pythonformer.envs").error(f"Error recording sandbox session: {e}")
            
            # Insert ShareGPT dataset if enabled (only for successful rollouts with correct answers)
            # For tasks with expected answers: skip if answer_correct=False
            # For tasks without expected answers (e.g., SWE): use reward threshold
            should_export_sharegpt = False
            if self.config.dataset.output_sharegpt and result.success and result.final_answer:
                expected_answer = self.get_expected_answer(task)
                if expected_answer is not None:
                    # Task has expected answer - check correctness
                    should_export_sharegpt = result.answer_correct is not False
                else:
                    # Task has no expected answer (e.g., SWE) - use reward threshold
                    # Export if total_reward > 0.5 (indicates good quality trajectory)
                    should_export_sharegpt = result.total_reward > 0.5
            
            if should_export_sharegpt:
                conversations = [{"from": "system", "value": result.system_prompt}]
                role_map = {"user": "human", "assistant": "gpt", "tool": "tool"}
                
                # Convert turns to ShareGPT format, filtering out correction prompts and their preceding bad responses
                prev_role = "system"
                valid_conversation = True
                
                for turn in result.turns:
                    sharegpt_role = role_map.get(turn.role, "unknown")
                    
                    # Check if this is a correction prompt
                    if turn.role == "user" and "[System]" in turn.content:
                        # Remove the previous assistant message that triggered the correction
                        if conversations and conversations[-1]["from"] == "gpt":
                            removed = conversations.pop()
                            logger.debug(
                                f"Removed assistant message before correction prompt for task {task.id}"
                            )
                            # Update prev_role to the new last message
                            prev_role = conversations[-1]["from"] if conversations else "system"
                        # Skip adding this correction prompt
                        continue
                    
                    # Validate: consecutive messages from same role should not happen
                    if sharegpt_role == prev_role:
                        logger.warning(
                            f"ShareGPT validation failed for task {task.id}: "
                            f"consecutive {sharegpt_role} messages detected. Skipping insertion."
                        )
                        valid_conversation = False
                        break
                    
                    conversations.append({
                        "from": sharegpt_role,
                        "value": turn.content
                    })
                    prev_role = sharegpt_role
                
                # Only insert if validation passed and we have meaningful content
                if valid_conversation and len(conversations) > 1:  # More than just system prompt
                    await self.data_inserter.insert_sharegpt_dataset(
                        task_id=task.id,
                        conversations=conversations,
                        metadata={
                            "env": self.name,
                            "success": result.success,
                            "final_answer": result.final_answer,
                            "num_code_blocks": result.num_code_blocks
                        }
                    )

        # Bulk persist results (skip when num_rollouts > 1: multi-rollout already persisted all G in _run_multi_rollout_task)
        if self.data_inserter and self.num_rollouts == 1:
            persist_coros = []
            for task, result in zip(tasks, results):
                if result:
                    persist_coros.append(persist_result(task, result))
            if persist_coros:
                await asyncio.gather(*persist_coros)

        summary = EnvironmentRunSummary(
            environment=self.name,
            total_tasks=len(tasks),
            successful=sum(1 for r in valid_results if r.success),
            failed=sum(1 for r in valid_results if not r.success),
            num_errors=sum(1 for r in valid_results if not r.success),
            stats=self.stats,
            results=valid_results,
        )
        
        # Auto-generate rollout tracking report if rollouts were used
        if self.data_inserter and self.num_rollouts > 1:
            try:
                logger.info("Generating rollout tracking report...")
                import subprocess
                import sys
                result = subprocess.run(
                    [sys.executable, "scripts/generate_rollout_summary.py"],
                    capture_output=True,
                    text=True,
                    timeout=30
                )
                if result.returncode == 0:
                    print("\n" + result.stdout)
                else:
                    logger.warning(f"Rollout report generation failed: {result.stderr}")
            except Exception as e:
                logger.warning(f"Failed to generate rollout report: {e}")
        
        return summary


def register_environment(
    *,
    name: Optional[str] = None,
    env_type: Optional[EnvironmentType] = None,
) -> Callable[[Type[EnvT]], Type[EnvT]]:
    """Convenience decorator that proxies to the global registry."""

    return ENVIRONMENTS.register(name=name, env_type=env_type)


__all__ = [
    "Environment",
    "EnvironmentError",
    "EnvironmentRegistry",
    "EnvironmentRunSummary",
    "Task",
    "TrajectoryState",
    "ENVIRONMENTS",
    "register_environment",
]

Environment.model_rebuild()
TrajectoryState.model_rebuild()
EnvironmentRunSummary.model_rebuild()
