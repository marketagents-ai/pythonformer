"""Pydantic environment configuration models."""

from __future__ import annotations

from enum import Enum
from typing import Dict, Optional

from pydantic import BaseModel, ConfigDict, Field


class EnvironmentType(Enum):
    """Task environment types."""
    MATH_PYTHON = "math-python"
    OOLONG = "oolong"
    HOTPOTQA = "hotpotqa"
    CODE = "code"
    SWE = "swe"
    CUSTOM = "custom"



class LLMClientType(Enum):
    """Supported LLM clients."""
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    LITELLM = "litellm"


class REPLSettings(BaseModel):
    """Configuration for the Python REPL sandbox."""

    model_config = ConfigDict(validate_assignment=True)

    server_url: str = "http://localhost:5003"
    max_output_chars: int = 8192
    max_output_lines: int = 500
    timeout_seconds: int = 120
    max_turns: int = 20


class SubLLMSettings(BaseModel):
    """Configuration for sub-LLM helper calls."""

    model_config = ConfigDict(validate_assignment=True)

    model: str = "Hermes-4-70B"
    client: LLMClientType = LLMClientType.LITELLM
    max_parallel: int = 8
    timeout_seconds: int = 60
    max_tokens: int = 4096
    temperature: float = 0.7


class RolloutTerminationPolicy(BaseModel):
    """Configurable policies for early rollout termination.
    
    Focus on clear, actionable rules that prevent training on erroneous trajectories.
    """
    
    model_config = ConfigDict(validate_assignment=True)
    
    # Format adherence (PRIMARY POLICY - bare minimum quality)
    terminate_on_format_violation: bool = Field(
        default=True,
        description="Terminate immediately if model violates format rules (hallucinated tags, malformed XML)"
    )
    max_format_violations: int = Field(
        default=1,
        ge=0,
        description="Maximum number of format violations before termination (if not immediate)"
    )
    
    # Error-based termination (PRIMARY POLICIES)
    max_consecutive_errors: int = Field(
        default=3,
        ge=1,
        description="Terminate after N consecutive code execution errors (syntax, runtime, etc.)"
    )
    max_total_errors: int = Field(
        default=5,
        ge=1,
        description="Terminate after N total errors in the rollout, regardless of recovery"
    )
    
    # Turn-based termination
    enable_max_turns_termination: bool = Field(
        default=True,
        description="Terminate when max_turns reached without final answer (already implicit, but tracked)"
    )
    
    # Code quality filters
    min_code_blocks_before_answer: int = Field(
        default=1,
        ge=0,
        description="Require at least N successful code executions before accepting final answer"
    )
    
    # Comparative termination (TODO - Future Enhancement)
    enable_comparative_termination: bool = Field(
        default=False,
        description="[TODO] Enable termination based on comparison with other rollouts in batch"
    )
    comparative_error_threshold: int = Field(
        default=3,
        ge=1,
        description="[TODO] If enabled, terminate if this rollout has N more errors than the best rollout"
    )
    comparative_turn_threshold: int = Field(
        default=3,
        ge=1,
        description="[TODO] If enabled, terminate if this rollout is N turns behind best completed rollout"
    )


class DatasetSettings(BaseModel):
    """Dataset ingestion and output controls."""

    model_config = ConfigDict(validate_assignment=True)

    environment: EnvironmentType = EnvironmentType.CUSTOM
    dataset_name: Optional[str] = None
    dataset_config: Optional[str] = None
    dataset_split: str = "train"
    dataset_seed: Optional[int] = None
    field_mapping: Dict[str, Optional[str]] = Field(
        default_factory=lambda: {
            "id": "id",
            "prompt": "input",
            "expected_answer": "output",
            "context": None,
        }
    )
    context_processor: Optional[str] = None
    filter_repos: Optional[list[str]] = None
    skip_docker: bool = False
    batch_size: int = 4
    num_rollouts: int = 1
    """Number of parallel rollouts per task (for GRPO / best-of-N). Default 1 = single trajectory."""
    limit: Optional[int] = None
    include_instructions: bool = True
    output_dir: str = "outputs/pythonformer"
    output_sharegpt: bool = True
    mask_observations: bool = False
    enable_rewards: bool = True
    reward_function: str = "simple"


class EnvConfig(BaseModel):
    """Top-level environment configuration used by Environment subclasses."""

    model_config = ConfigDict(validate_assignment=True)

    name: str
    main_model: str = "gpt-4o"
    main_client: LLMClientType = LLMClientType.OPENAI
    main_temperature: float = 0.7
    main_max_tokens: int = 8192
    enable_reasoning: bool = Field(
        default=False,
        description="Allow model to use <think>...</think> blocks for chain-of-thought reasoning"
    )
    enable_correction_feedback: bool = Field(
        default=False,
        description="If True, add correction prompts when model responds without code. "
                   "If False, terminate rollout immediately (recommended for RL training with parallel rollouts)."
    )
    repl: REPLSettings = Field(default_factory=REPLSettings)
    sub_llm: SubLLMSettings = Field(default_factory=SubLLMSettings)
    dataset: DatasetSettings = Field(default_factory=DatasetSettings)
    rollout_termination_policy: RolloutTerminationPolicy = Field(
        default_factory=RolloutTerminationPolicy,
        description="Policy for early termination of failing rollouts"
    )
    debug: bool = False

    def get_llm_client(self):
        """Return the minference client enum matching the configured main client."""

        from minference.lite.models import LLMClient

        return {
            LLMClientType.OPENAI: LLMClient.openai,
            LLMClientType.ANTHROPIC: LLMClient.anthropic,
            LLMClientType.LITELLM: LLMClient.litellm,
        }[self.main_client]

    def get_sub_llm_client(self):
        """Return the minference client enum for sub-LLM requests."""

        from minference.lite.models import LLMClient

        return {
            LLMClientType.OPENAI: LLMClient.openai,
            LLMClientType.ANTHROPIC: LLMClient.anthropic,
            LLMClientType.LITELLM: LLMClient.litellm,
        }[self.sub_llm.client]


__all__ = [
    "EnvConfig",
    "DatasetSettings",
    "REPLSettings",
    "SubLLMSettings",
    "RolloutTerminationPolicy",
]
