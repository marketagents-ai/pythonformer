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
    repl: REPLSettings = Field(default_factory=REPLSettings)
    sub_llm: SubLLMSettings = Field(default_factory=SubLLMSettings)
    dataset: DatasetSettings = Field(default_factory=DatasetSettings)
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
]
