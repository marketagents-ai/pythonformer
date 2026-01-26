"""Execution models for sandbox interactions.

These models capture the results of code execution and sub-agent calls.
All models inherit from Entity or DBEntity for consistent UUID generation and serialization.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional
from uuid import UUID

from pydantic import Field

# SQLModel is optional - only needed for database operations
try:
    from sqlmodel import Field as SQLField
    SQLMODEL_AVAILABLE = True
except ImportError:
    SQLField = Field  # type: ignore
    SQLMODEL_AVAILABLE = False

from pythonformer.core.models.entity import Entity, DBEntity


class SubAgentCall(Entity):
    """Record of a sub-agent invocation."""
    task: str = Field(..., description="Task description for sub-agent")
    system_prompt: Optional[str] = Field(default=None, description="System prompt used")
    response: str = Field(default="", description="Sub-agent response")


class SubAgentCallDB(DBEntity, table=True):
    """Database model for SubAgentCall."""
    __tablename__ = "sub_agent_calls"
    
    execution_id: Optional[UUID] = SQLField(
        default=None,
        foreign_key="executions.id",
        index=True,
        description="Parent execution ID"
    )
    task: str = SQLField(..., description="Task description for sub-agent")
    system_prompt: Optional[str] = SQLField(default=None, description="System prompt used")
    response: str = SQLField(default="", description="Sub-agent response")


class ExecutionResult(Entity):
    """Result from code execution.

    Contains output, errors, state snapshots, and metadata about the execution.
    """
    success: bool = Field(..., description="Whether execution succeeded")
    output: str = Field(default="", description="Standard output")
    error: Optional[str] = Field(default=None, description="Error message if any")
    truncated: bool = Field(default=False, description="Whether output was truncated")
    execution_time_ms: int = Field(default=0, description="Execution time in milliseconds")
    answer: Optional[Dict[str, Any]] = Field(default=None, description="Extracted answer")
    files_created: List[str] = Field(default_factory=list, description="Files created")
    variables: Dict[str, str] = Field(default_factory=dict, description="Variable snapshot")
    state: Dict[str, Any] = Field(
        default_factory=lambda: {
            "variables": {},
            "functions": {},
            "classes": {},
            "modules": [],
        },
        description="Complete interpreter state"
    )
    state_formatted: str = Field(default="(empty state)", description="Formatted state string")
    sub_agent_calls: List[SubAgentCall] = Field(
        default_factory=list, description="Sub-agent invocations"
    )
    
    # RLM-style fields for reinforcement learning / multi-turn agents
    done: bool = Field(default=False, description="Whether episode is complete")
    final_answer: Optional[str] = Field(default=None, description="Final answer if done")
    iteration: int = Field(default=0, description="Current iteration count")
    reward: float = Field(default=0.0, description="Reward for this step")
    episode_state: Dict[str, Any] = Field(
        default_factory=dict, description="Persistent episode state"
    )


class ExecutionResultDB(DBEntity, table=True):
    """Database model for ExecutionResult."""
    __tablename__ = "executions"
    
    # Reference to parent turn/trajectory
    turn_id: Optional[UUID] = SQLField(
        default=None,
        foreign_key="turns.id",
        index=True,
        description="Parent turn ID"
    )
    
    # Core fields
    success: bool = SQLField(..., description="Whether execution succeeded")
    output: str = SQLField(default="", description="Standard output")
    error: Optional[str] = SQLField(default=None, description="Error message")
    truncated: bool = SQLField(default=False, description="Whether output was truncated")
    execution_time_ms: int = SQLField(default=0, description="Execution time in ms")
    
    # JSON-serialized complex fields
    files_created_json: str = SQLField(default="[]", description="JSON files list")
    variables_json: str = SQLField(default="{}", description="JSON variables")
    state_json: str = SQLField(default="{}", description="JSON interpreter state")
    state_formatted: str = SQLField(default="(empty state)", description="Formatted state")
    
    # RL fields
    done: bool = SQLField(default=False, description="Episode complete")
    final_answer: Optional[str] = SQLField(default=None, description="Final answer")
    iteration: int = SQLField(default=0, description="Iteration count")
    reward: float = SQLField(default=0.0, description="Step reward")
    episode_state_json: str = SQLField(default="{}", description="JSON episode state")


__all__ = [
    "SubAgentCall",
    "SubAgentCallDB", 
    "ExecutionResult",
    "ExecutionResultDB",
]
