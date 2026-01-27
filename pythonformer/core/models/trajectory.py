"""Trajectory models for Pythonformer.

This module defines the core trajectory-related entities:
- Turn: A single conversation turn (user/assistant/tool)
- TrajectoryResult: Complete result of a trajectory rollout
- PipelineStats: Aggregate statistics for batch processing
- TrajectoryMetrics: Metrics for reward calculation

All models inherit from Entity or DBEntity for consistent UUID generation,
timestamps, and serialization support.
"""
from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Dict, List, Optional
from uuid import UUID
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from pythonformer.core.models.execution import ExecutionResult

from pydantic import Field

# SQLModel is optional - only needed for database operations
try:
    from sqlmodel import Field as SQLField
    SQLMODEL_AVAILABLE = True
except ImportError:
    SQLField = Field  # type: ignore
    SQLMODEL_AVAILABLE = False

from pythonformer.core.models.entity import Entity, DBEntity


class Turn(Entity):
    """A single turn in the conversation.
    
    Represents one message in the multi-turn conversation between
    user, assistant, and tool (REPL).
    """
    role: str = Field(..., description='Role: "user", "assistant", or "tool"')
    content: str = Field(..., description="Message content")
    code: Optional[str] = Field(default=None, description="Code extracted from this turn")
    turn_index: int = Field(default=0, description="Position in trajectory (0-indexed)")
    execution: Optional[Any] = Field(default=None, description="Execution result if this was a tool turn")


class TurnDB(DBEntity, table=True):
    """Database model for Turn."""
    __tablename__ = "turns"
    
    trajectory_id: Optional[UUID] = SQLField(
        default=None, 
        foreign_key="trajectories.id",
        index=True,
        description="Parent trajectory ID"
    )
    role: str = SQLField(..., description='Role: "user", "assistant", or "tool"')
    content: str = SQLField(..., description="Message content")
    code: Optional[str] = SQLField(default=None, description="Code extracted from this turn")
    turn_index: int = SQLField(default=0, description="Position in trajectory")


class TrajectoryResult(Entity):
    """Result of generating a trajectory.
    
    Captures the complete outcome of a multi-turn reasoning trajectory,
    including all conversation turns, final answer, and reward information.
    """
    # Success tracking
    success: bool = Field(..., description="Whether trajectory completed successfully")
    final_answer: str = Field(default="", description="Extracted final answer")
    turns: List[Turn] = Field(default_factory=list, description="Conversation turns")
    
    # Execution metrics
    num_code_blocks: int = Field(default=0, description="Number of code blocks executed")
    num_errors: int = Field(default=0, description="Count of execution errors")
    
    # Task context
    task_id: Optional[str] = Field(default=None, description="Associated task ID")
    environment: Optional[str] = Field(default=None, description="Environment name")
    system_prompt: str = Field(default="", description="System prompt used for this trajectory")
    
    # Reward tracking
    total_reward: float = Field(default=0.0, description="Cumulative reward across all steps")
    step_rewards: List[float] = Field(default_factory=list, description="Per-step reward values")
    
    # Model tracking
    model_name: Optional[str] = Field(default=None, description="LLM model used")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Flexible metadata")
    
    # Sandbox tracking
    session_id: Optional[str] = Field(default=None, description="ID of the sandbox session used")
    sandbox_state: Optional[Any] = Field(default=None, description="Final state of the sandbox session")


class TrajectoryResultDB(DBEntity, table=True):
    """Database model for TrajectoryResult."""
    __tablename__ = "trajectories"
    
    # Task reference
    task_id: Optional[str] = SQLField(default=None, index=True, description="Associated task ID")
    environment: Optional[str] = SQLField(default=None, index=True, description="Environment name")
    
    # Core fields
    success: bool = SQLField(..., description="Whether trajectory completed successfully")
    final_answer: str = SQLField(default="", description="Extracted final answer")
    num_code_blocks: int = SQLField(default=0, description="Number of code blocks executed")
    system_prompt: str = SQLField(default="", description="System prompt used")
    num_errors: int = SQLField(default=0, description="Count of execution errors")
    
    # Reward fields
    total_reward: float = SQLField(default=0.0, description="Cumulative reward")
    step_rewards_json: str = SQLField(default="[]", description="JSON-encoded per-step rewards")
    
    # Model tracking
    model_name: Optional[str] = SQLField(default=None, index=True, description="LLM model used")
    metadata_json: str = SQLField(default="{}", description="JSON-encoded metadata")
    
    @property
    def step_rewards(self) -> List[float]:
        """Deserialize step rewards from JSON."""
        return json.loads(self.step_rewards_json) if self.step_rewards_json else []
    
    @step_rewards.setter
    def step_rewards(self, value: List[float]) -> None:
        """Serialize step rewards to JSON."""
        self.step_rewards_json = json.dumps(value)

    @property
    def metadata(self) -> Dict[str, Any]:
        """Deserialize metadata from JSON."""
        return json.loads(self.metadata_json) if self.metadata_json else {}

    @metadata.setter
    def metadata(self, value: Dict[str, Any]) -> None:
        """Serialize metadata to JSON."""
        self.metadata_json = json.dumps(value)


class PipelineStats(Entity):
    """Track pipeline statistics across multiple trajectories."""
    total: int = Field(default=0, description="Total trajectories processed")
    successful: int = Field(default=0, description="Successful trajectories")
    failed: int = Field(default=0, description="Failed trajectories")
    answers_correct: int = Field(default=0, description="Correct answers")
    answers_incorrect: int = Field(default=0, description="Incorrect answers")
    answers_unknown: int = Field(default=0, description="Unknown (no expected answer)")
    avg_turns: float = Field(default=0.0, description="Average turns per trajectory")
    avg_code_blocks: float = Field(default=0.0, description="Average code blocks per trajectory")
    total_turns: int = Field(default=0, description="Total turns across all trajectories")
    total_code_blocks: int = Field(default=0, description="Total code blocks executed")

    def record(
        self, result: TrajectoryResult, answer_correct: Optional[bool] = None
    ) -> None:
        """Record a trajectory result."""
        self.total += 1
        if result.success:
            self.successful += 1
        else:
            self.failed += 1

        # Track answer correctness
        if answer_correct is True:
            self.answers_correct += 1
        elif answer_correct is False:
            self.answers_incorrect += 1
        else:
            self.answers_unknown += 1

        self.total_turns += len(result.turns)
        self.total_code_blocks += result.num_code_blocks
        self.avg_turns = (
            self.total_turns / self.total if self.total > 0 else 0.0
        )
        self.avg_code_blocks = (
            self.total_code_blocks / self.total if self.total > 0 else 0.0
        )

    def report(self) -> str:
        """Generate a human-readable statistics report."""
        success_rate = (
            (self.successful / self.total * 100) if self.total > 0 else 0
        )
        validated = self.answers_correct + self.answers_incorrect
        accuracy = (
            (self.answers_correct / validated * 100) if validated > 0 else 0
        )
        return f"""
=== Pipeline Statistics ===
Total processed:    {self.total:,}
Successful:         {self.successful:,}
Failed:             {self.failed:,}
Success rate:       {success_rate:.1f}%
Avg turns:          {self.avg_turns:.1f}
Avg code blocks:    {self.avg_code_blocks:.1f}

=== Answer Validation ===
Correct:            {self.answers_correct:,}
Incorrect:          {self.answers_incorrect:,}
Unknown:            {self.answers_unknown:,}
Accuracy:           {accuracy:.1f}% (of {validated} validated)
"""


class TrajectoryMetrics(Entity):
    """Metrics extracted from a trajectory for reward calculation."""
    answer_correct: Optional[bool] = Field(
        default=None, description="True/False/None (unknown)"
    )
    num_turns: int = Field(..., description="Number of turns in trajectory")
    num_code_blocks: int = Field(..., description="Number of code blocks executed")
    num_errors: int = Field(..., description="Number of execution errors")
    max_turns: int = Field(..., description="Maximum turns allowed (config)")
    intermediate_rewards: List[Any] = Field(
        default_factory=list, description="Per-step rewards from execution"
    )
    success: bool = Field(..., description="Whether trajectory completed")


__all__ = [
    "Turn",
    "TurnDB",
    "TrajectoryResult", 
    "TrajectoryResultDB",
    "PipelineStats", 
    "TrajectoryMetrics",
]
