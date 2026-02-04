"""Core models re-exported for convenience.

This module exposes all core models from their respective submodules,
including the Entity base classes and database models.
"""

# Base entity classes
from pythonformer.core.models.entity import Entity, DBEntity, SQLMODEL_AVAILABLE

# Execution models
from pythonformer.core.models.execution import (
    ExecutionResult,
    ExecutionResultDB,
    SubAgentCall,
    SubAgentCallDB,
)

# Parser protocols
from pythonformer.core.models.parsers import (
    AnswerParser,
    AnswerVerifier,
    BoxedAnswerParser,
    SimpleEqualityVerifier,
)

# Trajectory models
from pythonformer.core.models.trajectory import (
    PipelineStats,
    TrajectoryMetrics,
    TrajectoryResult,
    TrajectoryResultDB,
    Turn,
    TurnDB,
    RolloutStatus,
    RolloutState,
    RolloutGroup,
    RolloutGroupDB,
    RolloutStateDB,
)

# Environment models
from pythonformer.core.models.tasks import (
    TaskMetadata,
    TestResult,
    CodePatch,
)

# Sandbox models
from pythonformer.core.models.sandbox import (
    # Enums
    SandboxBackend,
    SessionStatus,
    # Configuration
    ResourceConfig,
    TimeoutConfig,
    RewardConfig,
    SubAgentConfig,
    SessionConfig,
    SandboxConfig,
    # State
    ExecutionMetrics,
    SessionMetrics,
    InterpreterState,
    EpisodeState,
    SessionState,
)


__all__ = [
    # Entity base classes
    "Entity",
    "DBEntity",
    "SQLMODEL_AVAILABLE",
    # Execution
    "ExecutionResult",
    "ExecutionResultDB",
    "SubAgentCall",
    "SubAgentCallDB",
    # Parsers
    "AnswerParser",
    "AnswerVerifier",
    "BoxedAnswerParser",
    "SimpleEqualityVerifier",
    # Trajectory
    "Turn",
    "TurnDB",
    "TrajectoryResult",
    "TrajectoryResultDB",
    "PipelineStats",
    "TrajectoryMetrics",
    "RolloutStatus",
    "RolloutState",
    "RolloutGroup",
    "RolloutGroupDB",
    "RolloutStateDB",
    # Environment
    "TaskMetadata",
    "TestResult",
    "CodePatch",
    # Sandbox - Enums
    "SandboxBackend",
    "SessionStatus",
    # Sandbox - Configuration
    "ResourceConfig",
    "TimeoutConfig",
    "RewardConfig",
    "SubAgentConfig",
    "SessionConfig",
    "SandboxConfig",
    # Sandbox - State
    "ExecutionMetrics",
    "SessionMetrics",
    "InterpreterState",
    "EpisodeState",
    "SessionState",
]

