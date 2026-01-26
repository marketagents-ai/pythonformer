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
)

# Environment models
from pythonformer.core.models.tasks import (
    TaskMetadata,
    TestResult,
    CodePatch,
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
    # Environment
    "TaskMetadata",
    "TestResult",
    "CodePatch",
]
