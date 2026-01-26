"""Core module for Pythonformer shared abstractions.

This module re-exports the core entities, services, and models for
convenient access throughout the codebase.
"""

# Entity base classes
from pythonformer.core.models import Entity, DBEntity, SQLMODEL_AVAILABLE

# Services
from pythonformer.core.services import (
    REPLSandbox,
    REPLClient,
    SandboxService,
    ServiceContainer,
    StorageService,
    SQLStorageService,
    EnvStorageService,
    StorageSession,
    STORAGE_AVAILABLE,
)

# Rewards
from pythonformer.core.rewards import (
    RewardFunction,
    TrajectoryMetrics,
    get_reward_function,
)

# Models
from pythonformer.core.models import (
    Turn,
    TurnDB,
    TrajectoryResult,
    TrajectoryResultDB,
    PipelineStats,
    ExecutionResult,
    ExecutionResultDB,
    SubAgentCall,
    SubAgentCallDB,
    AnswerParser,
    BoxedAnswerParser,
    AnswerVerifier,
    SimpleEqualityVerifier,
)

__all__ = [
    # Entity base
    "Entity",
    "DBEntity",
    "SQLMODEL_AVAILABLE",
    # Services
    "REPLSandbox",
    "REPLClient",
    "SandboxService",
    "ServiceContainer",
    "StorageService",
    "SQLStorageService",
    "EnvStorageService",
    "StorageSession",
    "STORAGE_AVAILABLE",
    # Reward System
    "RewardFunction",
    "TrajectoryMetrics",
    "get_reward_function",
    # Core models
    "Turn",
    "TurnDB",
    "TrajectoryResult",
    "TrajectoryResultDB",
    "PipelineStats",
    "ExecutionResult",
    "ExecutionResultDB",
    "SubAgentCall",
    "SubAgentCallDB",
    # Parsers
    "AnswerParser",
    "BoxedAnswerParser",
    "AnswerVerifier",
    "SimpleEqualityVerifier",
]
