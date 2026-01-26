"""Environment package for Pythonformer."""

from .environment import (
    ENVIRONMENTS,
    Environment,
    EnvironmentError,
    EnvironmentRegistry,
    EnvironmentRunSummary,
    Task,
    TrajectoryState,
    get_environment,
    register_environment,
)

# Import built-in environments so they register with the global registry
from .math_python import MathPythonEnv  # noqa: F401
from .oolong import OolongEnv  # noqa: F401
from .hotpotqa import HotpotQAEnv  # noqa: F401
from .swe import SWEEnv  # noqa: F401

__all__ = [
    "ENVIRONMENTS",
    "Environment",
    "EnvironmentError",
    "EnvironmentRegistry",
    "EnvironmentRunSummary",
    "Task",
    "TrajectoryState",
    "get_environment",
    "register_environment",
    "MathPythonEnv",
    "OolongEnv",
    "HotpotQAEnv",
]
