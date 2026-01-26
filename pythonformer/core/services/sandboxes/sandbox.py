"""Sandbox service abstraction.

Defines the abstract base class for code execution backends.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    List,
    Optional,
)

from pydantic import BaseModel, ConfigDict

if TYPE_CHECKING:
    from pythonformer.core.models.execution import ExecutionResult


class SandboxService(BaseModel, ABC):
    """Abstract base class for code execution sandboxes.

    Any class implementing these methods can serve as a sandbox backend.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @abstractmethod
    def create_session(
        self,
        *,
        context: Optional[str] = None,
        packages: Optional[List[str]] = None,
        max_output_chars: int = 8192,
        max_iterations: int = 30,
        enable_bash: bool = False,
        sub_agent_config: Optional[Dict[str, Any]] = None,
        reward_config: Optional[Dict[str, float]] = None,
    ) -> str:
        """Create a new sandbox session.

        Args:
            context: Optional large context to make available in session
            packages: Python packages to pre-import
            max_output_chars: Maximum output truncation limit
            max_iterations: Maximum iterations before episode ends
            enable_bash: Enable bash command execution
            sub_agent_config: Config for sub-agent calls
            reward_config: RL reward configuration

        Returns:
            Session ID string
        """
        ...

    @abstractmethod
    def execute(
        self, code: str, session_id: Optional[str] = None
    ) -> "ExecutionResult":
        """Execute Python code in the sandbox.

        Args:
            code: Python code to execute
            session_id: Session ID (uses current session if not provided)

        Returns:
            ExecutionResult with output, errors, state
        """
        ...

    @abstractmethod
    def execute_bash(
        self,
        code: str,
        timeout: Optional[int] = None,
        session_id: Optional[str] = None,
    ) -> "ExecutionResult":
        """Execute bash commands in the sandbox.

        Args:
            code: Bash commands to execute
            timeout: Optional timeout in seconds
            session_id: Session ID (uses current session if not provided)

        Returns:
            ExecutionResult with output, errors
        """
        ...

    @abstractmethod
    def get_state(self, session_id: Optional[str] = None) -> Dict[str, Any]:
        """Get current session state.

        Args:
            session_id: Session ID (uses current session if not provided)

        Returns:
            Dictionary containing session state
        """
        ...

    @abstractmethod
    def reset_session(self, session_id: Optional[str] = None) -> None:
        """Reset session to initial state.

        Args:
            session_id: Session ID (uses current session if not provided)
        """
        ...

    @abstractmethod
    def delete_session(self, session_id: Optional[str] = None) -> None:
        """Delete session and cleanup resources.

        Args:
            session_id: Session ID (uses current session if not provided)
        """
        ...

    @abstractmethod
    def health_check(self) -> bool:
        """Check if the sandbox backend is healthy.

        Returns:
            True if healthy, False otherwise
        """
        ...



SandboxService.model_rebuild()

__all__ = ["SandboxService"]
