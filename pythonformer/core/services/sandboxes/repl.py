"""Sandbox service implementations.

This module provides SandboxService implementations that wrap code execution backends.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Dict, List, Optional
from pydantic import ConfigDict


from pythonformer.core.models.execution import ExecutionResult
from .client import REPLClient
from .sandbox import SandboxService


class REPLSandbox(SandboxService):
    """Sandbox implementation using REPLClient (HTTP REPL server).

    Wraps the existing REPLClient to conform to the SandboxService protocol.
    Provides both sync context manager and async session management.

    Example:
        ```python
        # Basic usage
        service = REPLSandboxService(server_url="http://localhost:5003")
        service.create_session(context="some data")
        result = service.execute("print('hello')")
        service.delete_session()

        # Context manager usage
        with REPLSandboxService() as service:
            service.create_session()
            result = service.execute("print('hello')")
        # Session auto-cleaned up

        # Async context manager
        service = REPLSandboxService()
        async with service.session(context="data") as svc:
            result = svc.execute("print('hello')")
        ```
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    _client: REPLClient
    _current_session_id: Optional[str] = None

    def __init__(self, server_url: str = "http://localhost:5003") -> None:
        """Initialize the sandbox service.

        Args:
            server_url: URL of the REPL server
        """
        super().__init__()
        self._client = REPLClient(server_url)

    @property
    def session_id(self) -> Optional[str]:
        """Get current session ID."""
        return self._current_session_id

    @property
    def server_url(self) -> str:
        """Get server URL."""
        return self._client.server_url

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
            context: Optional large context to make available
            packages: Python packages to pre-import
            max_output_chars: Max output truncation limit
            max_iterations: Max iterations before episode ends
            enable_bash: Enable bash command execution
            sub_agent_config: Config for sub-agent calls
            reward_config: RL reward configuration

        Returns:
            Session ID
        """
        self._current_session_id = self._client.create_session(
            context=context,
            packages=packages,
            max_output_chars=max_output_chars,
            max_iterations=max_iterations,
            enable_bash=enable_bash,
            sub_agent_config=sub_agent_config,
            reward_config=reward_config,
        )
        return self._current_session_id

    def execute(
        self, code: str, session_id: Optional[str] = None
    ) -> ExecutionResult:
        """Execute Python code in the sandbox.

        Args:
            code: Python code to execute
            session_id: Session ID (uses current session if not provided)

        Returns:
            ExecutionResult with output, errors, state
        """
        return self._client.execute(code, session_id or self._current_session_id)

    def execute_bash(
        self,
        code: str,
        timeout: Optional[int] = None,
        session_id: Optional[str] = None,
    ) -> ExecutionResult:
        """Execute bash commands in the sandbox.

        Args:
            code: Bash commands to execute
            timeout: Optional timeout in seconds
            session_id: Session ID (uses current session if not provided)

        Returns:
            ExecutionResult with output, errors
        """
        return self._client.execute_bash(
            code, timeout, session_id or self._current_session_id
        )

    def get_state(self, session_id: Optional[str] = None) -> Dict[str, Any]:
        """Get current session state.

        Args:
            session_id: Session ID (uses current session if not provided)

        Returns:
            Dictionary containing session state
        """
        return self._client.get_state(session_id or self._current_session_id)

    def reset_session(self, session_id: Optional[str] = None) -> None:
        """Reset session to initial state.

        Args:
            session_id: Session ID (uses current session if not provided)
        """
        self._client.reset_session(session_id or self._current_session_id)

    def delete_session(self, session_id: Optional[str] = None) -> None:
        """Delete session and cleanup resources.

        Args:
            session_id: Session ID (uses current session if not provided)
        """
        target_id = session_id or self._current_session_id
        self._client.delete_session(target_id)
        if target_id == self._current_session_id:
            self._current_session_id = None

    def health_check(self) -> bool:
        """Check if the REPL server is healthy.

        Returns:
            True if healthy, False otherwise
        """
        return self._client.health_check()

    def execute_stateless(
        self, code: str, context: Optional[str] = None
    ) -> ExecutionResult:
        """Execute code without session management.

        Creates a temporary sandbox, executes, and cleans up.
        Use for one-off executions.

        Args:
            code: Python code to execute
            context: Optional context

        Returns:
            ExecutionResult
        """
        return self._client.execute_stateless(code, context)

    def __enter__(self) -> "REPLSandboxService":
        """Context manager entry."""
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        """Context manager exit - cleanup session."""
        self.delete_session()
        return False

    @asynccontextmanager
    async def session(
        self,
        *,
        context: Optional[str] = None,
        packages: Optional[List[str]] = None,
        max_output_chars: int = 8192,
        max_iterations: int = 30,
        enable_bash: bool = False,
        sub_agent_config: Optional[Dict[str, Any]] = None,
        reward_config: Optional[Dict[str, float]] = None,
    ) -> AsyncIterator["REPLSandboxService"]:
        """Async context manager for session lifecycle.

        Creates a session, yields self for operations, then cleans up.

        Example:
            ```python
            service = REPLSandboxService()
            async with service.session(context="data") as svc:
                result = svc.execute("print('hello')")
            ```

        Args:
            context: Optional context
            packages: Packages to import
            max_output_chars: Output limit
            max_iterations: Max iterations
            enable_bash: Enable bash
            sub_agent_config: Sub-agent config
            reward_config: Reward config

        Yields:
            Self for executing code
        """
        self.create_session(
            context=context,
            packages=packages,
            max_output_chars=max_output_chars,
            max_iterations=max_iterations,
            enable_bash=enable_bash,
            sub_agent_config=sub_agent_config,
            reward_config=reward_config,
        )
        try:
            yield self
        finally:
            self.delete_session()



REPLSandbox.model_rebuild()

__all__ = ["REPLSandbox"]
