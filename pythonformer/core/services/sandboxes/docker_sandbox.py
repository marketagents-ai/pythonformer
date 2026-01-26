"""Docker-based sandbox service for SWE tasks.

This service manages Docker containers that provide:
- Repository code mounted at /testbed
- Python REPL server for code execution
- Bash execution support
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from pydantic import Field, PrivateAttr

from pythonformer.core.models.execution import ExecutionResult
from pythonformer.core.services.sandboxes.client import REPLClient
from pythonformer.core.services.sandboxes.sandbox import SandboxService
from pythonformer.core.services.sandboxes.docker_repl import DockerREPLSession

logger = logging.getLogger(__name__)


class DockerSandboxService(SandboxService):
    """Docker-based sandbox service.
    
    Wraps DockerREPLSession to provide the standard SandboxService interface.
    Manages a single active container session per service instance.
    """
    
    # Configuration
    image_name: str = Field(
        ...,
        description="Docker image to use for the sandbox"
    )
    
    instance_id: str = Field(
        ...,
        description="Unique instance ID for the task"
    )
    
    timeout_seconds: int = Field(
        default=300,
        description="Container timeout in seconds"
    )
    
    # runtime state
    _session: Optional[DockerREPLSession] = PrivateAttr(default=None)
    _client: Optional[REPLClient] = PrivateAttr(default=None)
    _session_id: Optional[str] = PrivateAttr(default=None)

    def create_session(
        self,
        *,
        context: Optional[str] = None,
        packages: Optional[List[str]] = None,
        max_output_chars: int = 16384,
        max_iterations: int = 50,
        enable_bash: bool = True,  # SWE always needs bash
        sub_agent_config: Optional[Dict[str, Any]] = None,
        reward_config: Optional[Dict[str, float]] = None,
    ) -> str:
        """Create a new Docker sandbox session (starts container)."""
        if self._session:
            logger.warning("Session already exists, stopping previous container")
            self.delete_session()
            
        # Start Docker container
        logger.info(f"Starting Docker sandbox for {self.instance_id} ({self.image_name})")
        self._session = DockerREPLSession(
            image_name=self.image_name,
            instance_id=self.instance_id,
            timeout=self.timeout_seconds,
            cleanup=True
        )
        
        try:
            # Start container and get URL
            repl_url = self._session.start()
            
            # Connect REPL client
            self._client = REPLClient(server_url=repl_url)
            
            # Initialize session on the server
            self._session_id = self._client.create_session(
                context=context,
                packages=packages,
                max_output_chars=max_output_chars,
                max_iterations=max_iterations,
                enable_bash=enable_bash,
                sub_agent_config=sub_agent_config,
                reward_config=reward_config,
            )
            
            return self._session_id
            
        except Exception as e:
            logger.error(f"Failed to start Docker sandbox: {e}")
            self.delete_session()
            raise

    def execute(
        self, code: str, session_id: Optional[str] = None
    ) -> ExecutionResult:
        """Execute Python code in the sandbox."""
        if not self._client:
            raise RuntimeError("No active session")
            
        return self._client.execute(code, session_id or self._session_id)

    def execute_bash(
        self,
        code: str,
        timeout: Optional[int] = None,
        session_id: Optional[str] = None,
    ) -> ExecutionResult:
        """Execute bash commands in the sandbox."""
        if not self._client:
            raise RuntimeError("No active session")
            
        return self._client.execute_bash(
            code, 
            timeout=timeout, 
            session_id=session_id or self._session_id
        )

    def get_state(self, session_id: Optional[str] = None) -> Dict[str, Any]:
        """Get current session state."""
        if not self._client:
            raise RuntimeError("No active session")
            
        return self._client.get_state(session_id or self._session_id)

    def reset_session(self, session_id: Optional[str] = None) -> None:
        """Reset session state."""
        if not self._client:
            return
            
        self._client.reset_session(session_id or self._session_id)

    def delete_session(self, session_id: Optional[str] = None) -> None:
        """Stop container and cleanup."""
        # Cleanup client session
        if self._client:
            try:
                self._client.delete_session(session_id or self._session_id)
            except Exception:
                pass
            self._client = None
            self._session_id = None
            
        # Stop container
        if self._session:
            try:
                self._session.stop()
            except Exception as e:
                logger.error(f"Error checking stopping container: {e}")
            self._session = None

    def health_check(self) -> bool:
        """Check if container and REPL are responsive."""
        if not self._client:
            return False
        return self._client.health_check()
