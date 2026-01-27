"""SQL implementation of storage services for Pythonformer environments.

Provides persistence using PostgreSQL via AsyncDatabase and SQLModel.
Includes support for automatic database provisioning via Docker.
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import time
from typing import Any, Dict, List, Optional
from uuid import UUID

from pydantic import ConfigDict

# Handle optional dependencies for database implementation
# Import local database wrapper
from pythonformer.core.services.storage.db import AsyncDatabase, HAS_ASYNCPG
STORAGE_AVAILABLE = HAS_ASYNCPG

from pythonformer.core.models.trajectory import TrajectoryResult, Turn, TrajectoryResultDB, TurnDB
from pythonformer.core.models.execution import ExecutionResult, ExecutionResultDB
from pythonformer.core.models.sandbox import SessionState, SandboxSessionDB
from pythonformer.core.services.storage.storage import StorageService, StorageSession


class SQLStorageService(StorageService):
    """Base SQL implementation using AsyncDatabase."""
    
    host: str = "localhost"
    port: int = 5432
    user: str = "postgres"
    password: str = ""
    db_name: str = "pythonformer"
    pool_min: int = 2
    pool_max: int = 10
    
    schema_path: Optional[str] = None
    
    # Auto-provisioning settings
    auto_provision: bool = False
    docker_compose_path: Optional[str] = None
    
    _db: Optional[Any] = None
    _is_initialized: bool = False

    def model_post_init(self, __context: Any) -> None:
        if STORAGE_AVAILABLE and self._db is None:
            # Create a mock config object compatible with AsyncDatabase
            class DbConfig:
                def __init__(self, **kwargs):
                    for k, v in kwargs.items():
                        setattr(self, k, v)
                    # Use provided values or defaults for AsyncDatabase expectations
                    self.retry_delay = 1.0
                    self.retry_max_delay = 10.0
                    self.retry_backoff_factor = 2.0
                    self.retry_jitter = 0.1
            
            config = DbConfig(
                host=self.host,
                port=self.port,
                user=self.user,
                password=self.password,
                db_name=self.db_name,
                pool_min=self.pool_min,
                pool_max=self.pool_max
            )
            self._db = AsyncDatabase(config)
            
        if not self.docker_compose_path:
            self.docker_compose_path = os.path.join(
                os.path.dirname(__file__), "docker", "docker-compose.yaml"
            )

    async def initialize(self) -> None:
        """Initialize connection pool and apply schema.
        
        If auto_provision is True, will attempt to start the database
        via Docker if connection fails initially.
        """
        if self._is_initialized:
            return
            
        if self._db is None:
            if not STORAGE_AVAILABLE:
                raise RuntimeError("Database storage is unavailable: asyncpg not installed.")
            raise RuntimeError("Database instance (_db) is None even though storage is available.")
            
        try:
            await self._db.initialize()
        except Exception as e:
            if self.auto_provision:
                logging.getLogger("pythonformer.storage").info(
                    "Connection failed, attempting to auto-provision database via Docker..."
                )
                if self._provision_via_docker():
                    # Wait a bit for DB to be truly ready (healthchecks help but extra margin is good)
                    time.sleep(2)
                    await self._db.initialize()
                else:
                    raise RuntimeError(f"Auto-provisioning failed: {e}") from e
            else:
                raise
        
        # Apply schema
        if self.schema_path and os.path.exists(self.schema_path):
            with open(self.schema_path, "r") as f:
                schema_sql = f.read()
            
            async with self._db.safe_transaction() as conn:
                await conn.execute(schema_sql)
            
        self._is_initialized = True

    def _provision_via_docker(self) -> bool:
        """Attempt to run docker compose up -d for the database."""
        if not os.path.exists(self.docker_compose_path):
            logging.getLogger("pythonformer.storage").error(
                f"Docker compose file not found at {self.docker_compose_path}"
            )
            return False
            
        try:
            # Try 'docker compose' (V2) then 'docker-compose' (V1)
            commands = [
                ["docker", "compose", "-f", self.docker_compose_path, "up", "-d"],
                ["docker-compose", "-f", self.docker_compose_path, "up", "-d"]
            ]
            
            success = False
            for cmd in commands:
                try:
                    subprocess.run(
                        cmd, check=True, capture_output=True, env=os.environ.copy()
                    )
                    success = True
                    break
                except (subprocess.CalledProcessError, FileNotFoundError):
                    continue
            
            if success:
                logging.getLogger("pythonformer.storage").info("Database provisioned successfully.")
                return True
            else:
                logging.getLogger("pythonformer.storage").error("Docker not found or failed to start containers.")
                return False
                
        except Exception as e:
            logging.getLogger("pythonformer.storage").error(f"Error during provisioning: {e}")
            return False

    async def close(self) -> None:
        if self._db:
            await self._db.close()
        self._is_initialized = False

    def create_session(self, trajectory_id: Optional[UUID] = None) -> "SQLEnvStorageSession":
        return SQLEnvStorageSession(service=self, trajectory_id=trajectory_id)


class SQLEnvStorageSession(StorageSession):
    """Concrete SQL session for environment data."""
    service: SQLStorageService

    async def store_turn(self, turn: Turn, trajectory_id: Optional[UUID] = None) -> UUID:
        tid = trajectory_id or self.trajectory_id
        if not tid:
            raise ValueError("No trajectory ID provided")
        
        if self.service._db is None:
            raise RuntimeError("Database unavailable")

        db_turn = TurnDB(
            id=turn.id,
            trajectory_id=tid,
            turn_index=turn.turn_index,
            role=turn.role,
            content=turn.content,
            code=turn.code
        )

        query = """
            INSERT INTO turns (id, trajectory_id, turn_index, role, content, code)
            VALUES ($1, $2, $3, $4, $5, $6)
        """
        await self.service._db.execute(
            query, 
            db_turn.id, 
            db_turn.trajectory_id, 
            db_turn.turn_index, 
            db_turn.role, 
            db_turn.content, 
            db_turn.code
        )

        # Store associated execution if present
        if turn.execution:
            logging.getLogger("pythonformer.storage").info(f"Storing execution for turn {turn.id}")
            await self.store_execution(execution=turn.execution, turn_id=turn.id)
        else:
            logging.getLogger("pythonformer.storage").debug(f"No execution for turn {turn.id} (role={turn.role})")

        return turn.id

    async def store_execution(self, execution: ExecutionResult, turn_id: UUID) -> UUID:
        if self.service._db is None:
            raise RuntimeError("Database unavailable")

        db_exec = ExecutionResultDB(
            id=execution.id,
            turn_id=turn_id,
            success=execution.success,
            output=execution.output,
            error=execution.error,
            truncated=execution.truncated,
            execution_time_ms=execution.execution_time_ms,
            files_created_json=json.dumps(execution.files_created),
            variables_json=json.dumps(execution.variables),
            state_json=json.dumps(execution.state),
            state_formatted=execution.state_formatted,
            done=execution.done,
            final_answer=execution.final_answer,
            iteration=execution.iteration,
            reward=execution.reward,
            episode_state_json=json.dumps(execution.episode_state)
        )

        query = """
            INSERT INTO executions (
                id, turn_id, success, output, error, truncated,
                execution_time_ms, files_created_json, variables_json,
                state_json, state_formatted, done, final_answer,
                iteration, reward, episode_state_json
            ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16)
        """
        await self.service._db.execute(
            query,
            db_exec.id, db_exec.turn_id, db_exec.success, db_exec.output,
            db_exec.error, db_exec.truncated, db_exec.execution_time_ms,
            db_exec.files_created_json, db_exec.variables_json,
            db_exec.state_json, db_exec.state_formatted,
            db_exec.done, db_exec.final_answer,
            db_exec.iteration, db_exec.reward,
            db_exec.episode_state_json
        )

        logging.getLogger("pythonformer.storage").info(f"Successfully stored execution {execution.id}")

        # Store sub-agent calls if present
        if execution.sub_agent_calls:
            for call in execution.sub_agent_calls:
                call_query = """
                    INSERT INTO sub_agent_calls (execution_id, task, system_prompt, response)
                    VALUES ($1, $2, $3, $4)
                """
                await self.service._db.execute(
                    call_query,
                    execution.id,
                    call.task,
                    call.system_prompt,
                    call.response
                )

        return execution.id


class EnvStorageService(SQLStorageService):
    """Specific implementation for Pythonformer environment data."""
    
    def model_post_init(self, __context: Any) -> None:
        super().model_post_init(__context)
        if not self.schema_path:
            # Set default schema path (now in the same directory)
            self.schema_path = os.path.join(
                os.path.dirname(__file__),
                "schema.sql"
            )

    async def store_trajectory(
        self,
        trajectory: TrajectoryResult,
        task_id: str,
        environment: str,
        model_name: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> UUID:
        db_traj = TrajectoryResultDB(
            id=trajectory.id,
            task_id=task_id,
            environment=environment,
            success=trajectory.success,
            final_answer=trajectory.final_answer,
            num_code_blocks=trajectory.num_code_blocks,
            num_errors=trajectory.num_errors,
            total_reward=trajectory.total_reward,
            step_rewards_json=json.dumps(trajectory.step_rewards),
            system_prompt=trajectory.system_prompt,
            model_name=model_name or trajectory.model_name,
            metadata_json=json.dumps(metadata or trajectory.metadata)
        )

        query = """
            INSERT INTO trajectories (
                id, task_id, environment, success, final_answer,
                num_code_blocks, num_errors, total_reward, step_rewards_json,
                system_prompt, model_name, metadata_json
            ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12)
        """
        await self._db.execute(
            query,
            db_traj.id, db_traj.task_id, db_traj.environment, db_traj.success,
            db_traj.final_answer, db_traj.num_code_blocks,
            db_traj.num_errors, db_traj.total_reward,
            db_traj.step_rewards_json,
            db_traj.system_prompt,
            db_traj.model_name,
            db_traj.metadata_json
        )
        
        # Optionally create a session and store turns
        session = self.create_session(trajectory.id)
        for turn in trajectory.turns:
            await session.store_turn(turn)
            
        return trajectory.id

    async def get_trajectory(self, trajectory_id: UUID) -> Optional[TrajectoryResult]:
        if self._db is None:
            return None
            
        row = await self._db.fetch_one("SELECT * FROM trajectories WHERE id = $1", trajectory_id)
        if not row:
            return None
            
        turn_rows = await self._db.fetch(
            "SELECT * FROM turns WHERE trajectory_id = $1 ORDER BY turn_index", 
            trajectory_id
        )
        
        turns = [
            Turn(
                id=r["id"],
                role=r["role"],
                content=r["content"],
                code=r["code"],
                turn_index=r["turn_index"]
            )
            for r in turn_rows
        ]
        
        return TrajectoryResult(
            id=row["id"],
            task_id=row["task_id"],
            environment=row["environment"],
            success=row["success"],
            final_answer=row["final_answer"],
            turns=turns,
            num_code_blocks=row["num_code_blocks"],
            num_errors=row["num_errors"],
            total_reward=row["total_reward"],
            step_rewards=json.loads(row["step_rewards_json"] or "[]"),
            system_prompt=row["system_prompt"],
            model_name=row["model_name"],
            metadata=json.loads(row["metadata_json"] or "{}")
        )

    async def insert_trajectory(
        self,
        result: TrajectoryResult,
        task_id: str,
        env_name: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> UUID:
        """Legacy wrapper for store_trajectory."""
        return await self.store_trajectory(
            trajectory=result,
            task_id=task_id,
            environment=env_name,
            metadata=metadata
        )

    async def insert_turn(
        self,
        trajectory_id: UUID,
        round_num: int,
        turn: Turn,
        reward: float = 0.0
    ) -> UUID:
        """Legacy helper to insert a turn."""
        session = self.create_session(trajectory_id)
        # turn_index is already in Turn model? 
        # Environment.generate passes turn_index manually in legacy? 
        # Actually it passes round_num. 
        turn.turn_index = round_num - 1
        return await session.store_turn(turn)

    async def insert_request(self, req_data: Dict[str, Any]) -> None:
        """Log an LLM request."""
        if self._db is None:
            return
        
        query = """
            INSERT INTO requests (
                prompt_context_id, start_time, end_time, total_time,
                model, max_tokens, temperature, messages, system,
                raw_response, completion_tokens, prompt_tokens, total_tokens
            ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13)
        """
        await self._db.execute(
            query,
            req_data.get("prompt_context_id"),
            req_data.get("start_time"),
            req_data.get("end_time"),
            req_data.get("total_time"),
            req_data.get("model"),
            req_data.get("max_tokens"),
            req_data.get("temperature"),
            json.dumps(req_data.get("messages", []), default=str),
            req_data.get("system"),
            json.dumps(req_data.get("raw_response", {}), default=str),
            req_data.get("completion_tokens"),
            req_data.get("prompt_tokens"),
            req_data.get("total_tokens")
        )

    async def insert_environment_state(
        self,
        trajectory_id: UUID,
        turn_index: int,
        state: Dict[str, Any],
        state_formatted: str
    ) -> None:
        """Legacy state logging (mapped to executions or similar if needed)."""
        # For now, we don't have a direct table for states only, 
        # they are usually part of executions.
        pass

    async def insert_sharegpt_dataset(
        self, 
        task_id: str, 
        conversations: List[Dict[str, Any]], 
        metadata: Optional[Dict[str, Any]] = None
    ) -> bool:
        """Insert ShareGPT formatted dataset into sharegpt_datasets."""
        if self._db is None:
            return False
            
        query = """
            INSERT INTO sharegpt_datasets (task_id, conversations, metadata)
            VALUES ($1, $2, $3)
        """
        try:
            await self._db.execute(
                query,
                task_id,
                json.dumps(conversations),
                json.dumps(metadata or {})
            )
            return True
        except Exception as e:
            logging.getLogger("pythonformer.storage").error(f"Error inserting sharegpt dataset: {e}")
            return False

    async def insert_sandbox_session(
        self,
        session_state: SessionState,
        environment: Optional[str] = None,
        trajectory_id: Optional[UUID] = None
    ) -> UUID:
        """Insert or update a sandbox session record."""
        if self._db is None:
            raise RuntimeError("Database unavailable")

        db_session = SandboxSessionDB(
            session_id=str(session_state.session_id),
            status=session_state.status.value,
            created_at=session_state.created_at,
            ready_at=session_state.ready_at,
            last_execution_at=session_state.last_execution_at,
            completed_at=session_state.completed_at,
            total_reward=session_state.metrics.total_reward,
            total_executions=session_state.metrics.total_executions,
            successful_executions=session_state.metrics.successful_executions,
            failed_executions=session_state.metrics.failed_executions,
            total_execution_time_ms=session_state.metrics.total_execution_time_ms,
            environment=environment,
            trajectory_id=trajectory_id
        )
        
        # Set JSON fields via property setters
        db_session.interpreter = session_state.interpreter.model_dump()
        db_session.episode = session_state.episode.model_dump()
        # config is not directly in SessionState but we can pass it if needed, 
        # for now use empty dict or extracted if available
        db_session.config = {} 

        query = """
            INSERT INTO sandbox_sessions (
                session_id, status, created_at, ready_at, 
                last_execution_at, completed_at, total_reward, 
                total_executions, successful_executions, failed_executions, 
                total_execution_time_ms, interpreter_json, episode_json, 
                config_json, environment, trajectory_id
            ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16)
            ON CONFLICT (id) DO UPDATE SET
                status = EXCLUDED.status,
                ready_at = EXCLUDED.ready_at,
                last_execution_at = EXCLUDED.last_execution_at,
                completed_at = EXCLUDED.completed_at,
                total_reward = EXCLUDED.total_reward,
                total_executions = EXCLUDED.total_executions,
                successful_executions = EXCLUDED.successful_executions,
                failed_executions = EXCLUDED.failed_executions,
                total_execution_time_ms = EXCLUDED.total_execution_time_ms,
                interpreter_json = EXCLUDED.interpreter_json,
                episode_json = EXCLUDED.episode_json,
                updated_at = CURRENT_TIMESTAMP
            RETURNING id
        """
        
        result = await self._db.fetch_one(
            query,
            db_session.session_id, db_session.status, db_session.created_at,
            db_session.ready_at, db_session.last_execution_at,
            db_session.completed_at, db_session.total_reward,
            db_session.total_executions, db_session.successful_executions,
            db_session.failed_executions, db_session.total_execution_time_ms,
            db_session.interpreter_json, db_session.episode_json,
            db_session.config_json, db_session.environment,
            db_session.trajectory_id
        )
        return result["id"]


__all__ = [
    "SQLStorageService",
    "EnvStorageService",
    "SQLEnvStorageSession",
    "STORAGE_AVAILABLE"
]
