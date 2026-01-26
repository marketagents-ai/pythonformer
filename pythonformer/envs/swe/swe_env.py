"""SWE (Software Engineering) environment implementation.

This environment supports code editing and bug fixing tasks with Docker containers
that provide access to repository code at /testbed.
"""

from __future__ import annotations

from typing import Any, ClassVar, Dict, Iterable, List, Optional, Sequence

from datasets import load_dataset
from pydantic import Field

from pythonformer.core.models.tasks import TaskMetadata, TestResult, CodePatch
# System prompt for SWE tasks
SWE_SYSTEM_PROMPT = """You are an expert software engineer tasked with fixing bugs and implementing features in code repositories.

You have access to a Python REPL and bash shell to interact with a codebase located at `/testbed`.

## Available Tools

### Python Execution
Use <python> blocks to write Python code for reading, analyzing, and editing files:

<python>
# Read and analyze files
with open('/testbed/src/main.py', 'r') as f:
    content = f.read()
print(content)
</python>

### Bash Execution  
Use <bash> blocks to run shell commands (PREFERRED for all shell operations):

<bash>
cd /testbed
ls -la src/
grep -r "def main" src/
pip install package-name
python -m pytest tests/
</bash>

**Important**: Always use <bash> blocks for shell commands instead of Python's subprocess module.

## Common Workflows

### 1. Check environment and install dependencies
<bash>
# Check what's installed
pip list | grep -i package-name

# Install the local repository in development mode
pip install -e /testbed

# Install test dependencies if needed
pip install pytest
</bash>

### 2. Explore the codebase
<bash>
find /testbed -name "*.py" | head -20
ls -la /testbed
</bash>

### 3. Read files (use Python)
<python>
with open('/testbed/src/main.py', 'r') as f:
    print(f.read())
</python>

### 4. Search for patterns (use bash)
<bash>
grep -rn "class MyClass" /testbed/src
</bash>

### 5. Edit files (use Python for precise edits)
<python>
# Read file
with open('/testbed/src/main.py', 'r') as f:
    content = f.read()

# Make changes
new_content = content.replace(
    'old_function()',
    'new_function()'
)

# Write back
with open('/testbed/src/main.py', 'w') as f:
    f.write(new_content)
    
print("File updated successfully")
</python>

### 6. Run tests (use bash)
<bash>
cd /testbed
python -m pytest tests/test_main.py -xvs
</bash>

## Workflow Guidelines

1. **Understand the issue** from the problem statement
2. **Explore the codebase** to locate relevant files (use <bash>)
3. **Read and analyze** the code (use <python>)
4. **Make necessary changes** to fix the bug or implement the feature (use <python>)
5. **Run tests** to verify your fix (use <bash>)
6. **Provide final answer** with summary of changes

## Tool Selection Rules

- **Use <bash> for**: pip install, running tests, git commands, grep, find, ls, cd
- **Use <python> for**: reading files, editing files, analyzing code, data manipulation
- **Never use**: subprocess.run() or os.system() - use <bash> blocks instead

## Important Notes

- The repository is located at `/testbed`
- The repository code is already installed in development mode (`pip install -e /testbed`)
- Import the package directly - no need to install it separately
- You can run any bash commands (git, pytest, pip, grep, find, etc.)
- Use Python for precise file editing (better than sed/awk)
- Always verify your changes by running tests
- Provide clear explanations of your changes

## Final Answer Format

When you're done, provide your final answer with a summary:

<final_answer>
Fixed the bug in calculate_sum() function by correcting the addition logic.

Changes made:
- Modified /testbed/src/calculator.py line 42
- Changed `return a - b` to `return a + b`

All tests now pass:
- test_add_positive: PASSED
- test_add_negative: PASSED
- test_add_zero: PASSED
</final_answer>

Remember: You must execute code before providing a final answer. Use both <python> and <bash> blocks as needed to solve the problem.
"""

from ..config import (
    DatasetSettings,
    EnvConfig,
    EnvironmentType,
    LLMClientType,
    REPLSettings,
    SubLLMSettings,
)
from ..environment import Environment, EnvironmentError, Task, register_environment


# =============================================================================
# SWE-Specific Subclasses (extending generic environment models)
# =============================================================================


class SWETaskMetadata(TaskMetadata):
    """SWE-specific task metadata.
    
    Extends TaskMetadata with fields needed for SWE-bench style tasks.
    """
    
    repo: str = Field(
        default="",
        description="Repository name (e.g., 'django/django')"
    )
    
    commit: Optional[str] = Field(
        default=None,
        description="Base commit hash for the task"
    )
    
    image_name: Optional[str] = Field(
        default=None,
        description="Docker image name for this task"
    )
    
    problem_statement: str = Field(
        default="",
        description="The problem statement describing the bug/feature"
    )
    
    hints: Optional[str] = Field(
        default=None,
        description="Optional hints for solving the task"
    )
    
    patch: Optional[str] = Field(
        default=None,
        description="Reference patch (gold solution)"
    )
    
    test_patch: Optional[str] = Field(
        default=None,
        description="Test code to verify the fix"
    )


class SWETestResult(TestResult):
    """SWE-specific test result.
    
    Extends TestResult with SWE-bench evaluation metrics.
    """
    
    tests_passed: int = Field(
        default=0,
        description="Number of tests that passed"
    )
    
    tests_failed: int = Field(
        default=0,
        description="Number of tests that failed"
    )
    
    tests_error: int = Field(
        default=0,
        description="Number of tests with errors"
    )
    
    resolution_status: str = Field(
        default="",
        description="Resolution status (e.g., 'RESOLVED_FULL', 'RESOLVED_PARTIAL', 'NOT_RESOLVED')"
    )
    
    fail_to_pass: List[str] = Field(
        default_factory=list,
        description="Tests that went from failing to passing"
    )
    
    pass_to_pass: List[str] = Field(
        default_factory=list,
        description="Tests that remained passing"
    )


class SWEPatch(CodePatch):
    """SWE-specific code patch.
    
    Extends CodePatch with SWE-bench specific fields.
    """
    
    repo: str = Field(
        default="",
        description="Repository name"
    )
    
    commit: Optional[str] = Field(
        default=None,
        description="Commit this patch applies to"
    )
    
    model_name_or_path: str = Field(
        default="",
        description="Model that generated this patch"
    )


# =============================================================================
# SWE Environment Configuration
# =============================================================================


ENV_INSTRUCTIONS = (
    "## SWE Task Instructions\n"
    "- Use bash commands for file exploration and running tests.\n"
    "- Use Python for reading files and making precise edits.\n"
    "- Always verify your changes by running the relevant tests.\n"
    "- Provide a clear summary of changes in your final answer.\n"
)


DEFAULT_SWE_CONFIG = EnvConfig(
    name="swe",
    main_model="Hermes-4-70B",
    main_client=LLMClientType.LITELLM,
    main_temperature=0.7,
    main_max_tokens=8192,
    repl=REPLSettings(
        server_url="http://localhost:5003",
        max_output_chars=16384,
        max_output_lines=1000,
        timeout_seconds=300,
        max_turns=50,  # SWE tasks often need more iterations
    ),
    sub_llm=SubLLMSettings(
        model="Hermes-4-70B",
        client=LLMClientType.LITELLM,
        max_parallel=4,
        timeout_seconds=60,
        max_tokens=2048,
        temperature=0.5,
    ),
    dataset=DatasetSettings(
        environment=EnvironmentType.SWE,
        dataset_name="SWE-bench/SWE-smith-py",
        dataset_config=None,
        dataset_split="train",
        field_mapping={
            "id": "instance_id",
            "prompt": "problem_statement",
            "expected_answer": None,  # SWE uses test-based evaluation
            "context": None,
        },
        filter_repos=["swesmith/pytest-dev__iniconfig.16793ead"],
        batch_size=4,  
        limit=10,
        include_instructions=True,
        output_dir="outputs/pythonformer",
        output_sharegpt=True,
        mask_observations=False,
        enable_rewards=True,
        reward_function="simple",
    ),
    debug=False,
)


# =============================================================================
# SWE Environment Class
# =============================================================================


@register_environment(name="swe", env_type=EnvironmentType.SWE)
class SWEEnv(Environment):
    """SWE environment for code editing and bug fixing tasks.
    
    This environment:
    - Loads tasks from SWE-bench format datasets
    - Optionally uses Docker containers with repository code at /testbed
    - Supports both Python and bash execution
    - Evaluates based on test results
    """

    name: str = "swe"
    default_config: ClassVar[EnvConfig] = DEFAULT_SWE_CONFIG
    
    _current_task: Optional[Task] = None

    def __init__(self, *, config: Optional[EnvConfig] = None, **data: Any) -> None:
        if config is None:
            config = self.default_config.model_copy(deep=True)
        elif isinstance(config, dict):
            config = EnvConfig(**config)

        data["config"] = config
        super().__init__(**data)

    # ------------------------------------------------------------------
    # Dataset handling
    # ------------------------------------------------------------------
    
    def _load_dataset(self) -> Iterable[Dict[str, Any]]:
        """Load SWE dataset."""
        cfg = self.config.dataset
        if not cfg.dataset_name:
            raise EnvironmentError("SWEEnv requires dataset.dataset_name to be set")

        try:
            if cfg.dataset_config:
                ds = load_dataset(
                    cfg.dataset_name,
                    cfg.dataset_config,
                    split=cfg.dataset_split,
                    streaming=True,
                )
            else:
                ds = load_dataset(
                    cfg.dataset_name,
                    split=cfg.dataset_split,
                    streaming=True,
                )

            if cfg.dataset_seed is not None:
                ds = ds.shuffle(seed=cfg.dataset_seed, buffer_size=10)

            # Filter by repos if specified
            if cfg.filter_repos:
                ds = ds.filter(lambda x: x.get("repo") in cfg.filter_repos)

            print(f"Using streaming mode for {cfg.dataset_name} (split={cfg.dataset_split})")
            return ds
            
        except ImportError as exc:
            raise EnvironmentError("datasets package is required for SWEEnv") from exc
        except Exception as exc:
            raise EnvironmentError(f"Failed to load dataset '{cfg.dataset_name}': {exc}") from exc

    def load_tasks(self, limit: Optional[int] = None) -> Sequence[Task]:
        """Load tasks from SWE dataset."""
        dataset_limit = limit or self.config.dataset.limit
        mapping = self.config.dataset.field_mapping
        records = self._load_dataset()

        tasks: List[Task] = []
        seen = 0
        id_field = mapping.get("id") or "instance_id"
        prompt_field = mapping.get("prompt") or "problem_statement"

        for record in records:
            if dataset_limit is not None and seen >= dataset_limit:
                break

            task_id = record.get(id_field, str(seen))
            prompt = record.get(prompt_field)

            if not prompt:
                continue

            # Build SWE-specific metadata
            metadata = SWETaskMetadata(
                task_id=str(task_id),
                environment="swe",
                source_dataset=self.config.dataset.dataset_name,
                repo=record.get("repo", ""),
                commit=record.get("base_commit"),
                image_name=record.get("docker_image") or record.get("image_name"),
                problem_statement=str(prompt),
                hints=record.get("hints_text") or record.get("hints"),
                patch=record.get("patch"),
                test_patch=record.get("test_patch"),
                extra={
                    k: v
                    for k, v in record.items()
                    if k not in {id_field, prompt_field, "repo", "base_commit", 
                                "docker_image", "image_name", "hints_text", 
                                "hints", "patch", "test_patch"}
                },
            )

            tasks.append(
                Task(
                    id=str(task_id),
                    prompt=str(prompt),
                    context=None,  # SWE tasks don't use context in the same way
                    metadata=metadata.to_dict(),
                )
            )
            seen += 1

        return tasks

    # ------------------------------------------------------------------
    # Behaviour hooks
    # ------------------------------------------------------------------
    
    async def run_task(self, task: Task) -> Any:
        self._current_task = task
        try:
            return await super().run_task(task)
        finally:
            self._current_task = None

    from contextlib import asynccontextmanager
    
    @asynccontextmanager
    async def repl_session(
        self,
        *,
        context: Optional[str] = None,
        enable_bash: bool = False,
        sub_agent_config: Optional[Dict[str, Any]] = None,
    ):
        task = self._current_task
        if (
            task 
            and not self.config.dataset.skip_docker 
            and task.metadata.get("image_name")
        ):
            # Use DockerSandboxService
            from pythonformer.core.services.sandboxes import DockerSandboxService
            from ..environment import SandboxSession
            
            image_name = task.metadata["image_name"]
            instance_id = task.id
            
            sandbox = DockerSandboxService(
                image_name=image_name, 
                instance_id=instance_id
            )
            
            # Create session
            session_id = sandbox.create_session(
                context=context,
                max_output_chars=self.config.repl.max_output_chars,
                sub_agent_config=sub_agent_config,
                enable_bash=enable_bash,
            )
            try:
                yield SandboxSession(sandbox, session_id)
            finally:
                sandbox.delete_session(session_id)
        else:
            # Standard local REPL
            async with super().repl_session(
                context=context,
                enable_bash=enable_bash,
                sub_agent_config=sub_agent_config
            ) as repl:
                yield repl

    # ------------------------------------------------------------------
    # Behaviour hooks
    # ------------------------------------------------------------------
    
    def get_environment_instructions(self, task: Task) -> str:
        """Return SWE-specific instructions."""
        if not self.config.dataset.include_instructions:
            return ""
        return ENV_INSTRUCTIONS

    def build_system_prompt(self, task: Task) -> str:
        """Build system prompt for SWE tasks."""
        return SWE_SYSTEM_PROMPT

    def format_initial_message(self, task: Task) -> str:
        """Format the initial user message for SWE tasks."""
        meta = task.metadata
        
        # Build problem description
        parts = [task.prompt]
        
        # Add repository info if available
        repo = meta.get("repo", "")
        if repo:
            parts.append(f"\n\nRepository: {repo}")
        
        # Add hints if available
        hints = meta.get("hints")
        if hints:
            parts.append(f"\nHints: {hints}")
        
        return "\n".join(parts)

    def enable_bash_for_task(self, task: Task) -> bool:
        """SWE tasks always need bash."""
        return True

    def accept_response_without_code(
        self, response: str, *, num_code_blocks: int
    ) -> Optional[str]:
        """SWE tasks should always involve code execution."""
        if num_code_blocks > 0:
            candidates = self.extract_inline_answers(response)
            if candidates:
                return response
        return None

    def get_expected_answer(self, task: Task) -> Optional[str]:
        """SWE tasks use test-based evaluation, not string comparison."""
        # Return the reference patch if available (for analysis, not direct comparison)
        return task.metadata.get("patch")

    # ------------------------------------------------------------------
    # Docker integration placeholder
    # ------------------------------------------------------------------
    
    # NOTE: Docker integration will be added in Phase 2
    # The DockerSandboxService will provide container-based execution
    # with access to /testbed


__all__ = [
    "SWEEnv",
    "SWETaskMetadata",
    "SWETestResult",
    "SWEPatch",
    "DEFAULT_SWE_CONFIG",
]
