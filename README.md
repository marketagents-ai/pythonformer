# Pythonformer Dataset Generation Pipeline

A pipeline for generating interleaved reasoning + Python code training data using a REPL server. Designed for training models that solve problems through code execution with step-by-step reasoning.

## Supported Environments

Pythonformer uses a pluggable environment system. Each task type is isolated in its own environment with specialized task loaders, context management, and reward logic.

| Environment | Description | Context Format | Use Case |
|-------------|-------------|----------------|----------|
| **math-python** | General problem-solving | Optional variable/file | Math, algorithms, data analysis |
| **oolong** | Long-context analysis | Single large file (150K+) | Document analysis, aggregation |
| **hotpotqa** | Multi-hop reasoning | Multiple document files | Cross-document reasoning |
| **swe** | Software engineering | Repository at `/testbed` | Bug fixing, feature implementation |

### Environment Architecture

The pipeline is built around a base `Environment` class (`pythonformer/envs/environment.py`) that handles the core lifecycle:
1. **Task Loading**: Streaming records and mapping them to `Task` models.
2. **Context Setup**: Ingesting raw data into the sandbox filesystem.
3. **Execution Protocol**: Orchestrating code execution across Python, Bash, and Sub-Agents.
4. **Result Processing**: Extracting answers, calculating rewards, and persisting to DB.

## Pipeline Workflow

```mermaid
flowchart TD
    subgraph Input["📥 Input"]
        A1[HuggingFace Dataset] --> B1[Load Tasks<br/><i>streaming mode</i>]
        B1 --> C1[Task Queue]
    end

    subgraph Sandbox["🐳 Sandbox Service"]
        D1[REPL Sandbox<br/><i>Local Process</i>]
        D2[Docker Sandbox<br/><i>Containerized</i>]
        D3[Session Manager<br/><i>isolated per task</i>]
    end

    subgraph Generation["🔄 Trajectory Generation Loop"]
        C1 --> E[Create Sandbox Session]
        E --> F[User Message<br/><i>problem prompt</i>]
        F --> G[LLM Generation<br/><i>main_model</i>]
        G --> H{Response Type?}
        
        H -->|"&lt;python&gt; block"| I[Execute Code]
        H -->|"&lt;bash&gt; block"| I
        I --> J[Get Output + State]
        J --> K[Format Response<br/><i>&lt;repl&gt; + &lt;state&gt;</i>]
        K --> L[Append to History]
        L --> G
        
        H -->|"&lt;final_answer&gt;"| M{Code Executed?}
        M -->|No| N[Nudge: Write Code First]
        N --> G
        M -->|Yes| O[Extract Answer]
        
        H -->|No valid tags| P{Max Turns?}
        P -->|No| G
        P -->|Yes| Q[Mark Failed]
    end

    subgraph Validation["✅ Validation & DB"]
        O --> R[Compare with Expected]
        R --> S[Save to Postgres<br/><i>Trajectories + Turns</i>]
        S --> T[Export ShareGPT]
    end

    style G fill:#e1f5fe
    style I fill:#fff3e0
    style O fill:#e8f5e9
    style N fill:#ffebee
    style T fill:#e8f5e9
```

## Features

### Core Capabilities
- **Code-first reasoning**: Model must execute Python code before providing final answers
- **Stateful REPL sessions**: Variables, functions, and imports persist across turns
- **State tracking**: `<state>` tags show imports, variables, functions, classes
- **Docker isolation**: REPL server runs in container with scientific packages (SWE environment)
- **Hallucination detection**: Strips model-generated `<repl>`/`<state>` tags
- **Streaming datasets**: Avoids downloading large HuggingFace datasets
- **Modular Architecture**: Pluggable `Environment` classes for easy task extension

### Parallel Rollouts & RL Training
- **Best-of-N Sampling**: Generate multiple rollouts per task for diversity (`--num-rollouts N`)
- **GRPO Support**: Rollout tracking with reward statistics for Group Relative Policy Optimization
- **Efficient Docker Sessions**: One container with multiple isolated REPL sessions (SWE environment)
- **Termination Policies**: Early stopping for failed rollouts (max errors, format violations, no progress)
- **Rollout Statistics**: Mean/std/best reward, status distribution, answer correctness per group
- **Active Rollout Management**: Only generate responses for active rollouts, skip concluded ones

### Inference & Sub-Agents
- **High-throughput Parallelism**: Native `asyncio` support with Semaphore control for simultaneous task processing
- **Orchestrated Sub-agents**: Native `SubLLMOrchestrator` integration for parallel semantic sub-tasks
- **Batch Inference**: Parallel generation for multiple rollouts with conversation batching

### Data Quality & Validation
- **Answer validation**: Extracts `\boxed{}` answers and compares with expected
- **ShareGPT Export**: Validated conversation format for training data
- **Consecutive Message Handling**: Merges multiple tool responses, filters invalid conversations
- **Success Filtering**: Only successful trajectories with `<final_answer>` tags exported to ShareGPT
- **Database Tracking**: All LLM requests, trajectories, rollouts, and turns logged to PostgreSQL

## XML Format

```xml
<!-- Assistant writes code with reasoning as comments -->
<python>
# Let's solve this step by step
import sympy as sp

x = sp.Symbol('x')
result = sp.solve(x**2 - 4, x)
print(f"Solutions: {result}")
</python>

<!-- System executes and returns output + state -->
<repl>
Solutions: [-2, 2]
</repl>
<state>
imports: sympy | vars: x=Symbol('x'), result=[-2, 2]
</state>

<!-- After seeing results, assistant provides final answer -->
<final_answer>
The solutions are $x = \boxed{2}$ and $x = \boxed{-2}$.
</final_answer>
```

### Long-Context XML Format (OOLONG)

For long-context tasks, the pipeline uses additional tags for file input and sub-agent responses:

```xml
<!-- Long context provided as file reference -->
<file name="context.txt" type="txt" chars="152445">
[Content saved to workspace - use read_file('context.txt') to load]
</file>

<!-- Assistant uses sub-agent for semantic analysis of chunks -->
<python>
context = read_file('context.txt')
lines = context.split('\n')
chunk = '\n'.join(lines[0:200])

# Sub-agent counts rolls in this chunk
count = sub_agent(
    task=f"Count dice rolls in this D&D transcript. Return just the number.\n\n{chunk}",
    system_prompt="You count dice rolls. Return only an integer."
)
print(f"Rolls in chunk: {count}")
</python>

<!-- System returns REPL output + sub-agent response -->
<repl>
Rolls in chunk: 12
</repl>
<sub_agent task="Count dice rolls in this D&D transcript...">
12
</sub_agent>
<state>
imports: re, json | vars: context: str, lines: list[1653], chunk: str, count='12'
files: context.txt
</state>
```

## Installation

```bash
# Install dependencies
pip install datasets flask numpy pandas sympy scipy tqdm litellm

# Or with poetry
poetry install
```

## Quick Start

### 1. Start the REPL Server (Optional for Docker)

If using the `local` backend or non-Dockerized execution:

```bash
# Start directly (requires scientific packages installed)
python -m pythonformer.core.services.sandboxes.server.app --port 5003
```

### 2. Run the Pipeline

```bash
# Math tasks (Nvidia Nemotron-Math-v2)
python -m pythonformer.run --env math-python --limit 10

# With parallel rollouts (best-of-N / GRPO)
python -m pythonformer.run --env math-python --limit 10 --num-rollouts 4

# OOLONG environment (Long-context analysis)
python -m pythonformer.run --env oolong --limit 4 --num-rollouts 2 --debug

# HotpotQA environment (Multi-hop reasoning)
python -m pythonformer.run --env hotpotqa --limit 4 --num-rollouts 2 --debug

# SWE environment (Requires Docker Desktop)
python -m pythonformer.run --env swe --limit 1 --num-rollouts 2 --debug
```

**Note**: The SWE environment automatically manages Docker containers. It will pull the required image, mount the repository at `/testbed`, and clean up after execution. With `--num-rollouts N`, it creates one container with N isolated REPL sessions for efficiency.

## Configuration

### CLI Options

```bash
python -m pythonformer.run [OPTIONS]

Required:
  --env ENV                Environment to use (math-python, oolong, hotpotqa, swe)

Optional:
  --limit N                Number of tasks to process (default: 100)
  --num-rollouts N         Number of rollouts per task for best-of-N (default: 1)
  --debug                  Enable debug mode with colored output
  --enable-reasoning       Enable <think> blocks for chain-of-thought
  --enable-correction-feedback  Add correction prompts when model responds without code
  --enable-termination-policy   Enable early termination for failed rollouts

Examples:
  # Single rollout per task
  python -m pythonformer.run --env math-python --limit 10
  
  # Best-of-4 with debug output
  python -m pythonformer.run --env math-python --limit 10 --num-rollouts 4 --debug
  
  # GRPO training with 8 rollouts and termination policies
  python -m pythonformer.run --env math-python --limit 100 --num-rollouts 8 --enable-termination-policy
  
  # SWE with reasoning enabled
  python -m pythonformer.run --env swe --limit 5 --num-rollouts 2 --enable-reasoning
```

### Pipeline Config (`configs/default_config.yaml`)

```yaml
# LLM settings
main_model: "Hermes-4-405B"
main_client: "litellm"
main_temperature: 0.7
main_max_tokens: 4096

# REPL settings
repl:
  server_url: "http://localhost:5003"
  max_output_chars: 8192
  max_turns: 20
  timeout_seconds: 120

# Dataset settings
dataset:
  environment: "math-python"
  dataset_name: "nvidia/Nemotron-Math-v2"
  dataset_split: "medium"
  field_mapping:
    id: "uuid"
    prompt: "problem"
    expected_answer: "expected_answer"
  output_dir: "outputs/pythonformer"
  output_sharegpt: true
  batch_size: 4
  num_rollouts: 1  # Set to 4-8 for best-of-N / GRPO training
```

### Long-Context Config (`configs/oolong_config.yaml`)

```yaml
# Main LLM (orchestrator)
main_model: "Hermes-4-405B"
main_client: "litellm"
main_temperature: 0.7
main_max_tokens: 4096

# Sub-LLM for sub_agent() calls (chunked analysis)
sub_model: "Hermes-4-70B"
sub_client: "litellm"
sub_temperature: 0.3
sub_max_tokens: 2048

# REPL settings
repl:
  server_url: "http://localhost:5003"
  max_output_chars: 8192
  max_turns: 10  # More turns for long-context exploration
  timeout_seconds: 180

# Dataset settings
dataset:
  environment: "oolong"
  dataset_name: "oolongbench/oolong-real"
  dataset_config: "dnd"
  dataset_split: "validation"
  field_mapping:
    id: "id"
    prompt: "question"
    expected_answer: "answer"
    context: "context_window_text"
  context_processor: "oolong"
  output_dir: "outputs/pythonformer_oolong"
  output_sharegpt: true
  batch_size: 4
```

## Output Format

### ShareGPT Format

```json
{
  "id": "task_uuid",
  "conversations": [
    {
      "from": "system",
      "value": "You are Pythonformer AI assistant..."
    },
    {
      "from": "human",
      "value": "Solve x^2 - 4 = 0"
    },
    {
      "from": "gpt",
      "value": "<python>\nimport sympy as sp\n..."
    },
    {
      "from": "tool",
      "value": "<repl>\nSolutions: [-2, 2]\n</repl>\n<state>\nimports: sympy | vars: ...\n</state>"
    },
    {
      "from": "gpt",
      "value": "<final_answer>\nThe solutions are $x = \\boxed{2}$ and $x = \\boxed{-2}$.\n</final_answer>"
    }
  ],
  "metadata": {
    "success": true,
    "final_answer": "...",
    "num_turns": 3,
    "num_code_blocks": 1
  }
}
```

## Project Structure

```
pythonformer/
├── core/                        # Core services and logic
│   ├── services/
│   │   ├── sandboxes/           # Sandbox services (Docker, REPL)
│   │   ├── storage/             # Database persistence (Postgres)
│   │   │   ├── db.py            # Database connection
│   │   │   ├── storage.py       # Trajectory storage
│   │   │   ├── env_storage.py   # Environment-specific storage
│   │   │   └── schema.sql       # Database schema (rollout tracking)
│   │   └── inference/           # LLM orchestrators
│   ├── models/                  # Pydantic models
│   │   ├── trajectory.py        # Trajectory, Turn, TrajectoryResult
│   │   ├── execution.py         # ExecutionResult
│   │   ├── tasks.py             # Task, TaskMetadata
│   │   └── rollout.py           # RolloutState, RolloutStatus
│   └── dashboard/               # FastAPI/React monitoring dashboard
├── envs/                        # Pluggable environments
│   ├── environment.py           # Base Environment (multi-rollout logic)
│   ├── config.py                # Environment configuration models
│   ├── math_python/             # Math problem-solving
│   ├── oolong/                  # Long-context retrieval
│   ├── hotpotqa/                # Multi-hop reasoning
│   └── swe/                     # Software engineering (Docker-based)
├── scripts/                     # Utility scripts
│   ├── init_db.py               # Initialize database
│   ├── clear_db.py              # Clear database
│   ├── generate_rollout_report.py      # Detailed rollout analysis
│   └── generate_rollout_summary.py     # Quick rollout statistics
├── utils/                       # Shared utilities
├── run.py                       # CLI entry point
└── tests/                       # Test suite
    ├── core/
    │   ├── test_rollout_models.py       # Rollout model tests
    │   ├── test_rollout_tracking.py     # Rollout tracking tests
    │   └── test_storage_rollouts.py     # Storage integration tests
    └── integration/
        └── test_rollout_storage_integration.py
```

## REPL Server API

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/session/create` | POST | Create new sandbox session |
| `/session/{id}/execute` | POST | Execute Python code in session |
| `/session/{id}/execute_bash` | POST | Execute bash command in session (SWE only) |
| `/session/{id}/state` | GET | Get session state |
| `/session/{id}/reset` | POST | Reset session |
| `/session/{id}` | DELETE | Delete session |
| `/sub_agent` | POST | Invoke sub-agent for semantic analysis |
| `/execute` | POST | Stateless single execution |
| `/health` | GET | Health check |

### Execute Response

```json
{
  "success": true,
  "output": "Solutions: [-2, 2]\n",
  "error": null,
  "truncated": false,
  "execution_time_ms": 45,
  "state": {
    "variables": {"x": {"type": "Symbol", "value": "x"}, "result": {"type": "list", "len": 2}},
    "functions": {},
    "classes": {},
    "modules": ["sympy"]
  },
  "state_formatted": "imports: sympy | vars: x=Symbol('x'), result: list[2]",
  "sub_agent_calls": []
}
```

### Sub-Agent Request/Response

```json
// Request
{
  "task": "Count dice rolls in this text. Return just the number.\n\nTravis: I roll a 15...",
  "system_prompt": "You count dice rolls. Return only an integer.",
  "model": "Hermes-4-70B",
  "client": "litellm",
  "max_tokens": 2048,
  "temperature": 0.3
}

// Response
{
  "response": "3",
  "model": "Hermes-4-70B",
  "client": "litellm"
}
```

## Parallel Rollouts & GRPO Training

### Overview

Pythonformer supports **parallel rollouts** (best-of-N sampling) for each task, enabling:
- **Diversity**: Multiple solution attempts per task
- **Best-of-N Selection**: Choose the best trajectory based on rewards
- **GRPO Training**: Group Relative Policy Optimization with rollout statistics
- **Efficient Resource Usage**: One Docker container with multiple REPL sessions (SWE)

### Configuration

```bash
# Generate 4 rollouts per task
python -m pythonformer.run --env math-python --limit 10 --num-rollouts 4

# With termination policies
python -m pythonformer.run \
    --env math-python \
    --limit 10 \
    --num-rollouts 8 \
    --enable-termination-policy
```

### Rollout Tracking

Each task creates a **rollout group** with statistics:

```
Rollout Group: a5143e27-9edd-45d2-8f70-18fe66653388
├── Rollout 0: ✅ Completed (reward: -0.70, turns: 5)
├── Rollout 1: ✅ Completed (reward: -0.82, turns: 7)
├── Rollout 2: ❌ Failed (max errors reached)
└── Rollout 3: ✅ Completed (reward: -0.75, turns: 6)

Statistics:
- Mean reward: -0.750
- Std reward: 0.071
- Best reward: -0.700 (Rollout 0)
- Completion rate: 75% (3/4)
```

### Database Schema

**Rollout Groups** (`rollout_groups` table):
- `id`: UUID for the group
- `task_id`: Original task identifier
- `num_rollouts`: Number of rollouts (G)
- `best_rollout_id`: UUID of best performing rollout
- `reward_mean`, `reward_std`, `best_reward`: Statistics
- `num_completed`, `num_failed`, `num_error`, `num_timeout`: Status counts

**Rollouts** (`rollouts` table):
- `id`: UUID for the rollout
- `rollout_group_id`: Parent group
- `rollout_index`: Index (0 to G-1)
- `status`: ACTIVE, COMPLETED, FAILED, ERROR, TIMEOUT
- `termination_reason`: Why rollout ended
- `num_turns`, `num_code_blocks`, `num_errors`: Execution metrics
- `total_reward`: Cumulative reward

**Trajectories** (`trajectories` table):
- `id`: UUID for the trajectory
- `rollout_id`: Parent rollout
- `rollout_group_id`: Parent group
- `success`: Boolean (has valid `<final_answer>`)
- `answer_correct`: Boolean (matches expected answer)
- `total_reward`: Final reward

### Termination Policies

Rollouts can terminate early based on policies:

1. **Max Consecutive Errors**: Stop after N consecutive code execution errors
2. **Format Violations**: Stop on invalid response format (missing `<think>`, etc.)
3. **No Progress**: Stop if no code executed after N turns
4. **Max Turns**: Stop at configured turn limit

```python
# Configuration
rollout_termination_policy:
  enable_max_errors: true
  max_consecutive_errors: 3
  enable_format_violations: true
  max_format_violations: 2
  enable_max_turns_termination: true
```

### ShareGPT Export with Rollout Filtering

Only **successful rollouts** are exported to ShareGPT:

```python
# Validation checks:
1. ✅ success=True (has <final_answer>)
2. ✅ Ends with 'gpt' message (not 'tool')
3. ✅ Last message contains <final_answer> tag
4. ✅ No consecutive same-role messages
5. ✅ Multiple tool responses merged into one
```

**Example**: With 4 rollouts per task:
- Rollout 0: ✅ Success → Exported to ShareGPT
- Rollout 1: ❌ Failed (no final answer) → Not exported
- Rollout 2: ✅ Success → Exported to ShareGPT
- Rollout 3: ❌ Failed (max errors) → Not exported

Result: 2 high-quality training examples per task

### Rollout Statistics Report

```bash
# Generate rollout tracking report
python scripts/generate_rollout_summary.py

# Output:
================================================================================
ROLLOUT TRACKING SUMMARY
================================================================================
Overall Metrics:
Total Groups:              100
Total Rollouts:            400
Total Trajectories:        320
Reward Metrics:
Avg Group Mean Reward:     -0.3300
Avg Best Reward:           -0.0240
Status Distribution:
Completed:                 320 (80.0%)
Failed:                    60 (15.0%)
Error:                     10 (2.5%)
Timeout:                   10 (2.5%)
Answer Correctness:
Correct:                   180 (56.3%)
Incorrect:                 120 (37.5%)
Unknown:                   20 (6.3%)
Accuracy:                  60.0% (of 300 evaluated)
Quality Metrics:
Total Format Violations:   15
Format Violation Rate:     3.8%
Avg Turns per Rollout:     4.8
Avg Code Blocks:           3.1
================================================================================
```

### GRPO Training Workflow

1. **Generate Rollouts**: Run pipeline with `--num-rollouts 8`
2. **Compute Advantages**: Use rollout group statistics (mean, std)
3. **Filter Trajectories**: Select high-reward rollouts
4. **Export Training Data**: ShareGPT format with validated conversations
5. **Train Policy**: Use advantage-weighted loss

```python
# Pseudo-code for GRPO
for rollout_group in database:
    rollouts = get_rollouts(rollout_group.id)
    
    # Compute advantages
    mean_reward = rollout_group.reward_mean
    std_reward = rollout_group.reward_std
    
    for rollout in rollouts:
        advantage = (rollout.total_reward - mean_reward) / (std_reward + 1e-8)
        
        if advantage > 0:  # Above average
            weight = advantage
            # Use this trajectory for training with weight
```

## Processing Statistics

```
=== Pipeline Statistics ===
Total tasks:        100
Total rollouts:     400 (4 per task)
Successful:         320
Failed:             80
Success rate:       80.0%
Avg turns:          4.8
Avg code blocks:    3.1

=== Rollout Groups ===
Total groups:       100
Avg mean reward:    -0.330
Avg best reward:    -0.024
Avg rollouts/group: 4.0

=== Answer Validation ===
Correct:            180
Incorrect:          120
Unknown:            20
Accuracy:           60.0% (of 300 evaluated)

=== ShareGPT Export ===
Total conversations: 320
Validated:           280
Rejected:            40
- Consecutive msgs:  25
- Missing final:     10
- Ends with tool:    5
```

## Key Behaviors

### Code Execution Required

The model MUST execute at least one `<python>` block before providing `<final_answer>`. If it tries to answer without code:
1. The answer is ignored
2. A nudge message is injected: "You must execute Python code before providing a final answer"
3. Generation continues

### Session Isolation

Each task gets its own `REPLClient` instance with a unique session ID. This ensures parallel processing doesn't cause state pollution between tasks.

For parallel rollouts, each rollout gets its own isolated session:
- **Math/OOLONG/HotpotQA**: Multiple local REPL sessions
- **SWE**: One Docker container with multiple isolated REPL sessions (efficient!)

### Active Rollout Management

In multi-rollout mode, the pipeline only generates responses for **active rollouts**:

```python
# Only generate for rollouts that haven't concluded
active_indices = [g for g in range(G) if final_answer_text[g] is None]

# Skip concluded rollouts (success or failure)
for g in active_indices:
    response = await generate_response(messages[g])
    # Process response...
```

This prevents:
- ❌ Consecutive assistant turns (invalid conversation format)
- ❌ Wasted inference on failed rollouts
- ✅ Efficient resource usage
- ✅ Valid ShareGPT conversations

### ShareGPT Validation

Conversations are validated before export:

1. **Success Check**: Must have `success=True` and `final_answer` set
2. **Ending Check**: Must end with `gpt` message (not `tool`)
3. **Final Answer Check**: Last `gpt` message must contain `<final_answer>` tag
4. **Consecutive Message Check**: No consecutive same-role messages
5. **Tool Message Merging**: Multiple tool responses from one assistant message are merged

**Example of tool message merging**:
```python
# Model executes multiple code blocks in one response
<python>
import numpy as np
x = np.array([1, 2, 3])
</python>
<bash>
ls -la /testbed
</bash>

# Creates two tool turns internally:
# Turn 1: tool (Python execution)
# Turn 2: tool (Bash execution)

# ShareGPT export merges them:
{
  "from": "tool",
  "value": "<repl>x = array([1, 2, 3])</repl>\n\n<repl>total 48K...</repl>"
}
```

### State Tracking

After each code execution, the `<state>` tag shows:
- `imports:` - Imported modules (numpy, pandas, sympy, etc.)
- `functions:` - User-defined functions with signatures
- `classes:` - User-defined classes with methods
- `vars:` - Variables with types and values/shapes

### Answer Validation

Final answers should use `\boxed{}` format for validation:
```
<final_answer>
The answer is $\boxed{42}$.
</final_answer>
```

The pipeline extracts boxed values and compares with expected answers (case-insensitive, substring matching).

## Environment Variables

```bash
OPENAI_API_KEY=your_openai_key
LITELLM_API_KEY=your_litellm_key
LITELLM_ENDPOINT=http://localhost:8000/v1/chat/completions
```

## Debug Mode

With `--debug`, the pipeline shows colored output:
- 📤 **Green**: REPL output
- 📊 **Blue**: State information
- 🟣 **Magenta**: Code blocks
- ✅/❌ **Green/Red**: Final answer validation

```bash
python -m datagenie.pythonformer.run --config configs/default_config.yaml --limit 2 --debug
```

## Troubleshooting

### REPL Server Not Available

```
ERROR: REPL server not available!
Start it with: python -m datagenie.pythonformer.python_server.server --port 5003
```

Solution: Start the Docker container or run the server directly.

### Module Not Found in Sandbox

If sympy/numpy/etc. not found, the server is running outside Docker without packages installed. Use Docker or install packages in your environment.

### Sub-Agent Returns 500 Error

```
Sub-agent error: The api_key client option must be set either by passing api_key to the client or by setting the OPENAI_API_KEY environment variable
```

Solution: The REPL server container needs API keys for sub-agent calls. Restart with env injection:

```bash
docker stop pythonformer-repl && docker rm pythonformer-repl
docker run -d --name pythonformer-repl -p 5003:5003 --env-file .env python_server-pythonformer-repl
```

Ensure your `.env` file contains:
```
LITELLM_API_KEY=your_key_here
LITELLM_ENDPOINT=https://your-endpoint.com/v1/chat/completions
```

### State Pollution Between Tasks

Fixed in latest version - each task now creates its own `REPLClient` instance for session isolation.

## Reward System

The pipeline includes a **pluggable reward system** with auto-registration for trajectory evaluation and filtering.

### Auto-Registration Architecture

Reward functions use a decorator-based registration system that allows each environment to define custom rewards without modifying core code:

```python
from pythonformer.core.rewards.base import RewardFunction, register_reward_function

@register_reward_function("my_custom_reward")
class MyCustomReward(RewardFunction):
    def compute(self, metrics: TrajectoryMetrics) -> Dict[str, Any]:
        # Custom reward logic
        return {
            "total_reward": 1.0,
            "final_step_reward": 1.0,
            "metadata": {"reward_function": self.name}
        }
```

### Available Reward Functions

#### Core Reward Functions (All Environments)

1. **simple**: Binary reward for tasks with expected answers
   - +1.0 for correct answer
   - -0.5 for incorrect answer
   - 0.0 for unknown
   - **Best for**: Math, OOLONG, HotpotQA (have expected answers)

2. **efficiency**: Considers correctness, efficiency, and code quality
   - Base reward ±1.0 for correctness
   - Efficiency bonus up to +0.5
   - Error penalty -0.1 per error
   - **Best for**: Tasks where solution quality matters

3. **normalized**: Normalized by trajectory length
   - Accounts for number of turns and code blocks
   - **Best for**: Comparing trajectories of different lengths

#### SWE-Specific Reward Functions

Since SWE tasks don't have simple expected answers (only reference patches), they use specialized rewards:

1. **swe_progress** (Recommended for training)
   - Base attempt reward: +0.2
   - Code block reward: +0.05 per block (capped at +0.3)
   - Completion bonus: +0.5
   - Error penalty: -0.03 per error
   - **Range**: 0.2 to 1.0 (always positive)
   - **Best for**: Early training, encouraging exploration

2. **swe_completion**
   - Base completion: +0.5
   - Efficiency bonus: up to +0.3
   - Quality penalty: -0.05 per error
   - Incomplete penalty: -0.3
   - **Range**: 0.0 to 0.8
   - **Best for**: Production training with quality focus

3. **swe_test_based**
   - Infers success from behavior patterns
   - Test pass reward: +0.7
   - Partial success: +0.3
   - **Range**: 0.0 to 1.2
   - **Best for**: When test results can be inferred

### Configuration

```yaml
dataset:
  enable_rewards: true
  reward_function: "simple"  # or "efficiency", "swe_progress", etc.
```

**Environment-specific defaults:**
- **Math-Python**: `simple` (has expected answers)
- **OOLONG**: `simple` (has expected answers)
- **HotpotQA**: `simple` (has expected answers)
- **SWE**: `swe_progress` (completion-based)

### Creating Custom Reward Functions

Each environment can define its own reward functions:

```python
# In your environment module (e.g., pythonformer/envs/myenv/myenv_rewards.py)
from pythonformer.core.rewards.base import RewardFunction, register_reward_function
from pythonformer.core.models import TrajectoryMetrics

@register_reward_function("myenv_custom")
class MyEnvCustomReward(RewardFunction):
    base_reward: float = 1.0
    error_penalty: float = 0.1
    
    def compute(self, metrics: TrajectoryMetrics) -> Dict[str, Any]:
        reward = self.base_reward if metrics.success else 0.0
        reward -= self.error_penalty * metrics.num_errors
        
        return {
            "total_reward": reward,
            "final_step_reward": reward,
            "metadata": {
                "reward_function": self.name,
                "success": metrics.success,
            }
        }

# In your environment file (e.g., pythonformer/envs/myenv/myenv.py)
from . import myenv_rewards  # noqa: F401  <- Auto-registers rewards
```

### Listing Available Rewards

```python
from pythonformer.core.rewards import list_reward_functions

print(list_reward_functions())
# ['simple', 'efficiency', 'normalized', 'swe_progress', 'swe_completion', 'swe_test_based']
```

### Standalone Reward Computation

Compute rewards on existing trajectories:

```bash
# Analyze rewards
python -m pythonformer.reward_functions.compute_rewards \
    --input outputs/pythonformer_hotpotqa/traces_*.jsonl \
    --reward-function efficiency \
    --analyze-only

# Filter high-quality trajectories
python -m pythonformer.reward_functions.compute_rewards \
    --input outputs/traces.jsonl \
    --reward-function simple \
    --min-reward 0.9 \
    --output outputs/high_quality.jsonl
```

### Reward Verification

Check if rewards are working correctly:

```bash
# Run verification script
python verify_rewards.py

# Output shows:
# - Reward function configuration
# - Recent rollout statistics
# - Reward distribution (positive/negative/zero)
# - Mean/min/max rewards
```

See `agent_scratchpad/REWARD_AUTO_REGISTRATION.md` and `agent_scratchpad/SWE_REWARD_STRATEGY.md` for implementation details.

## RLM-Compatible Features

The sandbox now supports [Recursive Language Models (RLM)](https://arxiv.org/abs/2512.24601) paradigm features for RL training.

### Finalization Patterns

Multiple ways to signal task completion:

```python
# Pattern 1: Direct FINAL() call (recommended)
result = 42
FINAL(result)  # -> done=True, final_answer="42"

# Pattern 2: FINAL() via print (regex detected)
print(f'FINAL({result})')  # -> done=True, final_answer="42"

# Pattern 3: FINAL_VAR() for variable lookup
my_answer = "The count is 42"
FINAL_VAR("my_answer")  # -> done=True, final_answer="The count is 42"

# Pattern 4: Prime Intellect style answer dict
answer["content"] = "42"
answer["ready"] = True  # -> done=True, final_answer="42"
```

### Execution Result Fields

```python
@dataclass
class ExecutionResult:
    success: bool           # Code executed without error
    output: str             # stdout/stderr output
    error: Optional[str]    # Error message if failed
    truncated: bool         # Output was truncated
    execution_time_ms: int  # Execution time
    
    # State tracking
    answer: Dict[str, Any]  # answer variable state
    files_created: List[str]
    variables: Dict[str, str]
    state_formatted: str    # "imports: np | vars: x=42"
    sub_agent_calls: List[SubAgentCall]
    
    # RLM-style fields
    done: bool              # Episode complete
    final_answer: str       # Extracted final answer
    iteration: int          # Current iteration (1-indexed)
    reward: float           # Step reward for RL
```

### Reward Configuration

Configure rewards for RL training:

```python
from datagenie.pythonformer.repl_client import REPLClient

client = REPLClient()
client.create_session(
    max_iterations=30,
    reward_config={
        "on_success": 1.0,    # When FINAL() called
        "on_iteration": 0.0,  # Per step (can be negative)
        "on_error": -0.05,    # Code execution error
        "on_failure": -0.1,   # Max iterations reached
    }
)
```

### Episode State

Get full episode state for RL training:

```json
{
  "iteration": 5,
  "max_iterations": 30,
  "done": false,
  "final_answer": null,
  "context_length": 152445,
  "context_preview": "The following lines contains...",
  "available_variables": ["context", "lines", "count"]
}
```

### RL Training Integration

```python
from datagenie.pythonformer.repl_client import REPLClient

def collect_trajectory(client, context, task):
    """Collect a trajectory for RL training."""
    client.create_session(
        context=context,
        max_iterations=30,
        reward_config={"on_success": 1.0, "on_error": -0.05}
    )
    
    trajectory = []
    result = None
    
    while True:
        # Get code from policy
        code = policy.generate(result)
        
        # Execute and get reward
        result = client.execute(code)
        
        trajectory.append({
            "code": code,
            "output": result.output,
            "reward": result.reward,
            "done": result.done,
            "iteration": result.iteration,
        })
        
        if result.done:
            break
    
    return trajectory, result.final_answer
```

## Long-Context Pipeline (OOLONG)

The OOLONG environment is designed for long-context document analysis tasks where the context is too large to process in a single LLM pass.

### Architecture

```mermaid
flowchart TD
    subgraph Input["📥 Long Context Input"]
        A[OOLONG Dataset<br/><i>D&D transcripts ~150K chars</i>]
        A --> B[Save to Workspace<br/><i>context.txt</i>]
    end

    subgraph MainAgent["🤖 Main Agent (Hermes-4-405B)"]
        B --> C[Load & Explore Context]
        C --> D[Chunk Strategy]
        D --> E{Analysis Type?}
        
        E -->|Syntactic| F[Regex/Python<br/><i>pattern matching</i>]
        E -->|Semantic| G[Sub-Agent Calls<br/><i>map-reduce</i>]
    end

    subgraph SubAgent["🔧 Sub-Agent (Hermes-4-70B)"]
        G --> H[Process Chunk]
        H --> I[Return Result<br/><i>single number/value</i>]
        I --> J[Aggregate Results]
    end

    subgraph Output["📊 Final Answer"]
        F --> K[Combine Results]
        J --> K
        K --> L[\\boxed Answer]
    end

    style C fill:#e1f5fe
    style G fill:#fff3e0
    style H fill:#e8f5e9
    style L fill:#e8f5e9
```

### Sub-Agent Pattern

The main agent (405B) orchestrates while the sub-agent (70B) handles semantic analysis of chunks:

```python
# Main agent code - chunked map-reduce
context = read_file('context.txt')
lines = context.split('\n')
chunk_size = 200
results = []

for i in range(0, len(lines), chunk_size):
    chunk = '\n'.join(lines[i:i+chunk_size])
    
    # Sub-agent analyzes each chunk
    count = sub_agent(
        task=f"Count dice rolls in this chunk. Return just the number.\n\n{chunk}",
        system_prompt="You count dice rolls. Return only an integer."
    )
    results.append(int(count) if count.isdigit() else 0)
    print(f"Chunk {i//chunk_size}: {results[-1]} rolls")

total = sum(results)
print(f"Total rolls: {total}")
```

### Sub-Agent Function Signature

```python
sub_agent(
    task: str,                    # The question/task for the sub-agent
    system_prompt: str = None,    # Optional system prompt
    context: str = None           # Optional context (wrapped in <file> tags)
) -> str                          # Returns sub-agent response
```

### When to Use Sub-Agent

| Task Type | Use Sub-Agent? | Example |
|-----------|----------------|---------|
| Pattern counting | No - use regex | Count "rolls a \d+" patterns |
| Semantic counting | Yes | "How many times did Fjord attack?" |
| Classification | Yes | "Is this chunk about combat?" |
| Extraction | Yes | "What items were found in this scene?" |
| Aggregation | No - use Python | Sum chunk results |

### OOLONG Dataset

The pipeline supports the [OOLONG benchmark](https://huggingface.co/datasets/oolongbench/oolong-real) for long-context evaluation:

- **D&D transcripts**: ~150K character episode transcripts
- **Tasks**: Counting, aggregation, reasoning over long documents
- **Expected answers**: Ground truth for validation

### Example Output

```
============================================================
Task: 3952f2d5-082f-14b2-5ec4-d9cbedd2f865         
============================================================
Prompt: Total number of rolls in this episode?
Expected: 84
Saved context to context.txt (152,445 chars)

▶ Executing Code Block #1
<python>
context = read_file('context.txt')
lines = context.split('\n')
# ... chunked analysis with sub_agent() ...
</python>

<sub_agent> task: Count dice rolls in this chunk...
response: 12
<sub_agent> task: Count dice rolls in this chunk...
response: 8
...

<final_answer>
The total number of rolls in this episode is \boxed{84}.
</final_answer>

✅ Answer correct: 84 == 84
```

## Multi-Hop Reasoning Pipeline (HotpotQA)

The HotpotQA environment is designed for multi-hop reasoning tasks that require information from multiple documents.

### Architecture

```mermaid
flowchart TD
    subgraph Input["📥 Multi-Document Input"]
        A[HotpotQA Dataset<br/><i>10 documents per task</i>]
        A --> B[Create Separate Files<br/><i>doc_01_Title.txt, doc_02_Title.txt, ...</i>]
    end

    subgraph Discovery["🔍 Document Discovery"]
        B --> C[list_files<br/><i>doc_*.txt</i>]
        C --> D[search_files<br/><i>find relevant docs</i>]
        D --> E[Select Documents<br/><i>2-3 relevant from 10</i>]
    end

    subgraph Hop1["🎯 First Hop"]
        E --> F[Read Document 1]
        F --> G[Extract Entity/Fact<br/><i>via sub_agent</i>]
    end

    subgraph Hop2["🎯 Second Hop"]
        G --> H[Find Related Document]
        H --> I[Read Document 2]
        I --> J[Extract Answer<br/><i>via sub_agent</i>]
    end

    subgraph Output["📊 Final Answer"]
        J --> K[Compare/Combine]
        K --> L[\\boxed Answer]
    end

    style C fill:#e1f5fe
    style G fill:#fff3e0
    style J fill:#e8f5e9
    style L fill:#e8f5e9
```

### Multi-File Architecture

Each document is saved as a separate file for natural document hopping:

```
workspace/
├── doc_01_Arthurs_Magazine.txt
├── doc_02_First_for_Women.txt
├── doc_03_Radio_City.txt
├── doc_04_History_of_Albanian_football.txt
...
```

### Multi-Hop Example

```python
# Step 1: List available documents
docs = list_files("doc_*.txt")
print(f"Found {len(docs)} documents")

# Step 2: Find documents about both entities
laleli_files = [d for d in docs if 'Laleli_Mosque' in d]
esma_files = [d for d in docs if 'Esma_Sultan_Mansion' in d]

# Step 3: HOP 1 - Extract neighborhood from first document
laleli_text = read_file(laleli_files[0])
laleli_neighborhood = sub_agent(
    task=f"What neighborhood is the Laleli Mosque located in?\\n\\n{laleli_text}",
    system_prompt="Extract the neighborhood name. Return only the name."
)

# Step 4: HOP 2 - Extract neighborhood from second document
esma_text = read_file(esma_files[0])
esma_neighborhood = sub_agent(
    task=f"What neighborhood is the Esma Sultan Mansion located in?\\n\\n{esma_text}",
    system_prompt="Extract the neighborhood name. Return only the name."
)

# Step 5: Compare
if laleli_neighborhood.lower() == esma_neighborhood.lower():
    result = "Yes"
else:
    result = "No"
```

### HotpotQA Dataset

The pipeline supports the [HotpotQA dataset](https://huggingface.co/datasets/hotpotqa/hotpot_qa) for multi-hop reasoning:

- **Distractor config**: 10 documents (2 relevant + 8 distractors)
- **Fullwiki config**: Full Wikipedia retrieval (harder)
- **Question types**: Comparison, bridge (multi-hop)
- **Expected answers**: Short factual answers

### Example Output

```
============================================================
Task: 5adbf0a255429947ff17385a
============================================================
Prompt: Are the Laleli Mosque and Esma Sultan Mansion located in the same neighborhood?
Expected: no

▶ Executing Code Block #1
<python>
docs = list_files("doc_*.txt")
laleli_files = [d for d in docs if 'Laleli_Mosque' in d]
esma_files = [d for d in docs if 'Esma_Sultan_Mansion' in d]
# ... multi-hop extraction ...
</python>

<sub_agent> task: What neighborhood is the Laleli Mosque located in?
response: Laleli
<sub_agent> task: What neighborhood is the Esma Sultan Mansion located in?
response: Ortaköy

<final_answer>
No, the Laleli Mosque and Esma Sultan Mansion are not located in the same 
neighborhood. The Laleli Mosque is in the Laleli neighborhood, while the 
Esma Sultan Mansion is in the Ortaköy neighborhood.
</final_answer>

✅ Answer correct: No == no
```

### Comparison: OOLONG vs HotpotQA

| Aspect | OOLONG | HotpotQA |
|--------|--------|----------|
| Context Size | 150K+ chars | 5-10K chars |
| Files | 1 large file | 10 small files |
| Task Type | Counting/aggregation | Multi-hop reasoning |
| Strategy | Chunking + map-reduce | Document hopping |
| Sub-agent Use | Chunk analysis | Entity extraction |
| Complexity | Pattern matching | Cross-document reasoning |

## Future Environments (TODO)

### 1. Data Analysis Agent
**Status**: Planned

**Description**: Analyze datasets, compute statistics, generate insights, and create visualizations through computational reasoning.

**Key Capabilities**:
- Working with structured data (CSV, JSON, Parquet)
- Statistical analysis and transformations
- Multi-step data processing pipelines
- Generating reports and insights

**Tools Needed**:
- `read_file()` - Load data files
- `execute_code()` - Run analysis code
- `sub_agent()` - Delegate complex computations
- Libraries: pandas, numpy, matplotlib, seaborn, scipy

**Dataset Considerations**:
- Cannot use DS-1000, BIRD-SQL, DABstep, or similar benchmarks (contamination risk)
- Create synthetic datasets with known properties
- Use Kaggle datasets not in common benchmarks
- Generate data analysis tasks programmatically

**Implementation Notes**:
- Multi-file support for multiple data files
- Enhanced REPL with data science libraries
- Visualization support (save plots as files)
- Specialized prompt for data analysis workflows
- Consider adding data validation and quality checks

**Potential Task Types**:
- Exploratory data analysis (EDA)
- Statistical hypothesis testing
- Data cleaning and transformation
- Feature engineering
- Correlation and trend analysis
- Multi-dataset joins and aggregations
