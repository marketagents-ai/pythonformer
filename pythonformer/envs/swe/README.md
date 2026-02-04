# SWE (Software Engineering) Environment

The SWE environment enables RL training data generation for code editing and bug fixing tasks using SWE-bench datasets. It provides Docker-based execution with repository access, parallel rollouts for efficient sampling, and comprehensive quality validation.

## Architecture

### One Container, Multiple Sessions

The SWE environment uses an efficient **one container, multiple sessions** architecture for parallel rollouts:

```
┌─────────────────────────────────────────────────────────────┐
│ Docker Container (swesmith/pytest-dev__iniconfig)           │
│                                                              │
│  ┌──────────────────────────────────────────────────────┐  │
│  │ REPL Server (Flask app on port 5003)                 │  │
│  │                                                       │  │
│  │  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐ │  │
│  │  │ Session 0   │  │ Session 1   │  │ Session 2   │ │  │
│  │  │ (Rollout 0) │  │ (Rollout 1) │  │ (Rollout 2) │ │  │
│  │  │             │  │             │  │             │  │  │
│  │  │ Python REPL │  │ Python REPL │  │ Python REPL │ │  │
│  │  │ Bash Shell  │  │ Bash Shell  │  │ Bash Shell  │ │  │
│  │  │ /testbed    │  │ /testbed    │  │ /testbed    │ │  │
│  │  └─────────────┘  └─────────────┘  └─────────────┘ │  │
│  └──────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
```

**Key Benefits:**
- **Fast**: One container startup instead of N (saves 30-60s per task)
- **Efficient**: Shared Docker image and repository code
- **Isolated**: Each rollout has independent Python namespace and bash environment
- **Scalable**: Support for 1-16+ rollouts per task

### Components

#### Core Files

- **`swe_env.py`** - Main environment implementation
  - `SWEEnv`: Environment class with Docker integration
  - `repl_sessions()`: Multi-session management for parallel rollouts
  - Task loading from SWE-bench datasets
  
- **`swe_prompt.py`** - System prompts with strict format rules
  - XML tag enforcement (`<python>`, `<bash>`, `<final_answer>`)
  - Action-first behavior (no prose before code)
  - Examples of correct/incorrect format

#### Supporting Services

- **`DockerSandboxService`** - Container and session management
  - Located in `pythonformer/core/services/sandboxes/`
  - Handles container lifecycle (start/stop)
  - Creates/deletes REPL sessions
  - Manages resource limits

- **`REPLClient`** - Communication with REPL server
  - HTTP-based protocol
  - Session-aware execution
  - Timeout and error handling

## Quick Start

### Basic Usage

```bash
# Run 5 tasks with 4 rollouts each
python pythonformer/run.py \
    --env swe \
    --limit 5 \
    --num-rollouts 4 \
    --debug
```

### Configuration

**Via CLI:**
```bash
python pythonformer/run.py \
    --env swe \
    --dataset "SWE-bench/SWE-smith-py" \
    --filter-repos "swesmith/pytest-dev__iniconfig.16793ead" \
    --num-rollouts 4 \
    --max-turns 50 \
    --limit 10
```

**Via Config File:**
```python
from pythonformer.envs.config import EnvConfig, DatasetSettings

config = EnvConfig(
    name="swe",
    dataset=DatasetSettings(
        dataset_name="SWE-bench/SWE-smith-py",
        filter_repos=["swesmith/pytest-dev__iniconfig.16793ead"],
        num_rollouts=4,
        limit=10,
    ),
    repl=REPLSettings(
        max_turns=50,
        timeout_seconds=300,
    ),
)
```

## Parallel Rollouts

### What Are Rollouts?

Rollouts are multiple independent solution attempts for the same task. They enable:
- **Best-of-N sampling**: Select the best solution from N attempts
- **GRPO training**: Group Relative Policy Optimization with advantage estimation
- **Diverse solutions**: Different approaches to the same problem
- **Better data quality**: Filter out failed attempts

### How It Works

1. **Task Loading**: Load a SWE-bench task with problem statement
2. **Container Start**: Pull Docker image and start container (once)
3. **Session Creation**: Create N REPL sessions in the container
4. **Parallel Generation**: Generate responses for all active rollouts
5. **Independent Execution**: Each rollout executes in its own session
6. **Termination Policies**: Rollouts terminate independently based on:
   - Success (provided `<final_answer>`)
   - Max turns reached
   - Max errors exceeded
   - Format violations
7. **Best Selection**: Choose best rollout based on reward
8. **Quality Filtering**: Only export successful rollouts to ShareGPT

### Configuration

**Recommended Settings:**

| Use Case | num_rollouts | max_turns | Notes |
|----------|--------------|-----------|-------|
| Development | 2-3 | 10-20 | Fast iteration |
| Production | 4-8 | 50 | Good diversity |
| GRPO Training | 8-16 | 50 | More samples for advantage |

**Example:**
```bash
# Production training run
python pythonformer/run.py \
    --env swe \
    --num-rollouts 8 \
    --max-turns 50 \
    --batch-size 4 \
    --limit 100
```

### Termination Policies

Rollouts terminate when:
- ✅ **Success**: Model provides `<final_answer>` tag
- ❌ **Max Turns**: Reached `max_turns` without answer
- ❌ **Max Errors**: Too many execution errors
- ❌ **Format Violations**: Invalid response format

**Active Rollout Management:**
- Only active rollouts generate responses each turn
- Failed rollouts are skipped (saves inference costs)
- Container stays alive until all rollouts complete

## Training Data Quality

### ShareGPT Validation

The environment performs comprehensive validation before exporting to ShareGPT:

#### Format Validation
- ✅ Conversation ends with `gpt` message (not `tool`)
- ✅ Last message contains `<final_answer>` tag
- ✅ No consecutive same-role messages
- ✅ No markdown code blocks (must use XML tags)
- ✅ No plain text before tags (action-first)
- ✅ No orphaned `<think>` tags

#### Success Validation
- ✅ Rollout completed successfully
- ✅ At least one code block executed
- ✅ No exceptions during execution
- ✅ Proper termination (not timeout)

**Result**: Only high-quality, successful trajectories in training data.

### Strict Format Rules

The system prompt enforces strict XML format:

**✅ CORRECT:**
```
<bash>
# Explore the repository structure
cd /testbed
find . -name "*.py" -type f | head -20
</bash>
```

**❌ INCORRECT:**
```
Let me explore the repository first.  ← Plain text before tag

<bash>
cd /testbed
</bash>
```

**✅ CORRECT:**
```
<python>
# Read the file to understand the issue
with open('/testbed/src/module.py', 'r') as f:
    content = f.read()
print(content)
</python>
```

**❌ INCORRECT:**
```
Here's the code:  ← Plain text before tag

```python  ← Markdown instead of XML
x = 42
```
```

## Rollout Tracking

### Database Schema

Rollouts are tracked in the database with comprehensive metrics:

**Tables:**
- `rollout_groups`: One per task, aggregates statistics
- `rollouts`: One per rollout attempt
- `trajectories`: Full conversation history
- `sharegpt_datasets`: Validated training data

**Metrics Tracked:**
- Reward (success/failure)
- Number of turns
- Code blocks executed
- Termination reason
- Format violations
- Answer correctness

### Viewing Results

**Generate Report:**
```bash
python scripts/generate_rollout_report.py
```

**Example Output:**
```
================================================================================
ROLLOUT TRACKING SUMMARY
================================================================================
Overall Metrics:
  Total Groups:              10
  Total Rollouts:            40
  Avg Group Mean Reward:     -0.45
  Avg Best Reward:           -0.25

Status Distribution:
  Completed:                 25 (62.5%)
  Failed:                    15 (37.5%)

Answer Correctness:
  Correct:                   18 (45.0%)
  Incorrect:                 22 (55.0%)
  Accuracy:                  45.0%

Quality Metrics:
  Format Violation Rate:     5.0%
  Avg Turns per Rollout:     12.3
  Avg Code Blocks:           8.5
================================================================================
```

**Query Database:**
```sql
-- View rollout statistics
SELECT 
    rg.task_id,
    rg.num_rollouts,
    rg.mean_reward,
    rg.best_reward,
    COUNT(r.id) as total_rollouts,
    SUM(CASE WHEN r.status = 'completed' THEN 1 ELSE 0 END) as completed
FROM rollout_groups rg
LEFT JOIN rollouts r ON r.group_id = rg.id
GROUP BY rg.id;

-- View ShareGPT export rate
SELECT 
    COUNT(DISTINCT t.id) as total_trajectories,
    COUNT(DISTINCT s.trajectory_id) as exported_to_sharegpt,
    ROUND(100.0 * COUNT(DISTINCT s.trajectory_id) / COUNT(DISTINCT t.id), 2) as export_rate
FROM trajectories t
LEFT JOIN sharegpt_datasets s ON s.trajectory_id = t.id;
```

## Docker Integration

### Image Requirements

SWE tasks use pre-built Docker images from SWE-smith:
- **Format**: `swesmith/<repo>.<commit>`
- **Example**: `swesmith/pytest-dev__iniconfig.16793ead`
- **Size**: 1.2-7.2 GB (most are 1.2-1.5 GB)
- **Contents**: Repository code at `/testbed`, Python environment, dependencies

### Container Lifecycle

1. **Pull**: Download image if not cached (one-time per image)
2. **Start**: Launch container with REPL server (30-60s)
3. **Sessions**: Create N REPL sessions for rollouts (fast)
4. **Execute**: Run code in isolated sessions
5. **Cleanup**: Delete sessions, stop container

**Resource Limits:**
- CPU: 4 cores (configurable)
- Memory: 8 GB (configurable)
- Timeout: 300s per execution (configurable)

### Session Isolation

Each rollout session has:
- ✅ **Isolated Python namespace**: Variables don't leak between rollouts
- ✅ **Isolated bash environment**: Separate working directory and env vars
- ✅ **Shared filesystem**: All sessions access `/testbed` (read-only code)
- ✅ **Independent execution**: One rollout's errors don't affect others

**Example:**
```python
# Session 0
x = 10
print(x)  # Output: 10

# Session 1 (different rollout)
print(x)  # NameError: name 'x' is not defined
```

### Troubleshooting

**Container won't start:**
```bash
# Check Docker is running
docker ps

# Check image exists
docker images | grep swesmith

# Pull image manually
docker pull swesmith/pytest-dev__iniconfig.16793ead
```

**Session timeout:**
```yaml
# Increase timeout in config
repl:
  timeout_seconds: 600  # 10 minutes
```

**Out of memory:**
```python
# Increase container memory
config = SandboxConfig.for_swe(docker_image=image_name)
config.resources.memory_limit = "16g"  # 16 GB
```

## Performance

### Benchmarks

**Single Task (4 rollouts):**
- Container startup: 30-60s (one-time)
- Session creation: <1s per session
- Code execution: 1-5s per block
- Total time: 2-5 minutes per task

**Batch Processing (10 tasks, 4 rollouts each):**
- Sequential: ~40 minutes
- Parallel (batch_size=4): ~12 minutes
- Speedup: 3.3x

### Optimization Tips

1. **Use smaller repos for testing**: Start with 1.2 GB images
2. **Cache Docker images**: Pre-pull images before large runs
3. **Adjust batch size**: Balance parallelism vs. memory
4. **Reduce max_turns**: Use 20-30 for development, 50 for production
5. **Enable termination policies**: Stop failed rollouts early

## Repository Selection

### Finding Small Repos

**Smallest repos (good for testing):**
- `swesmith/google__textfsm.c31b6007` - 79 tasks, 1.18 GB
- `swesmith/pwaller__pyfiglet.e4c5b2c9` - 45 tasks, 1.18 GB
- `swesmith/pytest-dev__iniconfig.16793ead` - 63 tasks, 1.23 GB

**Filter by repo:**
```yaml
dataset:
  filter_repos:
    - "swesmith/pytest-dev__iniconfig.16793ead"
```

### Task Statistics

**SWE-smith-py dataset:**
- Total repositories: 131
- Total tasks: ~8,000
- Average tasks per repo: ~60
- Task types: Bug fixes, feature additions, refactoring

## Advanced Usage

### Custom System Prompts

```python
from pythonformer.envs.swe import SWEEnv

class CustomSWEEnv(SWEEnv):
    def build_system_prompt(self, task: Task) -> str:
        base = super().build_system_prompt(task)
        custom = "\n\n## Custom Instructions\n- Always write tests\n- Use type hints"
        return base + custom
```

### Custom Reward Functions

```python
from pythonformer.core.rewards import RewardFunction

class TestPassReward(RewardFunction):
    def compute(self, trajectory: Trajectory) -> float:
        # Reward based on test results
        if trajectory.test_result:
            passed = trajectory.test_result.tests_passed
            total = passed + trajectory.test_result.tests_failed
            return passed / total if total > 0 else 0.0
        return 0.0
```

### Monitoring with Dashboard

```bash
# Start dashboard
python -m pythonformer.core.dashboard.app

# View at http://localhost:8050
# - Real-time trajectory monitoring
# - Rollout statistics
# - ShareGPT export status
```

## Limitations

### Known Issues

1. **Filesystem sharing**: All rollouts share `/testbed` filesystem
   - **Impact**: Writing to same file could cause conflicts
   - **Mitigation**: Use unique output filenames per rollout
   
2. **Resource limits**: Container limits shared across rollouts
   - **Impact**: Heavy rollouts may compete for CPU/memory
   - **Mitigation**: Reduce num_rollouts or increase container resources

3. **Bash state**: Bash environment isolation not 100% guaranteed
   - **Impact**: Environment variables might leak between sessions
   - **Mitigation**: Use absolute paths, avoid relying on env vars

### Future Improvements

- Copy-on-write filesystem per session
- Per-session resource limits
- Better bash isolation
- Automatic resource scaling

## Reward System

### Why SWE Needs Custom Rewards

Unlike other environments (Math, OOLONG, HotpotQA) that have simple expected answers to compare, SWE tasks only have reference patches. This means:
- `answer_correct` is always `None` (unknown)
- Standard `simple` reward function gives 0.0 for all tasks
- Need completion-based or test-based rewards instead

### Available Reward Functions

#### 1. swe_progress (Recommended for Training)
Always-positive rewards that encourage exploration and completion:

```python
Rewards:
- Base attempt: +0.2 (for trying)
- Code blocks: +0.05 per block (capped at +0.3)
- Completion: +0.5 (for final answer)
- Errors: -0.03 per error

Range: 0.2 to 1.0 (always positive)
```

**Best for**: Early training, encouraging exploration, GRPO with positive rewards

**Example**:
```python
# Successful completion with 8 code blocks, 2 errors
reward = 0.2 + 0.3 + 0.5 - 0.06 = 0.94
```

#### 2. swe_completion
Quality-focused rewards based on completion and efficiency:

```python
Rewards:
- Base completion: +0.5
- Efficiency bonus: up to +0.3 (fewer turns)
- Quality penalty: -0.05 per error
- Incomplete penalty: -0.3 (no final answer)

Range: 0.0 to 0.8
```

**Best for**: Production training with quality focus

**Example**:
```python
# Completed in 10 turns (efficient), 1 error
reward = 0.5 + 0.25 - 0.05 = 0.70
```

#### 3. swe_test_based
Infers success from behavior patterns and test results:

```python
Heuristics:
- 0 errors + 3+ code blocks = likely passed (+0.7)
- ≤2 errors + 5+ code blocks = partial success (+0.3)
- Otherwise = base reward only

Range: 0.0 to 1.2
```

**Best for**: When test results can be inferred from execution patterns

### Configuration

**Via Config File**:
```python
from pythonformer.envs.config import EnvConfig, DatasetSettings

config = EnvConfig(
    name="swe",
    dataset=DatasetSettings(
        enable_rewards=True,
        reward_function="swe_progress",  # or "swe_completion", "swe_test_based"
    ),
)
```

**Via CLI** (uses default from environment):
```bash
# Uses swe_progress by default
python pythonformer/run.py --env swe --limit 10 --num-rollouts 4
```

### Reward Verification

Check if rewards are working correctly:

```bash
# Run verification script
python verify_rewards.py

# Example output:
Reward Function: swe_progress
Recent Rollouts: 8
Positive Rewards: 8 (100.0%)
Negative Rewards: 0 (0.0%)
Zero Rewards: 0 (0.0%)
Mean Reward: 0.710
Min Reward: 0.480
Max Reward: 0.940
Best Reward: 0.940
```

### Database Queries

**View reward distribution**:
```sql
SELECT 
    reward_function,
    COUNT(*) as num_rollouts,
    AVG(total_reward) as mean_reward,
    STDDEV(total_reward) as std_reward,
    MIN(total_reward) as min_reward,
    MAX(total_reward) as max_reward
FROM trajectories
WHERE environment = 'swe'
GROUP BY reward_function;
```

**Compare reward functions**:
```sql
SELECT 
    t.reward_function,
    COUNT(*) as total,
    SUM(CASE WHEN t.total_reward > 0 THEN 1 ELSE 0 END) as positive,
    SUM(CASE WHEN t.total_reward = 0 THEN 1 ELSE 0 END) as zero,
    SUM(CASE WHEN t.total_reward < 0 THEN 1 ELSE 0 END) as negative
FROM trajectories t
WHERE t.environment = 'swe'
GROUP BY t.reward_function;
```

### Creating Custom SWE Rewards

You can create your own reward functions for SWE tasks:

```python
# In pythonformer/envs/swe/swe_rewards.py
from pythonformer.core.rewards.base import RewardFunction, register_reward_function
from pythonformer.core.models import TrajectoryMetrics

@register_reward_function("swe_custom")
class SWECustomReward(RewardFunction):
    """Custom reward for SWE tasks."""
    
    base_reward: float = 0.5
    test_pass_bonus: float = 0.5
    error_penalty: float = 0.1
    
    def compute(self, metrics: TrajectoryMetrics) -> Dict[str, Any]:
        reward = 0.0
        
        if metrics.success:
            reward += self.base_reward
            
            # Bonus for clean execution
            if metrics.num_errors == 0:
                reward += self.test_pass_bonus
        
        # Penalty for errors
        reward -= self.error_penalty * metrics.num_errors
        
        return {
            "total_reward": max(0.0, reward),  # Clamp to non-negative
            "final_step_reward": reward,
            "metadata": {
                "reward_function": self.name,
                "success": metrics.success,
                "num_errors": metrics.num_errors,
            }
        }
```

### Reward Strategy Evolution

**Current (Level 1)**: Completion-based rewards
- ✅ `swe_progress`: Always positive, encourages attempts
- ✅ `swe_completion`: Quality-focused
- ✅ `swe_test_based`: Heuristic-based inference

**Future (Level 2)**: Test result parsing
- 🚧 Parse pytest output from trajectory
- 🚧 Reward based on actual test pass/fail
- 🚧 Support partial credit

**Future (Level 3)**: Automated test execution
- 📋 Run tests after completion
- 📋 Use SWE-bench evaluation harness
- 📋 Ground truth rewards

### Comparison with Other Environments

| Environment | Expected Answer | Reward Function | Reward Range |
|-------------|----------------|-----------------|--------------|
| Math | Yes (number) | `simple` | -0.5 to 1.0 |
| OOLONG | Yes (string) | `simple` | -0.5 to 1.0 |
| HotpotQA | Yes (string) | `simple` | -0.5 to 1.0 |
| SWE | No (patch only) | `swe_progress` | 0.2 to 1.0 |

## See Also

- **Architecture**: `agent_scratchpad/SWE_PARALLEL_ROLLOUTS_PLAN.md`
- **Validation**: `agent_scratchpad/SHAREGPT_VALIDATION_FIX.md`
- **Format Rules**: `agent_scratchpad/PROMPT_FORMAT_ENFORCEMENT.md`
- **Sandbox Service**: `pythonformer/core/services/sandboxes/SANDBOX.md`
- **Dashboard**: `pythonformer/core/dashboard/readme.md`
- **Reward System**: `agent_scratchpad/REWARD_AUTO_REGISTRATION.md`
- **Reward Strategy**: `agent_scratchpad/SWE_REWARD_STRATEGY.md`
