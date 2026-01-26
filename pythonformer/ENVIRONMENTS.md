# Pythonformer Environments

Quick reference for all supported task environments.

## Overview

| Environment | Config Class | Context | Documents | Strategy | Example Task |
|-------------|--------------|---------|-----------|----------|--------------|
| **math-python** | `DEFAULT_MATH_PYTHON_CONFIG` | Optional | 0-1 | Direct solving | Solve x² - 4 = 0 |
| **oolong** | `DEFAULT_OOLONG_CONFIG` | 150K+ chars | 1 large file | Chunking + map-reduce | Count rolls in transcript |
| **hotpotqa** | `DEFAULT_HOTPOTQA_CONFIG` | 5-10K chars | 10 small files | Document hopping | Which magazine started first? |
| **swe** | `DEFAULT_SWE_CONFIG` | Repository | /testbed | Code exploration + editing | Fix bug in calculate_sum() |

## Architecture

Pythonformer uses a modular, pluggable environment system built on Pydantic's `BaseModel`. Each environment is a subclass of `Environment` (located in `pythonformer/envs/environment.py`) and is registered using the `@register_environment` decorator.

### Key Responsibilities
- **Task Loading**: Each environment manages its own dataset loading (usually streaming from HuggingFace).
- **Context Ingestion**: Specialized logic for saving large contexts to the sandbox (e.g., chunked file writes for OOLONG, individual document files for HotpotQA).
- **Execution Workflow**: Environments define whether `<bash>` is enabled and how initial messages are formatted.
- **Rollout Logic**: The shared `_run_standard_task` loop handles code extraction, execution (REPL/Bash), and sub-agent orchestration.

---

## Math-Python Environment

**Purpose**: General problem-solving with code.

**Context Format**:
- Optional context passed as variable or small file.
- No special processing.

**Config**: `pythonformer/envs/math_python/math_python.py`

**Tools**:
- Standard Python libraries (numpy, pandas, sympy, scipy).
- File operations (`read_file`, `save_to_file`, `list_files`).
- `sub_agent` for semantic analysis or simplification.

**Example**:
```python
import sympy as sp
x = sp.Symbol('x')
result = sp.solve(x**2 - 4, x)
print(f"Solutions: {result}")
```

**Dataset**: [nvidia/Nemotron-Math-v2](https://huggingface.co/datasets/nvidia/Nemotron-Math-v2)

---

## OOLONG Environment

**Purpose**: Long-context document analysis.

**Context Format**:
- Single `context.txt` file (often 100K+ characters).
- Saved to workspace sequentially via `_upload_context`.

**Config**: `pythonformer/envs/oolong/oolong.py`

**Tools**:
- `read_file('context.txt')` - Load full context.
- `search_files(query, pattern)` - Search across the document.
- `sub_agent(task, system_prompt)` - Used heavily for chunk-wise semantic analysis.

**Strategy**:
1. Load context file in Python.
2. Chunk into manageable pieces (e.g., 200 lines).
3. Use `sub_agent_batch` to process chunks in parallel.
4. Aggregate counts or facts in the main REPL thread.

**Example**:
```python
context = read_file('context.txt')
lines = context.split('\n')
chunk_size = 200
results = []

for i in range(0, len(lines), chunk_size):
    chunk = '\n'.join(lines[i:i+chunk_size])
    count = sub_agent(
        task=f"Count dice rolls in this chunk. Return just the number.\n\n{chunk}",
        system_prompt="You count dice rolls. Return only an integer."
    )
    results.append(int(count) if count.isdigit() else 0)

total = sum(results)
FINAL(total)
```

**Dataset**: [OOLONG benchmark](https://huggingface.co/datasets/oolongbench/oolong-real)

---

## HotpotQA Environment

**Purpose**: Multi-hop reasoning over multiple documents.

**Context Format**:
- Multiple files: `doc_01_Title.txt`, `doc_02_Title.txt`, ...
- Documents are saved individually in the workspace.

**Config**: `pythonformer/envs/hotpotqa/hotpotqa.py`

**Tools**:
- `list_files("doc_*.txt")` - List all available evidence.
- `read_file(filename)` - Read a specific source.
- `sub_agent(task, context=...)` - Extract entities or facts from a specific document.

**Strategy**:
1. `list_files` to discover document titles.
2. Use Python to filter documents based on the query.
3. Call `sub_agent` with document content to extract the first hop fact.
4. Use the first fact to find and read the next document (the bridge step).
5. Compare/combine the final results.

**Dataset**: [HotpotQA](https://huggingface.co/datasets/hotpotqa/hotpot_qa)

---

## SWE Environment (Software Engineering)

**Purpose**: Bug fixing and feature implementation using real-world repositories.

**Context Format**:
- Repository cloned at `/testbed`.
- Fully isolated Docker container with dependencies.

**Config**: `pythonformer/envs/swe/swe.py`

**Tools**:
- **Python blocks** (`<python>`) - For logic, code analysis, and file editing.
- **Bash blocks** (`<bash>`) - For `pytest`, `pip`, `grep`, and `ls`.
- Automatic propagation of DB credentials for sub-agent logging.

**Strategy**:
1. Explore structure with `<bash>` (`ls -R`).
2. Locating buggy code with `grep` or `search_files`.
3. Read relevant files and analyze with `sub_agent`.
4. Iterate on fixes in `<python>`, then verify with `<bash> pytest`.

**Dataset**: [SWE-bench/SWE-smith-py](https://huggingface.co/datasets/SWE-bench/SWE-smith-py)

---

## Comparison Summary

| Feature | math-python | oolong | hotpotqa | swe |
|---------|-------------|--------|----------|-----|
| **REPL Access** | Full | Full | Full | Full |
| **Bash Access** | Optional | No | No | Yes |
| **Filesystem** | Minimal | Single File | Multiple Files | Repository |
| **Sub-Agent** | Optional | High Usage | Medium Usage | Medium Usage |
| **Isolation** | Flask Session | Flask Session | Flask Session | Docker Container |

---

## Running Examples

The `python -m pythonformer.run` CLI automatically resolves environments and their default configurations.

```bash
# Math tasks (default)
python -m pythonformer.run --env math-python --limit 10 --debug

# Long-context retrieval
python -m pythonformer.run --env oolong --limit 4 --debug

# Multi-hop QA
python -m pythonformer.run --env hotpotqa --limit 4 --debug

# Software Engineering (requires Docker)
python -m pythonformer.run --env swe --limit 2 --debug
```

## Adding a New Environment

1.  **Define Subclass**: Create a new directory in `pythonformer/envs/` (e.g., `my_task/`).
2.  **Inherit & Register**:
    ```python
    @register_environment(name="my-task", env_type=EnvironmentType.MY_TASK)
    class MyTaskEnv(Environment):
        default_config = DEFAULT_MY_TASK_CONFIG
        ...
    ```
3.  **Override Methods**:
    - `load_tasks()`: How to fetch data.
    - `format_initial_message()`: The first prompt to the LLM.
    - `prepare_session()`: (Optional) Setup files/variables in the REPL.
4.  **Add to CLI**: The CLI will automatically pick up any environment registered with `@register_environment`.
