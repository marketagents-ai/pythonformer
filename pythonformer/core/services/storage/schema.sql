-- Pythonformer Core Database Schema
-- Consolidates models for trajectories, turns, and execution results.

-- Enable required extensions
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS vector;

-- Requests table for tracking LLM orchestrator calls
CREATE TABLE IF NOT EXISTS requests (
    id SERIAL PRIMARY KEY,
    model TEXT,
    messages JSONB,
    system TEXT,
    prompt_context_id TEXT,
    start_time TIMESTAMP WITH TIME ZONE,
    end_time TIMESTAMP WITH TIME ZONE,
    total_time FLOAT,
    max_tokens INTEGER,
    temperature FLOAT,
    raw_response JSONB,
    completion_tokens INTEGER,
    prompt_tokens INTEGER,
    total_tokens INTEGER,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Trajectories table: Top-level container for a rollout episode
CREATE TABLE IF NOT EXISTS trajectories (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    task_id TEXT,
    environment TEXT,
    success BOOLEAN NOT NULL,
    final_answer TEXT,
    num_code_blocks INTEGER DEFAULT 0,
    num_errors INTEGER DEFAULT 0,
    total_reward DOUBLE PRECISION DEFAULT 0.0,
    step_rewards_json TEXT DEFAULT '[]',
    system_prompt TEXT,
    model_name TEXT,
    metadata_json TEXT DEFAULT '{}',
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP WITH TIME ZONE
);

CREATE INDEX IF NOT EXISTS idx_trajectories_task_id ON trajectories(task_id);
CREATE INDEX IF NOT EXISTS idx_trajectories_environment ON trajectories(environment);
CREATE INDEX IF NOT EXISTS idx_trajectories_created_at ON trajectories(created_at);

-- Turns table: Individual conversation turns within a trajectory
CREATE TABLE IF NOT EXISTS turns (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    trajectory_id UUID REFERENCES trajectories(id) ON DELETE CASCADE,
    turn_index INTEGER DEFAULT 0,
    role TEXT NOT NULL, -- 'user', 'assistant', 'tool'
    content TEXT NOT NULL,
    code TEXT,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP WITH TIME ZONE
);

CREATE INDEX IF NOT EXISTS idx_turns_trajectory_id ON turns(trajectory_id);

-- Executions table: Detailed results of code execution in a turn
CREATE TABLE IF NOT EXISTS executions (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    turn_id UUID REFERENCES turns(id) ON DELETE CASCADE,
    success BOOLEAN NOT NULL,
    output TEXT DEFAULT '',
    error TEXT,
    truncated BOOLEAN DEFAULT FALSE,
    execution_time_ms INTEGER DEFAULT 0,
    files_created_json TEXT DEFAULT '[]',
    variables_json TEXT DEFAULT '{}',
    state_json TEXT DEFAULT '{}',
    state_formatted TEXT DEFAULT '(empty state)',
    done BOOLEAN DEFAULT FALSE,
    final_answer TEXT,
    iteration INTEGER DEFAULT 0,
    reward FLOAT DEFAULT 0.0,
    episode_state_json TEXT DEFAULT '{}',
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP WITH TIME ZONE
);

CREATE INDEX IF NOT EXISTS idx_executions_turn_id ON executions(turn_id);

-- Sub-agent calls record
CREATE TABLE IF NOT EXISTS sub_agent_calls (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    execution_id UUID REFERENCES executions(id) ON DELETE CASCADE,
    task TEXT NOT NULL,
    system_prompt TEXT,
    response TEXT,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_sub_agent_calls_execution_id ON sub_agent_calls(execution_id);

-- ShareGPT datasets table for post-processing
CREATE TABLE IF NOT EXISTS sharegpt_datasets (
    id SERIAL PRIMARY KEY,
    task_id TEXT,
    conversations JSONB,
    metadata JSONB,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Sandbox sessions table for tracking container lifecycle
CREATE TABLE IF NOT EXISTS sandbox_sessions (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    session_id TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    ready_at TIMESTAMP WITH TIME ZONE,
    last_execution_at TIMESTAMP WITH TIME ZONE,
    completed_at TIMESTAMP WITH TIME ZONE,
    total_reward DOUBLE PRECISION DEFAULT 0.0,
    total_executions INTEGER DEFAULT 0,
    successful_executions INTEGER DEFAULT 0,
    failed_executions INTEGER DEFAULT 0,
    total_execution_time_ms INTEGER DEFAULT 0,
    interpreter_json TEXT DEFAULT '{}',
    episode_json TEXT DEFAULT '{}',
    config_json TEXT DEFAULT '{}',
    environment TEXT,
    trajectory_id UUID,
    updated_at TIMESTAMP WITH TIME ZONE
);

CREATE INDEX IF NOT EXISTS idx_sandbox_sessions_session_id ON sandbox_sessions(session_id);
CREATE INDEX IF NOT EXISTS idx_sandbox_sessions_environment ON sandbox_sessions(environment);
CREATE INDEX IF NOT EXISTS idx_sandbox_sessions_trajectory_id ON sandbox_sessions(trajectory_id);
