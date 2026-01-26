#!/bin/bash

# Pythonformer Service Management Script
# Starts Docker DB, Sandbox REPL Server, and Dashboard

set -e

# Get project root
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

# Load .env if exists
if [ -f .env ]; then
    export $(grep -v '^#' .env | xargs)
fi

DB_PORT=${DB_PORT:-5433}
SANDBOX_PORT=${SANDBOX_PORT:-5003}
DASHBOARD_PORT=${DASHBOARD_PORT:-8000}

echo "--- Starting Services ---"

# 1. Start Docker Containers (Database)
echo "Starting PostgreSQL (Docker)..."
docker-compose -f pythonformer/core/services/storage/docker/docker-compose.yaml up -d
echo "Waiting for DB to be ready..."
sleep 2

# 2. Initialize Database Schema
echo "Initializing Database Schema..."
python3 scripts/init_db.py

# 3. Start Sandbox REPL Server (Background)
echo "Starting Sandbox REPL Server on port $SANDBOX_PORT..."
python3 -m pythonformer.core.services.sandboxes.server --port "$SANDBOX_PORT" > sandbox_server.log 2>&1 &
echo $! > .sandbox.pid

# 4. Start Dashboard (Background)
echo "Starting Dashboard on port $DASHBOARD_PORT..."
python3 -m uvicorn pythonformer.core.dashboard.app:app --host 0.0.0.0 --port "$DASHBOARD_PORT" > dashboard.log 2>&1 &
echo $! > .dashboard.pid

echo "--- Services Started ---"
echo "Database:  localhost:$DB_PORT"
echo "Sandbox:   localhost:$SANDBOX_PORT"
echo "Dashboard: http://localhost:$DASHBOARD_PORT"
echo ""
echo "Logs: sandbox_server.log, dashboard.log"
echo "To stop: kill \$(cat .sandbox.pid .dashboard.pid)"
