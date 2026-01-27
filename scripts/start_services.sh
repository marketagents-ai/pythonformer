#!/bin/bash

# Pythonformer Service Management Script
# Starts Docker DB, Sandbox REPL Server, and Dashboard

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

echo "--- Checking Services ---"

# Helper function to check if a port is in use
is_port_in_use() {
    lsof -nP -iTCP:$1 -sTCP:LISTEN > /dev/null 2>&1
}

# 1. Start Docker Containers (Database)
if is_port_in_use $DB_PORT; then
    echo "PostgreSQL is already running on port $DB_PORT."
else
    echo "Starting PostgreSQL (Docker)..."
    docker-compose -f pythonformer/core/services/storage/docker/docker-compose.yaml up -d || echo "Warning: docker-compose failed, might already be up."
    echo "Waiting for DB to be ready..."
    sleep 2
fi

# 2. Initialize Database Schema
echo "Checking Database Schema..."
python3 scripts/init_db.py || echo "Warning: Database initialization returned non-zero. Might already be initialized."

# 3. Start Sandbox REPL Server
if is_port_in_use $SANDBOX_PORT; then
    echo "Sandbox REPL Server is already running on port $SANDBOX_PORT."
else
    echo "Starting Sandbox REPL Server on port $SANDBOX_PORT..."
    python3 -m pythonformer.core.services.sandboxes.server --port "$SANDBOX_PORT" > sandbox_server.log 2>&1 &
    echo $! > .sandbox.pid
    sleep 1
fi

# 4. Start Dashboard
if is_port_in_use $DASHBOARD_PORT; then
    echo "Dashboard is already running on port $DASHBOARD_PORT."
else
    echo "Starting Dashboard on port $DASHBOARD_PORT..."
    python3 -m uvicorn pythonformer.core.dashboard.app:app --host 0.0.0.0 --port "$DASHBOARD_PORT" > dashboard.log 2>&1 &
    echo $! > .dashboard.pid
    sleep 2
fi

echo "--- Services Ready ---"
echo "Database:  localhost:$DB_PORT"
echo "Sandbox:   localhost:$SANDBOX_PORT"
echo "Dashboard: http://localhost:$DASHBOARD_PORT"
echo ""

# 5. Open Dashboard in browser (macOS)
if [[ "$OSTYPE" == "darwin"* ]]; then
    echo "Opening Dashboard in browser..."
    open "http://localhost:$DASHBOARD_PORT"
fi

echo "Logs: sandbox_server.log, dashboard.log"
 echo "To stop: kill \$(cat .sandbox.pid .dashboard.pid 2>/dev/null)"
