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

echo "--- Stopping existing sandbox and dashboard ---"
# Stop by saved PIDs
for pidfile in .sandbox.pid .dashboard.pid; do
    if [ -f "$pidfile" ]; then
        pid=$(cat "$pidfile")
        if kill -0 "$pid" 2>/dev/null; then
            echo "Stopping PID $pid ($pidfile)..."
            kill "$pid" 2>/dev/null || true
            sleep 1
            kill -9 "$pid" 2>/dev/null || true
        fi
        rm -f "$pidfile"
    fi
done
# Stop anything still bound to sandbox/dashboard ports
for port in $SANDBOX_PORT $DASHBOARD_PORT; do
    pid=$(lsof -nP -iTCP:$port -sTCP:LISTEN -t 2>/dev/null | head -1)
    if [ -n "$pid" ]; then
        echo "Stopping process $pid on port $port..."
        kill "$pid" 2>/dev/null || true
        sleep 1
        kill -9 "$pid" 2>/dev/null || true
    fi
done
sleep 1
echo "--- Checking Services ---"

# Helper function to check if a port is in use
is_port_in_use() {
    lsof -nP -iTCP:$1 -sTCP:LISTEN > /dev/null 2>&1
}

# Check if Docker daemon is running (required for DB)
docker_available() {
    docker info >/dev/null 2>&1
}

# 1. Start Docker Containers (Database)
DB_AVAILABLE=false
if is_port_in_use $DB_PORT; then
    echo "PostgreSQL is already running on port $DB_PORT."
    DB_AVAILABLE=true
elif docker_available; then
    echo "Starting PostgreSQL (Docker)..."
    if docker-compose -f pythonformer/core/services/storage/docker/docker-compose.yaml up -d 2>/dev/null; then
        echo "Waiting for DB to be ready..."
        sleep 2
        DB_AVAILABLE=true
    else
        echo "Warning: docker-compose failed. Database may not be available."
    fi
else
    echo "Docker is not running. Database and dashboard data will be unavailable."
    echo "  Start Docker Desktop (or the Docker daemon), then run this script again for DB + dashboard data."
fi

# 2. Initialize Database Schema (only meaningful when DB is or was started)
echo "Checking Database Schema..."
if python3 scripts/init_db.py 2>/dev/null; then
    DB_AVAILABLE=true
else
    if [ "$DB_AVAILABLE" = false ]; then
        echo "Database not available (Docker not running or not ready). Dashboard will start but cannot load data."
    else
        echo "Warning: Database schema init returned non-zero. Might already be initialized."
    fi
fi

# 3. Start Sandbox REPL Server
echo "Starting Sandbox REPL Server on port $SANDBOX_PORT..."
python3 -m pythonformer.core.services.sandboxes.server --port "$SANDBOX_PORT" > sandbox_server.log 2>&1 &
echo $! > .sandbox.pid
sleep 1

# 4. Start Dashboard
echo "Starting Dashboard on port $DASHBOARD_PORT..."
python3 -m uvicorn pythonformer.core.dashboard.app:app --host 0.0.0.0 --port "$DASHBOARD_PORT" > dashboard.log 2>&1 &
echo $! > .dashboard.pid
sleep 2

echo "--- Services Ready ---"
echo "Database:  localhost:$DB_PORT $([ "$DB_AVAILABLE" = true ] && echo '(available)' || echo '(not running - start Docker for dashboard data)')"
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
