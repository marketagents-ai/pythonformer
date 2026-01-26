"""Pythonformer Visualization Dashboard.

Provides a FastAPI-based web interface for exploring and analyzing
trajectories, turns, and execution results stored in the database.
"""

import uvicorn
import os
import argparse
from pythonformer.core.dashboard.app import app

def run_dashboard(host: str = "0.0.0.0", port: int = 8000, flatten_json: bool = False):
    """Run the dashboard server."""
    print(f"Starting Pythonformer Dashboard on http://{host}:{port}")
    # We pass the flatten_json flag via an environment variable or similar 
    # since app.py currently uses global args. 
    # For now, let's just run uvicorn.
    uvicorn.run(app, host=host, port=port)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Pythonformer Dashboard")
    parser.add_argument("--host", default="0.0.0.0", help="Binding host")
    parser.add_argument("--port", type=int, default=8000, help="Binding port")
    parser.add_argument("--flatten-json", action="store_true", help="Flatten JSON columns")
    args = parser.parse_args()
    
    run_dashboard(host=args.host, port=args.port, flatten_json=args.flatten_json)
