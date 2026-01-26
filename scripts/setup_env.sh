#!/bin/bash

# Pythonformer Environment Setup Script
# Installs dependencies and local packages

set -e

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

echo "--- Setting up Pythonformer Environment ---"

# 1. Install Pythonformer in editable mode
echo "Installing pythonformer..."
pip install -e .

# 2. Install minference in editable mode
if [ -d "minference" ]; then
    echo "Installing minference..."
    pip install -e minference/
else
    echo "Warning: minference directory not found."
fi

# 3. Check for .env file
if [ ! -f ".env" ]; then
    echo "Warning: .env file not found. Copying .env.example if available..."
    if [ -f "example.env" ]; then
        cp example.env .env
    elif [ -f ".env.example" ]; then
        cp .env.example .env
    fi
fi

echo "--- Setup Complete ---"
