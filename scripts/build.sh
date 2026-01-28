#!/bin/bash
# Build script for Light-MoE

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

echo "Building Light-MoE..."
echo "Project directory: $PROJECT_DIR"

# Check for CUDA
if ! command -v nvcc &> /dev/null; then
    echo "Warning: nvcc not found in PATH"
    echo "Trying conda environment..."
fi

# Install in development mode
pip install -e . -v

echo ""
echo "Build complete!"
echo "Run tests with: pytest tests/ -v"
