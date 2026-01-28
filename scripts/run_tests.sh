#!/bin/bash
# Run tests for Light-MoE

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

echo "Running Light-MoE tests..."

# Run pytest
pytest tests/ -v --tb=short

echo ""
echo "All tests passed!"
