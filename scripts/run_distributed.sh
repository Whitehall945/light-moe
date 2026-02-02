#!/bin/bash
# Light-MoE Multi-GPU Launch Script
# 
# Usage:
#   ./scripts/run_distributed.sh [NUM_GPUS] [SCRIPT] [ARGS...]
#
# Examples:
#   ./scripts/run_distributed.sh 8 benchmarks/bench_raw_bandwidth.py
#   ./scripts/run_distributed.sh 8 tests/test_all_to_all.py
#   ./scripts/run_distributed.sh 8 benchmarks/bench_distributed_moe.py --batch_size 256

set -e

NUM_GPUS=${1:-8}
SCRIPT=${2:-"benchmarks/bench_raw_bandwidth.py"}
shift 2 || true

# Get script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

echo "========================================"
echo "Light-MoE Distributed Launch"
echo "========================================"
echo "GPUs: $NUM_GPUS"
echo "Script: $SCRIPT"
echo "Args: $@"
echo "========================================"

# Check CUDA devices
nvidia-smi -L | head -n $NUM_GPUS

# Set NCCL environment variables
export NCCL_DEBUG=WARN
export NCCL_IB_DISABLE=1  # Disable InfiniBand (use PCIe)
export NCCL_P2P_LEVEL=NVL  # Try NVLink first, fallback to PCIe

# Run with torchrun
torchrun \
    --standalone \
    --nproc_per_node=$NUM_GPUS \
    --master_port=29500 \
    "$SCRIPT" "$@"

echo "========================================"
echo "Done!"
echo "========================================"
