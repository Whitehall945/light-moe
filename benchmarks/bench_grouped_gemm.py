"""
Benchmark Grouped GEMM for MoE Expert FFN

Compares performance of:
1. PyTorch loop-based implementation
2. CUDA Grouped GEMM kernel
3. CUDA Grouped GEMM with SwiGLU fusion
"""

import torch
import argparse
from typing import Dict

import sys
sys.path.insert(0, '.')

from light_moe.ops import grouped_gemm, grouped_gemm_swiglu, grouped_gemm_torch, grouped_gemm_swiglu_torch
from light_moe.utils import benchmark_op, print_benchmark_results


def create_expert_offsets(num_tokens: int, num_experts: int, top_k: int = 1) -> torch.Tensor:
    """Create expert offsets with roughly uniform token distribution."""
    # Simulate uniform distribution
    tokens_per_expert = (num_tokens * top_k) // num_experts
    offsets = [i * tokens_per_expert for i in range(num_experts)]
    offsets.append(num_tokens * top_k)
    return torch.tensor(offsets, dtype=torch.int32)


def run_grouped_gemm_benchmark(
    num_tokens: int = 2048,
    hidden_dim: int = 4096,
    intermediate_dim: int = 11008,
    num_experts: int = 8,
    warmup: int = 10,
    runs: int = 100,
    device: str = "cuda",
) -> Dict[str, Dict[str, float]]:
    """Run benchmark for Grouped GEMM."""
    print(f"\n{'=' * 60}")
    print(f"Grouped GEMM Benchmark Configuration:")
    print(f"  num_tokens:       {num_tokens}")
    print(f"  hidden_dim:       {hidden_dim}")
    print(f"  intermediate_dim: {intermediate_dim}")
    print(f"  num_experts:      {num_experts}")
    print(f"  device:           {device}")
    print(f"{'=' * 60}")
    
    torch.manual_seed(42)
    
    # Create test data
    total_tokens = num_tokens
    input_tensor = torch.randn(total_tokens, hidden_dim, dtype=torch.float16, device=device)
    weights = torch.randn(num_experts, intermediate_dim, hidden_dim, dtype=torch.float16, device=device)
    expert_offsets = create_expert_offsets(num_tokens, num_experts, top_k=1).to(device)
    
    results = {}
    
    # Benchmark PyTorch implementation
    print("\nBenchmarking PyTorch implementation...")
    results["PyTorch"] = benchmark_op(
        grouped_gemm_torch,
        input_tensor, weights, expert_offsets,
        warmup=warmup, runs=runs
    )
    
    # Benchmark CUDA implementation
    print("Benchmarking CUDA implementation...")
    results["CUDA"] = benchmark_op(
        grouped_gemm,
        input_tensor, weights, expert_offsets,
        warmup=warmup, runs=runs
    )
    
    return results


def run_swiglu_benchmark(
    num_tokens: int = 2048,
    hidden_dim: int = 4096,
    intermediate_dim: int = 11008,
    num_experts: int = 8,
    warmup: int = 10,
    runs: int = 100,
    device: str = "cuda",
) -> Dict[str, Dict[str, float]]:
    """Run benchmark for Grouped GEMM with SwiGLU."""
    print(f"\n{'=' * 60}")
    print(f"Grouped GEMM + SwiGLU Benchmark Configuration:")
    print(f"  num_tokens:       {num_tokens}")
    print(f"  hidden_dim:       {hidden_dim}")
    print(f"  intermediate_dim: {intermediate_dim}")
    print(f"  num_experts:      {num_experts}")
    print(f"  device:           {device}")
    print(f"{'=' * 60}")
    
    torch.manual_seed(42)
    
    # Create test data
    total_tokens = num_tokens
    input_tensor = torch.randn(total_tokens, hidden_dim, dtype=torch.float16, device=device)
    gate_weights = torch.randn(num_experts, intermediate_dim, hidden_dim, dtype=torch.float16, device=device)
    up_weights = torch.randn(num_experts, intermediate_dim, hidden_dim, dtype=torch.float16, device=device)
    down_weights = torch.randn(num_experts, hidden_dim, intermediate_dim, dtype=torch.float16, device=device)
    expert_offsets = create_expert_offsets(num_tokens, num_experts, top_k=1).to(device)
    
    results = {}
    
    # Benchmark PyTorch implementation
    print("\nBenchmarking PyTorch SwiGLU implementation...")
    results["PyTorch"] = benchmark_op(
        grouped_gemm_swiglu_torch,
        input_tensor, gate_weights, up_weights, down_weights, expert_offsets,
        warmup=warmup, runs=runs
    )
    
    # Benchmark CUDA implementation
    print("Benchmarking CUDA SwiGLU implementation...")
    results["CUDA"] = benchmark_op(
        grouped_gemm_swiglu,
        input_tensor, gate_weights, up_weights, down_weights, expert_offsets,
        warmup=warmup, runs=runs
    )
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Benchmark Grouped GEMM for MoE")
    parser.add_argument("--num_tokens", type=int, default=2048)
    parser.add_argument("--hidden_dim", type=int, default=4096)
    parser.add_argument("--intermediate_dim", type=int, default=11008)
    parser.add_argument("--num_experts", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs", type=int, default=100)
    args = parser.parse_args()
    
    if not torch.cuda.is_available():
        print("CUDA not available, exiting.")
        return
    
    # Run Grouped GEMM benchmark
    results = run_grouped_gemm_benchmark(
        num_tokens=args.num_tokens,
        hidden_dim=args.hidden_dim,
        intermediate_dim=args.intermediate_dim,
        num_experts=args.num_experts,
        warmup=args.warmup,
        runs=args.runs,
    )
    print_benchmark_results(results, "Grouped GEMM Benchmark")
    
    # Run SwiGLU benchmark
    results_swiglu = run_swiglu_benchmark(
        num_tokens=args.num_tokens,
        hidden_dim=args.hidden_dim,
        intermediate_dim=args.intermediate_dim,
        num_experts=args.num_experts,
        warmup=args.warmup,
        runs=args.runs,
    )
    print_benchmark_results(results_swiglu, "Grouped GEMM + SwiGLU Benchmark")
    
    # Scaling test
    print("\n" + "=" * 60)
    print("Scaling with batch size (Grouped GEMM):")
    print("=" * 60)
    
    for num_tokens in [256, 512, 1024, 2048, 4096, 8192]:
        results = run_grouped_gemm_benchmark(
            num_tokens=num_tokens,
            hidden_dim=args.hidden_dim,
            intermediate_dim=args.intermediate_dim,
            num_experts=args.num_experts,
            warmup=5,
            runs=30,
        )
        
        pytorch_ms = results["PyTorch"]["mean_ms"]
        cuda_ms = results["CUDA"]["mean_ms"]
        speedup = pytorch_ms / cuda_ms
        
        print(f"num_tokens={num_tokens:5d}: PyTorch={pytorch_ms:.3f}ms, "
              f"CUDA={cuda_ms:.3f}ms, Speedup={speedup:.2f}x")


if __name__ == "__main__":
    main()
