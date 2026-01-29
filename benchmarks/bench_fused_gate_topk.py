"""
Benchmark Fused Gate + TopK Operator

Compares performance of:
1. PyTorch reference implementation
2. CUDA fused kernel (if available)
"""

import torch
import argparse
from typing import Dict

import sys
sys.path.insert(0, '.')

from light_moe.ops import fused_gate_topk, fused_gate_topk_torch
from light_moe.utils import benchmark_op, print_benchmark_results


def run_benchmark(
    num_tokens: int = 1024,
    hidden_dim: int = 4096,
    num_experts: int = 8,
    top_k: int = 2,
    warmup: int = 10,
    runs: int = 100,
    device: str = "cuda",
) -> Dict[str, Dict[str, float]]:
    """
    Run benchmark for Fused Gate + TopK.
    
    Args:
        num_tokens: Number of tokens to process
        hidden_dim: Hidden dimension size
        num_experts: Number of experts
        top_k: Number of experts to select
        warmup: Warmup iterations
        runs: Benchmark iterations
        device: Device to run on
        
    Returns:
        Dict mapping implementation name to timing stats
    """
    print(f"\n{'=' * 60}")
    print(f"Benchmark Configuration:")
    print(f"  num_tokens:  {num_tokens}")
    print(f"  hidden_dim:  {hidden_dim}")
    print(f"  num_experts: {num_experts}")
    print(f"  top_k:       {top_k}")
    print(f"  device:      {device}")
    print(f"{'=' * 60}")
    
    # Create input tensors
    torch.manual_seed(42)
    hidden_states = torch.randn(
        num_tokens, hidden_dim, dtype=torch.float16, device=device
    )
    gate_weight = torch.randn(
        num_experts, hidden_dim, dtype=torch.float16, device=device
    )
    
    results = {}
    
    # Benchmark PyTorch implementation
    print("\nBenchmarking PyTorch implementation...")
    results["PyTorch"] = benchmark_op(
        fused_gate_topk_torch,
        hidden_states, gate_weight, top_k,
        warmup=warmup, runs=runs
    )
    
    # Benchmark CUDA implementation (or fallback)
    print("Benchmarking CUDA implementation...")
    results["CUDA"] = benchmark_op(
        fused_gate_topk,
        hidden_states, gate_weight, top_k,
        warmup=warmup, runs=runs
    )
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Benchmark Fused Gate + TopK")
    parser.add_argument("--num_tokens", type=int, default=1024)
    parser.add_argument("--hidden_dim", type=int, default=4096)
    parser.add_argument("--num_experts", type=int, default=8)
    parser.add_argument("--top_k", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs", type=int, default=100)
    args = parser.parse_args()
    
    if not torch.cuda.is_available():
        print("CUDA not available, exiting.")
        return
    
    results = run_benchmark(
        num_tokens=args.num_tokens,
        hidden_dim=args.hidden_dim,
        num_experts=args.num_experts,
        top_k=args.top_k,
        warmup=args.warmup,
        runs=args.runs,
    )
    
    print_benchmark_results(results, "Fused Gate + TopK Benchmark")
    
    # Test different batch sizes
    print("\n" + "=" * 60)
    print("Scaling with batch size:")
    print("=" * 60)
    
    for num_tokens in [128, 256, 512, 1024, 2048, 4096, 8192, 16384]:
        results = run_benchmark(
            num_tokens=num_tokens,
            hidden_dim=args.hidden_dim,
            num_experts=args.num_experts,
            top_k=args.top_k,
            warmup=5,
            runs=50,
        )
        
        pytorch_ms = results["PyTorch"]["mean_ms"]
        cuda_ms = results["CUDA"]["mean_ms"]
        speedup = pytorch_ms / cuda_ms
        
        print(f"num_tokens={num_tokens:5d}: PyTorch={pytorch_ms:.3f}ms, "
              f"CUDA={cuda_ms:.3f}ms, Speedup={speedup:.2f}x")


if __name__ == "__main__":
    main()
