"""
Benchmark complete MoE Layer
"""

import torch
import argparse

import sys
sys.path.insert(0, '.')

from light_moe.layers import MoELayer
from light_moe.utils import benchmark_op, print_benchmark_results


def run_benchmark(
    batch_size: int = 4,
    seq_len: int = 256,
    hidden_dim: int = 4096,
    intermediate_dim: int = 14336,
    num_experts: int = 8,
    top_k: int = 2,
    warmup: int = 5,
    runs: int = 20,
):
    """Benchmark complete MoE layer"""
    
    print(f"\n{'=' * 60}")
    print(f"MoE Layer Benchmark Configuration:")
    print(f"  batch_size:       {batch_size}")
    print(f"  seq_len:          {seq_len}")
    print(f"  hidden_dim:       {hidden_dim}")
    print(f"  intermediate_dim: {intermediate_dim}")
    print(f"  num_experts:      {num_experts}")
    print(f"  top_k:            {top_k}")
    print(f"  Total tokens:     {batch_size * seq_len}")
    print(f"{'=' * 60}")
    
    # Create model and input
    torch.manual_seed(42)
    
    model = MoELayer(
        hidden_dim=hidden_dim,
        intermediate_dim=intermediate_dim,
        num_experts=num_experts,
        top_k=top_k,
    ).cuda().half()
    
    hidden_states = torch.randn(
        batch_size, seq_len, hidden_dim,
        dtype=torch.float16, device='cuda'
    )
    
    # Warmup
    for _ in range(warmup):
        with torch.no_grad():
            _ = model(hidden_states)
    
    torch.cuda.synchronize()
    
    # Benchmark
    results = benchmark_op(
        lambda x: model(x),
        hidden_states,
        warmup=0, runs=runs  # Already warmed up
    )
    
    print(f"\nResults:")
    print(f"  Mean latency:  {results['mean_ms']:.3f} ms")
    print(f"  Std:           {results['std_ms']:.3f} ms")
    print(f"  Throughput:    {(batch_size * seq_len) / (results['mean_ms'] / 1000):.0f} tokens/s")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Benchmark MoE Layer")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--seq_len", type=int, default=256)
    parser.add_argument("--hidden_dim", type=int, default=4096)
    parser.add_argument("--intermediate_dim", type=int, default=14336)
    parser.add_argument("--num_experts", type=int, default=8)
    parser.add_argument("--top_k", type=int, default=2)
    args = parser.parse_args()
    
    if not torch.cuda.is_available():
        print("CUDA not available, exiting.")
        return
    
    run_benchmark(
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        hidden_dim=args.hidden_dim,
        intermediate_dim=args.intermediate_dim,
        num_experts=args.num_experts,
        top_k=args.top_k,
    )


if __name__ == "__main__":
    main()
