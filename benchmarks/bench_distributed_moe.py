#!/usr/bin/env python3
"""
Distributed MoE Layer Performance Benchmark

Measures throughput and latency of the distributed MoE layer.

Run with: torchrun --nproc_per_node=8 benchmarks/bench_distributed_moe.py
"""

import os
import sys
import time
import argparse
import torch
import torch.distributed as dist
from typing import List, Tuple


def init_distributed():
    """Initialize distributed environment."""
    if not dist.is_initialized():
        dist.init_process_group(backend='nccl')
    
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    torch.cuda.set_device(local_rank)
    
    return dist.get_rank(), dist.get_world_size()


def benchmark_fn(fn, warmup: int = 10, iterations: int = 100) -> Tuple[float, float]:
    """
    Benchmark a function, returning mean and std time in milliseconds.
    """
    # Warmup
    for _ in range(warmup):
        fn()
        torch.cuda.synchronize()
    
    # Benchmark
    times = []
    for _ in range(iterations):
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        end = time.perf_counter()
        times.append((end - start) * 1000)  # ms
    
    mean_time = sum(times) / len(times)
    std_time = (sum((t - mean_time) ** 2 for t in times) / len(times)) ** 0.5
    
    return mean_time, std_time


def benchmark_distributed_moe(
    batch_size: int,
    seq_len: int,
    hidden_dim: int,
    intermediate_dim: int,
    top_k: int,
    use_quantized: bool,
    warmup: int = 10,
    iterations: int = 100,
):
    """
    Benchmark distributed MoE layer.
    """
    rank, world_size = dist.get_rank(), dist.get_world_size()
    num_experts = world_size
    num_tokens = batch_size * seq_len
    
    from light_moe.layers.distributed_moe_layer import DistributedMoELayer
    
    layer = DistributedMoELayer(
        hidden_dim=hidden_dim,
        intermediate_dim=intermediate_dim,
        num_experts=num_experts,
        top_k=top_k,
        use_quantized_comm=use_quantized,
    ).cuda()
    
    hidden_states = torch.randn(
        batch_size, seq_len, hidden_dim,
        device='cuda', dtype=torch.float16
    )
    
    def run_forward():
        with torch.no_grad():
            _ = layer(hidden_states)
    
    mean_time, std_time = benchmark_fn(run_forward, warmup, iterations)
    
    # Calculate throughput
    tokens_per_sec = num_tokens / (mean_time / 1000)
    
    return mean_time, std_time, tokens_per_sec


def benchmark_single_gpu_moe(
    batch_size: int,
    seq_len: int,
    hidden_dim: int,
    intermediate_dim: int,
    num_experts: int,
    top_k: int,
    warmup: int = 10,
    iterations: int = 100,
):
    """
    Benchmark single-GPU MoE layer (all experts on one GPU).
    """
    from light_moe.layers import LightMoELayer
    
    layer = LightMoELayer(
        hidden_dim=hidden_dim,
        intermediate_dim=intermediate_dim,
        num_experts=num_experts,
        top_k=top_k,
    ).cuda()
    
    hidden_states = torch.randn(
        batch_size, seq_len, hidden_dim,
        device='cuda', dtype=torch.float16
    )
    
    def run_forward():
        with torch.no_grad():
            _ = layer(hidden_states)
    
    mean_time, std_time = benchmark_fn(run_forward, warmup, iterations)
    
    num_tokens = batch_size * seq_len
    tokens_per_sec = num_tokens / (mean_time / 1000)
    
    return mean_time, std_time, tokens_per_sec


def run_benchmark_suite(args):
    """Run complete benchmark suite."""
    rank, world_size = dist.get_rank(), dist.get_world_size()
    
    if rank == 0:
        print("="*80)
        print("Distributed MoE Performance Benchmark")
        print("="*80)
        print(f"World size: {world_size} GPUs")
        print(f"Configuration:")
        print(f"  - Hidden dim: {args.hidden_dim}")
        print(f"  - Intermediate dim: {args.intermediate_dim}")
        print(f"  - Experts: {world_size}")
        print(f"  - Top-K: {args.top_k}")
        print(f"  - Warmup: {args.warmup}, Iterations: {args.iterations}")
        print("="*80)
    
    dist.barrier()
    
    # Test configurations
    configs = [
        (16, 64),    # batch=16, seq=64 -> 1024 tokens
        (32, 64),    # 2048 tokens
        (64, 128),   # 8192 tokens
        (128, 128),  # 16384 tokens
        (256, 128),  # 32768 tokens
    ]
    
    results = []
    
    for batch_size, seq_len in configs:
        num_tokens = batch_size * seq_len
        
        # Distributed FP16
        mean_fp16, std_fp16, tps_fp16 = benchmark_distributed_moe(
            batch_size, seq_len,
            args.hidden_dim, args.intermediate_dim,
            args.top_k, use_quantized=False,
            warmup=args.warmup, iterations=args.iterations
        )
        
        # Distributed INT8
        mean_int8, std_int8, tps_int8 = benchmark_distributed_moe(
            batch_size, seq_len,
            args.hidden_dim, args.intermediate_dim,
            args.top_k, use_quantized=True,
            warmup=args.warmup, iterations=args.iterations
        )
        
        # Single GPU reference (only on rank 0)
        if rank == 0:
            mean_single, std_single, tps_single = benchmark_single_gpu_moe(
                batch_size, seq_len,
                args.hidden_dim, args.intermediate_dim,
                world_size, args.top_k,
                warmup=args.warmup, iterations=args.iterations
            )
        else:
            mean_single, std_single, tps_single = 0.0, 0.0, 0.0
        
        dist.barrier()
        
        results.append({
            'tokens': num_tokens,
            'batch': batch_size,
            'seq': seq_len,
            'dist_fp16_ms': mean_fp16,
            'dist_fp16_std': std_fp16,
            'dist_fp16_tps': tps_fp16,
            'dist_int8_ms': mean_int8,
            'dist_int8_std': std_int8,
            'dist_int8_tps': tps_int8,
            'single_ms': mean_single,
            'single_tps': tps_single,
        })
    
    # Print results
    if rank == 0:
        print("\n" + "="*80)
        print("Results")
        print("="*80)
        print(f"{'Tokens':>8} | {'Dist FP16':>12} | {'Dist INT8':>12} | {'Single GPU':>12} | {'INT8 Speedup':>12}")
        print(f"{'':>8} | {'(ms)':>12} | {'(ms)':>12} | {'(ms)':>12} | {'':>12}")
        print("-"*80)
        
        for r in results:
            int8_speedup = r['dist_fp16_ms'] / r['dist_int8_ms'] if r['dist_int8_ms'] > 0 else 0
            print(f"{r['tokens']:>8} | {r['dist_fp16_ms']:>10.2f}ms | {r['dist_int8_ms']:>10.2f}ms | {r['single_ms']:>10.2f}ms | {int8_speedup:>10.2f}x")
        
        print("\n" + "="*80)
        print("Throughput (tokens/sec)")
        print("="*80)
        print(f"{'Tokens':>8} | {'Dist FP16':>15} | {'Dist INT8':>15} | {'Single GPU':>15}")
        print("-"*80)
        
        for r in results:
            print(f"{r['tokens']:>8} | {r['dist_fp16_tps']:>12,.0f} tps | {r['dist_int8_tps']:>12,.0f} tps | {r['single_tps']:>12,.0f} tps")
        
        print("="*80)


def main():
    parser = argparse.ArgumentParser(description="Distributed MoE Benchmark")
    parser.add_argument("--hidden_dim", type=int, default=2048, help="Hidden dimension")
    parser.add_argument("--intermediate_dim", type=int, default=5504, help="Intermediate dimension")
    parser.add_argument("--top_k", type=int, default=2, help="Top-K experts per token")
    parser.add_argument("--warmup", type=int, default=10, help="Warmup iterations")
    parser.add_argument("--iterations", type=int, default=100, help="Benchmark iterations")
    args = parser.parse_args()
    
    rank, world_size = init_distributed()
    
    try:
        run_benchmark_suite(args)
    except Exception as e:
        if rank == 0:
            print(f"ERROR: {e}")
            import traceback
            traceback.print_exc()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
