#!/usr/bin/env python3
"""
PCIe Bandwidth and Latency Benchmark

Critical Phase 1 test: Measures the actual PCIe bandwidth between GPUs
to understand the communication ceiling for the MoE pipeline.

Run with: torchrun --nproc_per_node=8 benchmarks/bench_raw_bandwidth.py
"""

import os
import torch
import torch.distributed as dist
import time
import argparse
from typing import List, Tuple


def init_distributed():
    """Initialize distributed environment."""
    if not dist.is_initialized():
        dist.init_process_group(backend='nccl')
    
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    torch.cuda.set_device(local_rank)
    
    return dist.get_rank(), dist.get_world_size()


def benchmark_alltoall(
    size_bytes: int,
    world_size: int,
    warmup: int = 5,
    iters: int = 20,
    dtype: torch.dtype = torch.float16
) -> Tuple[float, float]:
    """
    Benchmark AlltoAll latency and bandwidth.
    
    Args:
        size_bytes: Total bytes to send per GPU
        world_size: Number of GPUs
        warmup: Warmup iterations
        iters: Benchmark iterations
        dtype: Data type
    
    Returns:
        (latency_ms, bandwidth_gbps)
    """
    elem_size = torch.tensor([], dtype=dtype).element_size()
    num_elements = size_bytes // elem_size
    elements_per_gpu = num_elements // world_size
    
    # Create send buffer
    send_tensor = torch.randn(num_elements, device='cuda', dtype=dtype)
    recv_tensor = torch.empty_like(send_tensor)
    
    # Split into chunks for each GPU
    send_list = list(send_tensor.chunk(world_size))
    recv_list = list(recv_tensor.chunk(world_size))
    
    # Warmup
    for _ in range(warmup):
        dist.all_to_all(recv_list, send_list)
        torch.cuda.synchronize()
    
    # Benchmark
    torch.cuda.synchronize()
    start = time.perf_counter()
    
    for _ in range(iters):
        dist.all_to_all(recv_list, send_list)
    
    torch.cuda.synchronize()
    end = time.perf_counter()
    
    latency_ms = (end - start) / iters * 1000
    
    # Bandwidth calculation:
    # Each GPU sends size_bytes and receives size_bytes
    # Total data moved per GPU = 2 * size_bytes (send + recv)
    # For AlltoAll: each GPU sends to world_size-1 peers
    total_bytes = size_bytes * 2  # bidirectional
    bandwidth_gbps = (total_bytes / 1e9) / (latency_ms / 1000)
    
    return latency_ms, bandwidth_gbps


def benchmark_p2p(
    size_bytes: int,
    src_rank: int,
    dst_rank: int,
    warmup: int = 5,
    iters: int = 20,
    dtype: torch.dtype = torch.float16
) -> Tuple[float, float]:
    """
    Benchmark point-to-point bandwidth between two GPUs.
    """
    rank = dist.get_rank()
    
    elem_size = torch.tensor([], dtype=dtype).element_size()
    num_elements = size_bytes // elem_size
    
    if rank == src_rank:
        tensor = torch.randn(num_elements, device='cuda', dtype=dtype)
    else:
        tensor = torch.empty(num_elements, device='cuda', dtype=dtype)
    
    # Warmup
    for _ in range(warmup):
        if rank == src_rank:
            dist.send(tensor, dst_rank)
        elif rank == dst_rank:
            dist.recv(tensor, src_rank)
        torch.cuda.synchronize()
    
    # Benchmark
    dist.barrier()
    torch.cuda.synchronize()
    start = time.perf_counter()
    
    for _ in range(iters):
        if rank == src_rank:
            dist.send(tensor, dst_rank)
        elif rank == dst_rank:
            dist.recv(tensor, src_rank)
    
    torch.cuda.synchronize()
    end = time.perf_counter()
    
    latency_ms = (end - start) / iters * 1000
    bandwidth_gbps = (size_bytes / 1e9) / (latency_ms / 1000)
    
    return latency_ms, bandwidth_gbps


def main():
    parser = argparse.ArgumentParser(description="PCIe Bandwidth Benchmark")
    parser.add_argument("--min_size_kb", type=int, default=64, help="Minimum size in KB")
    parser.add_argument("--max_size_mb", type=int, default=128, help="Maximum size in MB")
    parser.add_argument("--warmup", type=int, default=10, help="Warmup iterations")
    parser.add_argument("--iters", type=int, default=50, help="Benchmark iterations")
    args = parser.parse_args()
    
    rank, world_size = init_distributed()
    
    if rank == 0:
        print("=" * 80)
        print("PCIe Bandwidth & Latency Benchmark")
        print("=" * 80)
        print(f"World size: {world_size} GPUs")
        print(f"GPU: {torch.cuda.get_device_name()}")
        print(f"Warmup: {args.warmup}, Iterations: {args.iters}")
        print("=" * 80)
    
    dist.barrier()
    
    # Test sizes
    sizes = []
    size = args.min_size_kb * 1024
    while size <= args.max_size_mb * 1024 * 1024:
        sizes.append(size)
        size *= 2
    
    # ========================================
    # AlltoAll Benchmark
    # ========================================
    if rank == 0:
        print("\n### AlltoAll Benchmark ###")
        print(f"{'Size':>12} | {'Latency (ms)':>14} | {'Bandwidth (GB/s)':>16}")
        print("-" * 50)
    
    for size in sizes:
        latency, bandwidth = benchmark_alltoall(
            size, world_size, args.warmup, args.iters
        )
        
        if rank == 0:
            size_str = f"{size/1024:.0f} KB" if size < 1024*1024 else f"{size/1024/1024:.1f} MB"
            print(f"{size_str:>12} | {latency:>14.3f} | {bandwidth:>16.2f}")
    
    dist.barrier()
    
    # ========================================
    # P2P Benchmark (rank 0 -> rank 1)
    # ========================================
    if world_size >= 2:
        if rank == 0:
            print("\n### P2P Benchmark (GPU 0 -> GPU 1) ###")
            print(f"{'Size':>12} | {'Latency (ms)':>14} | {'Bandwidth (GB/s)':>16}")
            print("-" * 50)
        
        for size in sizes:
            latency, bandwidth = benchmark_p2p(
                size, 0, 1, args.warmup, args.iters
            )
            
            if rank == 0:
                size_str = f"{size/1024:.0f} KB" if size < 1024*1024 else f"{size/1024/1024:.1f} MB"
                print(f"{size_str:>12} | {latency:>14.3f} | {bandwidth:>16.2f}")
    
    dist.barrier()
    
    # ========================================
    # Summary
    # ========================================
    if rank == 0:
        print("\n" + "=" * 80)
        print("SUMMARY")
        print("=" * 80)
        
        # Large message bandwidth (best case)
        large_size = args.max_size_mb * 1024 * 1024
        latency, bandwidth = benchmark_alltoall(
            large_size, world_size, args.warmup, args.iters
        )
        
        print(f"Peak AlltoAll Bandwidth: {bandwidth:.2f} GB/s")
        print(f"Peak AlltoAll Latency for {args.max_size_mb} MB: {latency:.2f} ms")
        
        # Estimate for typical MoE workload
        # Assuming: 4096 tokens * 4096 hidden_dim * 2 bytes = 32 MB per GPU
        moe_size = 4096 * 4096 * 2
        latency, bandwidth = benchmark_alltoall(
            moe_size, world_size, args.warmup, args.iters
        )
        print(f"\nTypical MoE (4096 tokens, 4096 dim): {latency:.2f} ms, {bandwidth:.2f} GB/s")
        
        print("=" * 80)
    
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
