#!/usr/bin/env python3
"""
Phase 2 Benchmark: Hybrid Overlap Approach

Uses native CUDA all_to_all (with token routing) + PyTorch stream overlap.
This is simpler and more robust than writing custom async C++ code.

Run: torchrun --nproc_per_node=8 benchmarks/bench_hybrid_overlap.py
"""

import os
import time
import torch
import torch.distributed as dist
import argparse


def init_distributed():
    if not dist.is_initialized():
        dist.init_process_group(backend='nccl')
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    torch.cuda.set_device(local_rank)
    return dist.get_rank(), dist.get_world_size()


def bench_serial(ctx, tokens, expert_ids, num_iters=10):
    """Baseline: Serial AlltoAll + GEMM (no overlap)."""
    hidden_dim = tokens.size(1)
    world_size = ctx.world_size
    
    weights = torch.randn(hidden_dim, hidden_dim, device='cuda', dtype=torch.float16)
    
    # Warmup
    for _ in range(3):
        recv = ctx.all_to_all(tokens, expert_ids)
        out = torch.matmul(recv, weights)
        torch.cuda.synchronize()
    
    # Benchmark
    torch.cuda.synchronize()
    start = time.perf_counter()
    
    for _ in range(num_iters):
        recv = ctx.all_to_all(tokens, expert_ids)
        out = torch.matmul(recv, weights)
        torch.cuda.synchronize()
    
    elapsed = (time.perf_counter() - start) / num_iters * 1000
    return elapsed


def bench_overlap_hybrid(ctx, tokens, expert_ids, num_chunks=4, num_iters=10):
    """
    Hybrid overlap: Use native all_to_all in stream context.
    
    Key insight: Even sync operations can overlap if called from different streams.
    We use PyTorch's stream management to pipeline the native all_to_all.
    """
    hidden_dim = tokens.size(1)
    num_tokens = tokens.size(0)
    world_size = ctx.world_size
    
    weights = torch.randn(hidden_dim, hidden_dim, device='cuda', dtype=torch.float16)
    
    chunk_size = num_tokens // num_chunks
    
    def get_chunk(i):
        start = i * chunk_size
        end = min(start + chunk_size, num_tokens)
        return tokens[start:end].contiguous(), expert_ids[start:end].contiguous()
    
    comm_stream = torch.cuda.Stream()
    compute_stream = torch.cuda.current_stream()
    
    # Warmup
    for _ in range(3):
        for i in range(num_chunks):
            chunk_t, chunk_e = get_chunk(i)
            with torch.cuda.stream(comm_stream):
                recv = ctx.all_to_all(chunk_t, chunk_e)
            comm_stream.synchronize()
            out = torch.matmul(recv, weights)
        torch.cuda.synchronize()
    
    # Benchmark: True pipelined overlap
    torch.cuda.synchronize()
    start = time.perf_counter()
    
    for _ in range(num_iters):
        recv_buffers = [None] * num_chunks
        events = [torch.cuda.Event() for _ in range(num_chunks)]
        
        # Start first communication
        chunk_t, chunk_e = get_chunk(0)
        with torch.cuda.stream(comm_stream):
            recv_buffers[0] = ctx.all_to_all(chunk_t, chunk_e)
            events[0].record(comm_stream)
        
        # Pipeline: overlap comm[i+1] with compute[i]
        for i in range(1, num_chunks):
            # Issue next communication
            chunk_t, chunk_e = get_chunk(i)
            with torch.cuda.stream(comm_stream):
                recv_buffers[i] = ctx.all_to_all(chunk_t, chunk_e)
                events[i].record(comm_stream)
            
            # Wait for previous comm and compute
            compute_stream.wait_event(events[i-1])
            out = torch.matmul(recv_buffers[i-1], weights)
        
        # Compute last chunk
        compute_stream.wait_event(events[-1])
        out = torch.matmul(recv_buffers[-1], weights)
        
        torch.cuda.synchronize()
    
    elapsed = (time.perf_counter() - start) / num_iters * 1000
    return elapsed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tokens', type=int, default=16384)
    parser.add_argument('--hidden', type=int, default=4096)
    parser.add_argument('--chunks', type=int, default=4)
    parser.add_argument('--iters', type=int, default=20)
    args = parser.parse_args()
    
    rank, world_size = init_distributed()
    
    from light_moe.distributed.comm_utils import NativeDistContext
    ctx = NativeDistContext()
    
    tokens = torch.randn(args.tokens, args.hidden, device='cuda', dtype=torch.float16)
    expert_ids = torch.randint(0, world_size, (args.tokens,), device='cuda', dtype=torch.int64)
    
    if rank == 0:
        print(f"\n{'='*60}")
        print("Hybrid Overlap Benchmark (Native AlltoAll + PyTorch Streams)")
        print(f"{'='*60}")
        print(f"Tokens: {args.tokens}, Hidden: {args.hidden}, Chunks: {args.chunks}")
        print(f"World size: {world_size}")
        print(f"{'='*60}\n")
    
    dist.barrier()
    
    # 1. Serial baseline with native all_to_all
    serial_time = bench_serial(ctx, tokens, expert_ids, args.iters)
    
    dist.barrier()
    
    # 2. Hybrid overlap
    overlap_time = bench_overlap_hybrid(ctx, tokens, expert_ids, args.chunks, args.iters)
    
    dist.barrier()
    
    if rank == 0:
        print(f"Results:")
        print(f"  Serial (native all_to_all):   {serial_time:8.2f} ms")
        print(f"  Hybrid overlap ({args.chunks} chunks):   {overlap_time:8.2f} ms")
        print()
        
        speedup = serial_time / overlap_time if overlap_time > 0 else 0
        saved = (serial_time - overlap_time) / serial_time * 100 if serial_time > 0 else 0
        
        print(f"Speedup: {speedup:.2f}x")
        print(f"Time saved: {saved:.1f}%")
        print(f"\n{'='*60}")
    
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
