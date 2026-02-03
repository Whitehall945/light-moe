#!/usr/bin/env python3
"""
Native CUDA AlltoAll Test

Tests the hand-written CUDA operators for distributed MoE.

Run with: torchrun --nproc_per_node=8 tests/test_native_all_to_all.py
"""

import os
import torch
import torch.distributed as dist
import argparse


def init_distributed():
    """Initialize distributed environment."""
    if not dist.is_initialized():
        dist.init_process_group(backend='nccl')
    
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    torch.cuda.set_device(local_rank)
    
    return dist.get_rank(), dist.get_world_size()


def test_native_all_to_all():
    """Test native CUDA AlltoAll implementation."""
    from light_moe.distributed.comm_utils import NativeDistContext
    
    rank, world_size = dist.get_rank(), dist.get_world_size()
    
    # Initialize native context
    ctx = NativeDistContext()
    
    # Test parameters
    num_tokens = 128
    hidden_dim = 256
    
    # Create test data: tokens with identifiable values
    tokens = torch.randn(num_tokens, hidden_dim, device='cuda', dtype=torch.float16)
    # Mark tokens with rank info
    tokens[:, 0] = rank * 1000 + torch.arange(num_tokens, device='cuda', dtype=torch.float16)
    
    # Expert IDs: uniform distribution across all GPUs
    expert_ids = torch.arange(num_tokens, device='cuda', dtype=torch.int64) % world_size
    
    # Run native AlltoAll
    recv_tokens = ctx.all_to_all(tokens, expert_ids)
    
    # Verify output shape
    expected_recv_count = num_tokens  # Uniform distribution, same in/out
    assert recv_tokens.shape[0] == expected_recv_count, \
        f"Rank {rank}: Expected {expected_recv_count} tokens, got {recv_tokens.shape[0]}"
    assert recv_tokens.shape[1] == hidden_dim, \
        f"Rank {rank}: Expected hidden_dim={hidden_dim}, got {recv_tokens.shape[1]}"
    
    # Verify we received tokens from all ranks
    # Check first column which contains rank info
    recv_ranks = (recv_tokens[:, 0] / 1000).floor().int()
    unique_ranks = torch.unique(recv_ranks)
    assert len(unique_ranks) == world_size, \
        f"Rank {rank}: Expected tokens from {world_size} ranks, got {len(unique_ranks)}"
    
    dist.barrier()
    if rank == 0:
        print("✓ Native AlltoAll basic test PASSED")
    
    return ctx


def test_variable_distribution():
    """Test with variable token distribution."""
    from light_moe.distributed.comm_utils import NativeDistContext
    
    rank, world_size = dist.get_rank(), dist.get_world_size()
    ctx = NativeDistContext()
    
    # Create uneven distribution
    num_tokens = 100 + rank * 10  # Each rank has different count
    hidden_dim = 128
    
    tokens = torch.randn(num_tokens, hidden_dim, device='cuda', dtype=torch.float16)
    
    # Variable expert distribution
    expert_ids = torch.randint(0, world_size, (num_tokens,), device='cuda', dtype=torch.int64)
    
    # Get expected counts
    send_counts, recv_counts = ctx.get_counts(expert_ids)
    
    # Verify counts are reasonable
    assert send_counts.sum().item() == num_tokens, \
        f"Rank {rank}: Send counts don't sum to num_tokens"
    
    # Run AlltoAll
    recv_tokens = ctx.all_to_all(tokens, expert_ids)
    
    # Verify received count matches expectation
    expected_recv = recv_counts.sum().item()
    assert recv_tokens.shape[0] == expected_recv, \
        f"Rank {rank}: Expected {expected_recv} recv tokens, got {recv_tokens.shape[0]}"
    
    dist.barrier()
    if rank == 0:
        print("✓ Variable distribution test PASSED")


def test_compare_with_pytorch():
    """Compare native implementation with PyTorch reference."""
    from light_moe.distributed.comm_utils import (
        NativeDistContext, all_to_all_tokens, init_expert_parallel_group
    )
    
    rank, world_size = dist.get_rank(), dist.get_world_size()
    
    # Initialize expert parallel group for PyTorch reference
    init_expert_parallel_group()
    
    # Use same random seed for reproducibility
    torch.manual_seed(42 + rank)
    
    num_tokens = 64
    hidden_dim = 128
    
    tokens = torch.randn(num_tokens, hidden_dim, device='cuda', dtype=torch.float16)
    expert_ids = torch.arange(num_tokens, device='cuda', dtype=torch.int64) % world_size
    
    # PyTorch reference
    recv_pytorch, _, _ = all_to_all_tokens(tokens, expert_ids)
    
    # Native implementation
    ctx = NativeDistContext()
    recv_native = ctx.all_to_all(tokens.clone(), expert_ids.clone())
    
    # Both should have same shape
    assert recv_pytorch.shape == recv_native.shape, \
        f"Rank {rank}: Shape mismatch: PyTorch={recv_pytorch.shape}, Native={recv_native.shape}"
    
    dist.barrier()
    if rank == 0:
        print("✓ PyTorch comparison test PASSED")
        print(f"  PyTorch output: {recv_pytorch.shape}")
        print(f"  Native output: {recv_native.shape}")


def test_large_scale():
    """Test with larger token counts."""
    from light_moe.distributed.comm_utils import NativeDistContext
    
    rank, world_size = dist.get_rank(), dist.get_world_size()
    ctx = NativeDistContext()
    
    # Large scale test
    num_tokens = 4096  # 4K tokens per GPU
    hidden_dim = 4096  # Typical transformer hidden dim
    
    tokens = torch.randn(num_tokens, hidden_dim, device='cuda', dtype=torch.float16)
    expert_ids = torch.randint(0, world_size, (num_tokens,), device='cuda', dtype=torch.int64)
    
    # Warmup
    for _ in range(3):
        recv = ctx.all_to_all(tokens, expert_ids)
        torch.cuda.synchronize()
    
    # Timing
    import time
    torch.cuda.synchronize()
    start = time.perf_counter()
    
    iterations = 10
    for _ in range(iterations):
        recv = ctx.all_to_all(tokens, expert_ids)
        torch.cuda.synchronize()
    
    elapsed = (time.perf_counter() - start) / iterations * 1000  # ms
    
    # Calculate bandwidth
    bytes_per_token = hidden_dim * 2  # float16
    total_bytes = num_tokens * bytes_per_token * 2  # send + recv
    bandwidth_gbps = (total_bytes / elapsed / 1e6)  # GB/s
    
    dist.barrier()
    if rank == 0:
        print(f"✓ Large scale test PASSED")
        print(f"  Tokens: {num_tokens}, Hidden: {hidden_dim}")
        print(f"  Time: {elapsed:.2f} ms/iter")
        print(f"  Estimated bandwidth: {bandwidth_gbps:.2f} GB/s")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--skip-large', action='store_true', help='Skip large scale test')
    args = parser.parse_args()
    
    rank, world_size = init_distributed()
    
    if rank == 0:
        print(f"Testing Native CUDA AlltoAll with {world_size} GPUs")
        print("=" * 50)
    
    # Run tests
    test_native_all_to_all()
    test_variable_distribution()
    test_compare_with_pytorch()
    
    if not args.skip_large:
        test_large_scale()
    
    dist.barrier()
    if rank == 0:
        print("=" * 50)
        print("All tests PASSED! ✓")


if __name__ == '__main__':
    main()
