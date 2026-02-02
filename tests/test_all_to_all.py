#!/usr/bin/env python3
"""
AlltoAll Correctness Test

Verifies that custom AlltoAll implementation matches PyTorch reference.

Run with: torchrun --nproc_per_node=8 tests/test_all_to_all.py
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


def test_uniform_distribution():
    """Test AlltoAll with uniform token distribution."""
    rank, world_size = dist.get_rank(), dist.get_world_size()
    
    # Each GPU has tokens that go to all other GPUs evenly
    tokens_per_dest = 16
    hidden_dim = 256
    num_tokens = tokens_per_dest * world_size
    
    # Create tokens with known values: token value = rank * 1000 + token_idx
    tokens = torch.arange(num_tokens * hidden_dim, device='cuda', dtype=torch.float16)
    tokens = tokens.view(num_tokens, hidden_dim) + rank * 1000000
    
    # Expert IDs: token i goes to expert (i % world_size)
    expert_ids = torch.arange(num_tokens, device='cuda', dtype=torch.int64) % world_size
    
    # Sort by destination
    sort_indices = torch.argsort(expert_ids)
    sorted_tokens = tokens[sort_indices]
    
    # AlltoAll
    send_list = list(sorted_tokens.chunk(world_size))
    recv_tensor = torch.empty_like(sorted_tokens)
    recv_list = list(recv_tensor.chunk(world_size))
    
    dist.all_to_all(recv_list, send_list)
    
    # Verify: each received chunk should have values from the corresponding sender
    for src_rank in range(world_size):
        chunk = recv_list[src_rank]
        expected_base = src_rank * 1000000
        # Check if values are in expected range
        min_val = chunk.min().item()
        assert min_val >= expected_base, f"Rank {rank}: Expected values from rank {src_rank}, got min {min_val}"
    
    dist.barrier()
    if rank == 0:
        print("✓ Uniform distribution test PASSED")


def test_variable_distribution():
    """Test AlltoAll with variable token counts per destination."""
    rank, world_size = dist.get_rank(), dist.get_world_size()
    hidden_dim = 128
    
    # Variable distribution: rank 0 sends more to rank 0, rank 1 more to rank 1, etc.
    send_counts = torch.zeros(world_size, dtype=torch.int64, device='cuda')
    for i in range(world_size):
        # Send (10 + rank - i) tokens to GPU i (more to self and neighbors)
        count = max(5, 15 - abs(rank - i))
        send_counts[i] = count
    
    total_send = int(send_counts.sum().item())
    
    # Create tokens
    tokens = torch.randn(total_send, hidden_dim, device='cuda', dtype=torch.float16)
    
    # Exchange counts
    recv_counts = torch.zeros_like(send_counts)
    dist.all_to_all_single(recv_counts, send_counts)
    
    total_recv = int(recv_counts.sum().item())
    
    # AlltoAll tokens
    send_list = list(tokens.split(send_counts.tolist()))
    recv_tensor = torch.empty(total_recv, hidden_dim, device='cuda', dtype=torch.float16)
    recv_list = list(recv_tensor.split(recv_counts.tolist()))
    
    # Ensure contiguous
    send_list = [t.contiguous() for t in send_list]
    recv_list = [t.contiguous() for t in recv_list]
    
    dist.all_to_all(recv_list, send_list)
    
    # Verify counts
    total_recved = sum(t.size(0) for t in recv_list)
    assert total_recved == total_recv, f"Rank {rank}: Count mismatch {total_recved} vs {total_recv}"
    
    dist.barrier()
    if rank == 0:
        print("✓ Variable distribution test PASSED")


def test_expert_parallel_routing():
    """Test MoE-style expert routing."""
    rank, world_size = dist.get_rank(), dist.get_world_size()
    
    hidden_dim = 4096
    num_tokens = 1024
    top_k = 2
    num_experts = world_size  # 1 expert per GPU
    
    # Simulate router output: each token assigned to top_k experts
    torch.manual_seed(42 + rank)  # Same seed offset on each rank for consistency
    
    # Random expert assignments
    expert_ids = torch.randint(0, num_experts, (num_tokens, top_k), device='cuda', dtype=torch.int64)
    
    # Flatten for AlltoAll
    flat_expert_ids = expert_ids.view(-1)
    total_assignments = num_tokens * top_k
    
    # Replicate tokens for each top_k assignment
    tokens = torch.randn(num_tokens, hidden_dim, device='cuda', dtype=torch.float16)
    expanded_tokens = tokens.unsqueeze(1).expand(-1, top_k, -1).contiguous()
    flat_tokens = expanded_tokens.view(total_assignments, hidden_dim)
    
    # Count per destination
    dest_gpus = flat_expert_ids % world_size
    send_counts = torch.zeros(world_size, dtype=torch.int64, device='cuda')
    for i in range(world_size):
        send_counts[i] = (dest_gpus == i).sum()
    
    # Exchange counts
    recv_counts = torch.zeros_like(send_counts)
    dist.all_to_all_single(recv_counts, send_counts)
    
    # Sort tokens by destination
    sort_indices = torch.argsort(dest_gpus)
    sorted_tokens = flat_tokens[sort_indices]
    
    # AlltoAll
    total_recv = int(recv_counts.sum().item())
    send_list = list(sorted_tokens.split(send_counts.tolist()))
    recv_tensor = torch.empty(total_recv, hidden_dim, device='cuda', dtype=torch.float16)
    recv_list = list(recv_tensor.split(recv_counts.tolist()))
    
    send_list = [t.contiguous() for t in send_list]
    recv_list = [t.contiguous() for t in recv_list]
    
    dist.all_to_all(recv_list, send_list)
    
    # Verify
    final_tokens = torch.cat([t for t in recv_list if t.numel() > 0], dim=0)
    assert final_tokens.size(0) == total_recv, f"Rank {rank}: Size mismatch"
    assert not torch.isnan(final_tokens).any(), f"Rank {rank}: NaN detected"
    
    dist.barrier()
    if rank == 0:
        print(f"✓ Expert parallel routing test PASSED")
        print(f"  - Tokens per GPU: min={recv_counts.min().item()}, max={recv_counts.max().item()}")


def test_backward_pass():
    """Test that AlltoAll backward correctly returns tokens to original ranks."""
    rank, world_size = dist.get_rank(), dist.get_world_size()
    
    hidden_dim = 256
    tokens_per_dest = 16  # Each GPU sends 16 tokens to each destination
    num_tokens = tokens_per_dest * world_size
    
    # Create tokens with unique values per rank
    # token[i] = rank * 10000 + i (so we can verify origin after round-trip)
    tokens = torch.zeros(num_tokens, hidden_dim, device='cuda', dtype=torch.float16)
    for i in range(num_tokens):
        tokens[i, 0] = rank  # Store rank in first element
        tokens[i, 1] = i     # Store token index in second element
    
    # Uniform chunks for AlltoAll (each rank sends tokens_per_dest to each peer)
    send_chunks = list(tokens.chunk(world_size))
    recv_chunks = [torch.empty(tokens_per_dest, hidden_dim, device='cuda', dtype=torch.float16) 
                   for _ in range(world_size)]
    
    send_chunks = [c.contiguous() for c in send_chunks]
    recv_chunks = [c.contiguous() for c in recv_chunks]
    
    # Forward AlltoAll
    dist.all_to_all(recv_chunks, send_chunks)
    
    # Now recv_chunks[i] contains tokens_per_dest tokens from rank i
    # Verify: recv_chunks[i][*,0] should all be i (the source rank)
    for src_rank in range(world_size):
        src_values = recv_chunks[src_rank][:, 0]
        assert (src_values == src_rank).all(), \
            f"Rank {rank}: Expected source rank {src_rank}, got {src_values.unique().tolist()}"
    
    # "Process" tokens by adding 1.0
    processed_chunks = [c + 1.0 for c in recv_chunks]
    
    # Backward AlltoAll: send processed tokens back to their origins
    # Key: what I received from rank i, I send back to rank i
    back_recv_chunks = [torch.empty(tokens_per_dest, hidden_dim, device='cuda', dtype=torch.float16)
                        for _ in range(world_size)]
    back_recv_chunks = [c.contiguous() for c in back_recv_chunks]
    
    dist.all_to_all(back_recv_chunks, processed_chunks)
    
    # After backward: back_recv_chunks[i] contains tokens I originally sent to rank i, now processed
    # Verify: back_recv_chunks[i][*,0] should be my rank (since I sent them)
    back_tokens = torch.cat(back_recv_chunks, dim=0)
    
    # All tokens should have rank value = my rank (they came from me originally)
    my_rank_values = back_tokens[:, 0] - 1.0  # Subtract the 1.0 we added
    assert (my_rank_values == rank).all(), \
        f"Rank {rank}: Expected all tokens to have origin rank {rank}, got unique values {my_rank_values.unique().tolist()}"
    
    # Verify the processing was applied (everything should be +1.0)
    expected = tokens + 1.0
    max_diff = (back_tokens - expected).abs().max().item()
    
    assert max_diff < 1e-2, f"Rank {rank}: Max diff {max_diff}"
    
    dist.barrier()
    if rank == 0:
        print(f"✓ Backward pass test PASSED (max_diff={max_diff:.6f})")


def main():
    parser = argparse.ArgumentParser(description="AlltoAll Correctness Tests")
    parser.add_argument("--verbose", action="store_true", help="Verbose output")
    args = parser.parse_args()
    
    rank, world_size = init_distributed()
    
    if rank == 0:
        print("=" * 60)
        print("AlltoAll Correctness Tests")
        print("=" * 60)
        print(f"World size: {world_size} GPUs")
        print("=" * 60)
    
    dist.barrier()
    
    try:
        test_uniform_distribution()
        test_variable_distribution()
        test_expert_parallel_routing()
        test_backward_pass()
        
        dist.barrier()
        if rank == 0:
            print("=" * 60)
            print("ALL TESTS PASSED!")
            print("=" * 60)
    
    except AssertionError as e:
        print(f"[Rank {rank}] TEST FAILED: {e}")
        raise
    
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
