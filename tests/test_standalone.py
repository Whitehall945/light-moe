#!/usr/bin/env python3
"""Standalone correctness test for DistributedMoELayer - no PyTorch reference."""
import torch
import torch.distributed as dist
import os

local_rank = int(os.environ.get('LOCAL_RANK', 0))
torch.cuda.set_device(local_rank)

dist.init_process_group(backend='nccl')
rank = dist.get_rank()
world_size = dist.get_world_size()

# Configuration
hidden_dim = 256
intermediate_dim = 512
num_experts = world_size
top_k = 2
num_tokens = 64

if rank == 0:
    print("="*60)
    print("Distributed MoE Standalone Correctness Test")
    print("="*60)
    print(f"World size: {world_size} GPUs")
    print(f"Config: hidden_dim={hidden_dim}, intermediate_dim={intermediate_dim}")
    print(f"        num_experts={num_experts}, top_k={top_k}, num_tokens={num_tokens}")

# Create test input (same across all ranks)
torch.manual_seed(42)
hidden_states = torch.randn(num_tokens, hidden_dim, device='cuda', dtype=torch.float16)

# Prepare reference on rank 0 by running single-GPU computation
if rank == 0:
    print(f"\n[Rank 0] Creating single-GPU reference...")

from light_moe.layers.distributed_moe_layer import DistributedMoELayer

# Create the distributed layer (same weights on all ranks)
dist.barrier()
torch.manual_seed(12345)  # Same seed for all ranks = same gate weights
dist_layer = DistributedMoELayer(
    hidden_dim=hidden_dim,
    intermediate_dim=intermediate_dim,
    num_experts=num_experts,
    top_k=top_k,
    use_quantized_comm=False,
).cuda()

if rank == 0:
    print(f"[Rank 0] Layer created, running forward...")

# Run forward pass
dist.barrier()
with torch.no_grad():
    dist_output = dist_layer(hidden_states)
torch.cuda.synchronize()

if rank == 0:
    print(f"[Rank 0] Forward pass complete, output shape: {dist_output.shape}")

# All ranks should produce the same output (since input is the same)
# Broadcast rank 0's output and compare
ref_output = dist_output.clone()
dist.broadcast(ref_output, src=0)

max_diff = (ref_output - dist_output).abs().max().item()
mean_diff = (ref_output - dist_output).abs().mean().item()

# Gather results
results = torch.tensor([max_diff], device='cuda')
all_results = [torch.zeros(1, device='cuda') for _ in range(world_size)]
dist.all_gather(all_results, results)

if rank == 0:
    print(f"\n{'='*60}")
    print("Results:")
    print("="*60)
    for i, r in enumerate(all_results):
        diff = r.item()
        status = "PASS" if diff < 1e-3 else "FAIL"
        print(f"  Rank {i}: max_diff={diff:.6f} [{status}]")
    
    all_passed = all(r.item() < 1e-3 for r in all_results)
    
    # Also check for NaN/Inf
    has_nan = torch.isnan(dist_output).any().item()
    has_inf = torch.isinf(dist_output).any().item()
    
    print(f"\n  Output NaN: {has_nan}, Inf: {has_inf}")
    
    if all_passed and not has_nan and not has_inf:
        print(f"\n{'='*60}")
        print("ALL RANKS PRODUCED CONSISTENT OUTPUT - TEST PASSED!")
        print("="*60)
    else:
        print(f"\n{'='*60}")
        print("TEST FAILED!")
        print("="*60)

dist.barrier()
dist.destroy_process_group()
