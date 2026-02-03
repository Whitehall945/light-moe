#!/usr/bin/env python3
"""
Performance Profiling: Identify bottlenecks in DistributedMoELayer

Uses torch.profiler to compare kernel-level timing between:
1. PyTorch Reference (DistributedMoELayerPyTorch)
2. Our Implementation (DistributedMoELayer)

Run: torchrun --nproc_per_node=8 tests/profile_moe_kernels.py
"""

import os
import torch
import torch.distributed as dist
from torch.profiler import profile, record_function, ProfilerActivity


def init_distributed():
    if not dist.is_initialized():
        dist.init_process_group(backend='nccl')
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    torch.cuda.set_device(local_rank)
    return dist.get_rank(), dist.get_world_size()


def profile_layer(layer, x, name, num_warmup=3, num_iters=5):
    """Profile a layer's forward pass."""
    # Warmup
    for _ in range(num_warmup):
        with torch.no_grad():
            _ = layer(x)
        torch.cuda.synchronize()
    
    # Profile
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=True,
        with_stack=True,
    ) as prof:
        for _ in range(num_iters):
            with record_function(f"{name}_forward"):
                with torch.no_grad():
                    _ = layer(x)
            torch.cuda.synchronize()
    
    return prof


def main():
    rank, world_size = init_distributed()
    
    # Configuration
    batch_size = 64
    seq_len = 64
    hidden_dim = 2048
    intermediate_dim = 5504
    num_experts = world_size
    top_k = 2
    
    if rank == 0:
        print("\n" + "=" * 70)
        print("MoE Layer Performance Profiling")
        print("=" * 70)
        print(f"Config: batch={batch_size}, seq={seq_len}, hidden={hidden_dim}")
        print(f"        intermediate={intermediate_dim}, experts={num_experts}, top_k={top_k}")
        print("=" * 70 + "\n")
    
    dist.barrier()
    
    # Create input
    x = torch.randn(batch_size, seq_len, hidden_dim, device='cuda', dtype=torch.float16)
    
    # ========================================
    # Profile PyTorch Reference
    # ========================================
    if rank == 0:
        print("[1/2] Profiling PyTorch Reference...")
    
    from light_moe.layers.distributed_moe_layer import DistributedMoELayerPyTorch
    pytorch_layer = DistributedMoELayerPyTorch(
        hidden_dim, intermediate_dim, num_experts, top_k
    ).cuda()
    
    pytorch_prof = profile_layer(pytorch_layer, x, "PyTorch")
    
    if rank == 0:
        print("\n>>> PyTorch Reference - Top 20 CUDA kernels:")
        print(pytorch_prof.key_averages().table(
            sort_by="cuda_time_total", row_limit=20
        ))
    
    del pytorch_layer
    torch.cuda.empty_cache()
    dist.barrier()
    
    # ========================================
    # Profile Our Implementation
    # ========================================
    if rank == 0:
        print("\n" + "=" * 70)
        print("[2/2] Profiling Our DistributedMoELayer...")
    
    from light_moe.layers.distributed_moe_layer import DistributedMoELayer
    our_layer = DistributedMoELayer(
        hidden_dim, intermediate_dim, num_experts, top_k,
        use_quantized_comm=False
    ).cuda()
    
    our_prof = profile_layer(our_layer, x, "LightMoE")
    
    if rank == 0:
        print("\n>>> Our DistributedMoELayer - Top 20 CUDA kernels:")
        print(our_prof.key_averages().table(
            sort_by="cuda_time_total", row_limit=20
        ))
        
        # Export trace for detailed analysis
        our_prof.export_chrome_trace("/tmp/lightmoe_trace.json")
        print("\nTrace exported to /tmp/lightmoe_trace.json")
        print("=" * 70 + "\n")
    
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
