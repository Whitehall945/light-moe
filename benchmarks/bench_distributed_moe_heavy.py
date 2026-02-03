#!/usr/bin/env python3
"""
Comprehensive overlap benchmark comparing ALL configurations:
- PyTorch Distributed (baseline)
- FP16 Serial
- FP16 Overlap
- INT8 Serial
- INT8 Overlap

Tests across multiple scenarios with different compute/comm ratios.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3,4,5,6,7"

import torch
import torch.distributed as dist

def init_distributed():
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    torch.cuda.set_device(rank)
    return rank, world_size

def benchmark_fn(fn, warmup=5, iters=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    
    times = []
    for _ in range(iters):
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    
    return sum(times) / len(times), (max(times) - min(times)) / 2


def test_all_configs(name, batch, seq, hidden_dim, intermediate_dim, iters=20):
    """Test all configurations for a given scenario."""
    from light_moe.layers.distributed_moe_layer import (
        DistributedMoELayer, DistributedMoELayerPyTorch
    )
    
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    num_experts = world_size
    top_k = 2
    
    x = torch.randn(batch, seq, hidden_dim, device='cuda', dtype=torch.float16)
    
    results = {}
    
    # 1. PyTorch Distributed (baseline)
    try:
        pytorch_layer = DistributedMoELayerPyTorch(
            hidden_dim=hidden_dim,
            intermediate_dim=intermediate_dim,
            num_experts=num_experts,
            top_k=top_k,
        ).cuda()
        pytorch_time, _ = benchmark_fn(lambda: pytorch_layer(x), warmup=5, iters=iters)
        results['PyTorch'] = pytorch_time
    except Exception as e:
        results['PyTorch'] = None
    
    # 2. FP16 Serial
    fp16_layer = DistributedMoELayer(
        hidden_dim=hidden_dim,
        intermediate_dim=intermediate_dim,
        num_experts=num_experts,
        top_k=top_k,
        use_quantized_comm=False,
    ).cuda()
    fp16_serial_time, _ = benchmark_fn(lambda: fp16_layer(x), warmup=5, iters=iters)
    results['FP16 Serial'] = fp16_serial_time
    
    # 3. FP16 Overlap
    fp16_overlap_time, _ = benchmark_fn(
        lambda: fp16_layer.forward_overlap(x, num_chunks=2), 
        warmup=5, iters=iters
    )
    results['FP16 Overlap'] = fp16_overlap_time
    
    # 4. INT8 Serial
    int8_layer = DistributedMoELayer(
        hidden_dim=hidden_dim,
        intermediate_dim=intermediate_dim,
        num_experts=num_experts,
        top_k=top_k,
        use_quantized_comm=True,
    ).cuda()
    int8_serial_time, _ = benchmark_fn(lambda: int8_layer(x), warmup=5, iters=iters)
    results['INT8 Serial'] = int8_serial_time
    
    # 5. INT8 Overlap
    int8_overlap_time, _ = benchmark_fn(
        lambda: int8_layer.forward_overlap(x, num_chunks=2),
        warmup=5, iters=iters
    )
    results['INT8 Overlap'] = int8_overlap_time
    
    # Print results
    if rank == 0:
        pytorch_base = results.get('PyTorch', results['FP16 Serial'])
        
        print(f"\n{name}")
        print("-" * 95)
        print(f"{'Config':<20} | {'Latency':>10} | {'vs PyTorch':>12} | {'vs FP16 Serial':>14} | {'Status':>8}")
        print("-" * 95)
        
        for cfg, time in results.items():
            if time is None:
                print(f"{cfg:<20} | {'N/A':>10} | {'N/A':>12} | {'N/A':>14} | {'N/A':>8}")
                continue
                
            vs_pytorch = pytorch_base / time if pytorch_base else 1.0
            vs_fp16_serial = results['FP16 Serial'] / time
            
            status = "✓" if vs_pytorch >= 1.0 else "→"
            print(f"{cfg:<20} | {time:>8.2f}ms | {vs_pytorch:>11.2f}x | {vs_fp16_serial:>13.2f}x | {status:>8}")
    
    return results


def main():
    rank, world_size = init_distributed()
    
    if rank == 0:
        print("=" * 95)
        print("Comprehensive Distributed MoE Overlap Benchmark")
        print("Comparing: PyTorch | FP16 Serial | FP16 Overlap | INT8 Serial | INT8 Overlap")
        print("=" * 95)
    
    dist.barrier()
    
    # Scenario 1: Original config (comm-heavy)
    test_all_configs(
        "Scenario 1: Original (4096 tokens, inter=5504) - Comm Heavy",
        batch=64, seq=64, hidden_dim=2048, intermediate_dim=5504
    )
    
    # Scenario 2: Compute-heavy (2x intermediate)
    test_all_configs(
        "Scenario 2: Compute-Heavy 2x (inter=11008)",
        batch=64, seq=64, hidden_dim=2048, intermediate_dim=11008
    )
    
    # Scenario 3: Compute-heavy (4x intermediate)
    test_all_configs(
        "Scenario 3: Compute-Heavy 4x (inter=22016)",
        batch=64, seq=64, hidden_dim=2048, intermediate_dim=22016
    )
    
    # Scenario 4: Mixtral-like
    test_all_configs(
        "Scenario 4: Mixtral-like (hidden=4096, inter=14336)",
        batch=32, seq=64, hidden_dim=4096, intermediate_dim=14336
    )
    
    if rank == 0:
        print("\n" + "=" * 95)
        print("Summary:")
        print("  • vs PyTorch: Should be >= 1.0x for custom implementation to be competitive")
        print("  • vs FP16 Serial: Shows benefit of Overlap or INT8 quantization")
        print("  • INT8 reduces communication by ~50% (FP16 -> INT8)")
        print("  • Overlap hides communication behind computation (effective when compute >= comm)")
        print("=" * 95)
    
    dist.destroy_process_group()

if __name__ == "__main__":
    main()
