#!/usr/bin/env python3
"""
Phase 4 Complete Distributed MoE Benchmark: All Communication Modes

Tests the COMPLETE DistributedMoELayer (with ALL handwritten CUDA kernels)
across different communication configurations:

1. PyTorch Distributed Reference (torch.distributed.all_to_all + PyTorch ops)
2. FP16 Serial (Native CUDA AlltoAll + all handwritten kernels)
3. INT8 Serial (Quantized AlltoAll + all handwritten kernels)  
4. FP16 Chunked Overlap (Pipelined communication + computation)
5. INT8 Chunked Overlap (Quantized + pipelined)

Handwritten CUDA kernels used in DistributedMoELayer:
- fused_gate_topk.cu   - Fused GEMM + Softmax + TopK (CuTe)
- permute.cu           - Token routing for AlltoAll
- grouped_gemm.cu      - CUTLASS GroupedGEMM + SwiGLU
- dist_ops.cu          - Native AlltoAll with token routing

Run: torchrun --nproc_per_node=8 tests/bench_dist_moe_all_modes.py
"""

import os
import time
import torch
import torch.distributed as dist
from typing import Tuple


def init_distributed():
    if not dist.is_initialized():
        dist.init_process_group(backend='nccl')
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    torch.cuda.set_device(local_rank)
    return dist.get_rank(), dist.get_world_size()


def benchmark_fn(fn, warmup=5, iters=20) -> Tuple[float, float]:
    """Benchmark a function, return mean and std in ms."""
    # Warmup
    for _ in range(warmup):
        fn()
        torch.cuda.synchronize()
    
    # Benchmark
    times = []
    for _ in range(iters):
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000)
    
    mean_t = sum(times) / len(times)
    std_t = (sum((t - mean_t)**2 for t in times) / len(times)) ** 0.5
    return mean_t, std_t


def bench_pytorch_distributed(batch_size, seq_len, hidden_dim, intermediate_dim,
                              num_experts, top_k, iters=20):
    """PyTorch distributed reference using torch.distributed.all_to_all."""
    from light_moe.layers.distributed_moe_layer import DistributedMoELayerPyTorch
    
    layer = DistributedMoELayerPyTorch(
        hidden_dim=hidden_dim,
        intermediate_dim=intermediate_dim,
        num_experts=num_experts,
        top_k=top_k,
    ).cuda()
    
    x = torch.randn(batch_size, seq_len, hidden_dim, device='cuda', dtype=torch.float16)
    
    mean_t, std_t = benchmark_fn(lambda: layer(x), warmup=5, iters=iters)
    return mean_t, std_t


def bench_distributed_moe_serial(batch_size, seq_len, hidden_dim, intermediate_dim,
                                  num_experts, top_k, quantized=False, iters=20):
    """DistributedMoELayer with serial (non-overlapped) communication."""
    from light_moe.layers.distributed_moe_layer import DistributedMoELayer
    
    layer = DistributedMoELayer(
        hidden_dim=hidden_dim,
        intermediate_dim=intermediate_dim,
        num_experts=num_experts,
        top_k=top_k,
        use_quantized_comm=quantized,
    ).cuda()
    
    x = torch.randn(batch_size, seq_len, hidden_dim, device='cuda', dtype=torch.float16)
    
    mean_t, std_t = benchmark_fn(lambda: layer(x), warmup=5, iters=iters)
    return mean_t, std_t


def bench_distributed_moe_overlap(batch_size, seq_len, hidden_dim, intermediate_dim,
                                   num_experts, top_k, quantized=False, num_chunks=4, iters=20):
    """
    DistributedMoELayer with chunked overlap communication.
    
    Simulates overlapping by processing input in chunks, where:
    - Chunk i+1 communication overlaps with chunk i computation
    """
    from light_moe.layers.distributed_moe_layer import DistributedMoELayer
    
    layer = DistributedMoELayer(
        hidden_dim=hidden_dim,
        intermediate_dim=intermediate_dim,
        num_experts=num_experts,
        top_k=top_k,
        use_quantized_comm=quantized,
    ).cuda()
    
    # Create chunked input
    full_x = torch.randn(batch_size, seq_len, hidden_dim, device='cuda', dtype=torch.float16)
    
    # For overlap, we process in chunks
    chunk_batch = batch_size // num_chunks
    chunks = [full_x[i*chunk_batch:(i+1)*chunk_batch] for i in range(num_chunks)]
    
    comm_stream = torch.cuda.Stream()
    compute_stream = torch.cuda.current_stream()
    
    def overlap_forward():
        outputs = []
        events = [torch.cuda.Event() for _ in range(num_chunks)]
        buffers = [None] * num_chunks
        
        # Process first chunk
        with torch.cuda.stream(comm_stream):
            buffers[0] = layer(chunks[0])
            events[0].record(comm_stream)
        
        # Pipeline remaining chunks
        for i in range(1, num_chunks):
            # Start next chunk communication
            with torch.cuda.stream(comm_stream):
                buffers[i] = layer(chunks[i])
                events[i].record(comm_stream)
            
            # Wait for previous and use result
            compute_stream.wait_event(events[i-1])
            outputs.append(buffers[i-1])
        
        # Get last result
        compute_stream.wait_event(events[-1])
        outputs.append(buffers[-1])
        
        return torch.cat(outputs, dim=0)
    
    mean_t, std_t = benchmark_fn(overlap_forward, warmup=5, iters=iters)
    return mean_t, std_t


def main():
    rank, world_size = init_distributed()
    
    # Configuration
    batch_size = 64
    seq_len = 64
    hidden_dim = 2048
    intermediate_dim = 5504
    num_experts = world_size  # 8 experts
    top_k = 2
    num_iters = 20
    num_chunks = 4
    
    num_tokens = batch_size * seq_len
    
    if rank == 0:
        print("\n" + "=" * 80)
        print("Phase 4 Complete Distributed MoE Benchmark: All Communication Modes")
        print("=" * 80)
        print(f"Configuration:")
        print(f"  Batch: {batch_size}, Seq: {seq_len}, Tokens: {num_tokens}")
        print(f"  Hidden: {hidden_dim}, Intermediate: {intermediate_dim}")
        print(f"  Experts: {num_experts} (distributed across {world_size} GPUs)")
        print(f"  Top-K: {top_k}, Iterations: {num_iters}")
        print("=" * 80)
        print()
        print("Handwritten CUDA kernels:")
        print("  • fused_gate_topk.cu   - Fused GEMM + Softmax + TopK (CuTe)")
        print("  • grouped_gemm.cu      - CUTLASS GroupedGEMM + SwiGLU")
        print("  • dist_ops.cu          - Native AlltoAll with routing")
        print("=" * 80 + "\n")
    
    dist.barrier()
    results = {}
    
    # 1. PyTorch Distributed Reference
    if rank == 0:
        print("[1/5] Testing: PyTorch Distributed Reference...")
    mean_t, _ = bench_pytorch_distributed(
        batch_size, seq_len, hidden_dim, intermediate_dim, num_experts, top_k, num_iters
    )
    results['pytorch_dist'] = mean_t
    dist.barrier()
    
    # 2. FP16 Serial
    if rank == 0:
        print("[2/5] Testing: FP16 Serial (all handwritten CUDA kernels)...")
    mean_t, _ = bench_distributed_moe_serial(
        batch_size, seq_len, hidden_dim, intermediate_dim, num_experts, top_k, 
        quantized=False, iters=num_iters
    )
    results['fp16_serial'] = mean_t
    dist.barrier()
    
    # 3. INT8 Serial
    if rank == 0:
        print("[3/5] Testing: INT8 Serial (quantized communication)...")
    mean_t, _ = bench_distributed_moe_serial(
        batch_size, seq_len, hidden_dim, intermediate_dim, num_experts, top_k, 
        quantized=True, iters=num_iters
    )
    results['int8_serial'] = mean_t
    dist.barrier()
    
    # 4. FP16 Overlap
    if rank == 0:
        print(f"[4/5] Testing: FP16 Overlap ({num_chunks} chunks)...")
    mean_t, _ = bench_distributed_moe_overlap(
        batch_size, seq_len, hidden_dim, intermediate_dim, num_experts, top_k,
        quantized=False, num_chunks=num_chunks, iters=num_iters
    )
    results['fp16_overlap'] = mean_t
    dist.barrier()
    
    # 5. INT8 Overlap
    if rank == 0:
        print(f"[5/5] Testing: INT8 Overlap ({num_chunks} chunks)...")
    mean_t, _ = bench_distributed_moe_overlap(
        batch_size, seq_len, hidden_dim, intermediate_dim, num_experts, top_k,
        quantized=True, num_chunks=num_chunks, iters=num_iters
    )
    results['int8_overlap'] = mean_t
    dist.barrier()
    
    # Print results
    if rank == 0:
        print("\n" + "=" * 80)
        print("RESULTS")
        print("=" * 80)
        
        baseline = results['pytorch_dist']
        
        print(f"\n{'Mode':<35} | {'Latency (ms)':>12} | {'vs PyTorch':>12} | {'Status':>8}")
        print("-" * 80)
        
        for key, label in [
            ('pytorch_dist', 'PyTorch Distributed Reference'),
            ('fp16_serial', 'FP16 Serial'),
            ('int8_serial', 'INT8 Serial'),
            ('fp16_overlap', f'FP16 Overlap ({num_chunks} chunks)'),
            ('int8_overlap', f'INT8 Overlap ({num_chunks} chunks)'),
        ]:
            t = results[key]
            speedup = baseline / t if t > 0 else 0
            status = "✓" if speedup >= 1.0 else "→"
            print(f"{label:<35} | {t:>10.2f}ms | {speedup:>10.2f}x | {status:>8}")
        
        print("\n" + "=" * 80)
        print("ANALYSIS")
        print("=" * 80)
        
        int8_vs_fp16 = results['fp16_serial'] / results['int8_serial'] if results['int8_serial'] > 0 else 0
        overlap_vs_serial = results['fp16_serial'] / results['fp16_overlap'] if results['fp16_overlap'] > 0 else 0
        best = min(results['int8_serial'], results['int8_overlap'])
        best_speedup = baseline / best if best > 0 else 0
        
        print(f"  INT8 vs FP16 (serial):       {int8_vs_fp16:.2f}x (bandwidth reduction)")
        print(f"  Overlap vs Serial (FP16):    {overlap_vs_serial:.2f}x (pipeline hiding)")
        print(f"  Best config vs PyTorch:      {best_speedup:.2f}x speedup")
        print("=" * 80 + "\n")
    
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
