#!/usr/bin/env python3
"""
Benchmark script comparing Packed vs Non-Packed Gate+Up weights.

Packed Weights Key Insight:
- Pack Wgate and Wup into single tensor: [experts, 2*N, K]
- Single GEMM reads X ONLY ONCE (instead of twice)
- This is the industry-standard approach (vLLM, Megatron-LM, TensorRT-LLM)
"""

import torch
import time
import argparse

def run_benchmark():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch_sizes', type=str, default='256,512,1024,2048,4096,8192')
    parser.add_argument('--hidden_dim', type=int, default=4096)
    parser.add_argument('--intermediate_dim', type=int, default=11008)
    parser.add_argument('--num_experts', type=int, default=8)
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--iters', type=int, default=15)
    args = parser.parse_args()
    
    batch_sizes = [int(x) for x in args.batch_sizes.split(',')]
    device = 'cuda'
    dtype = torch.float16
    
    from light_moe.ops.grouped_gemm import (
        grouped_gemm, grouped_gemm_swiglu, grouped_gemm_swiglu_packed,
        grouped_gemm_torch, grouped_gemm_swiglu_torch, pack_gate_up_weights
    )
    
    print("=" * 80)
    print("Packed vs Non-Packed Gate+Up Weights Benchmark")
    print("=" * 80)
    print(f"Config: hidden={args.hidden_dim}, intermediate={args.intermediate_dim}, experts={args.num_experts}")
    print(f"Warmup: {args.warmup}, Iterations: {args.iters}")
    print("=" * 80)
    
    # Test 1: Grouped GEMM only
    print(f"\n{'='*80}")
    print("Grouped GEMM (Single Projection)")
    print(f"{'='*80}")
    print(f"{'Batch':>8} | {'PyTorch (ms)':>12} | {'CUDA (ms)':>12} | {'Speedup':>8}")
    print("-" * 50)
    
    for num_tokens in batch_sizes:
        input_tensor = torch.randn(num_tokens, args.hidden_dim, device=device, dtype=dtype)
        weights = torch.randn(args.num_experts, args.intermediate_dim, args.hidden_dim, device=device, dtype=dtype) * 0.01
        
        tokens_per_expert = num_tokens // args.num_experts
        expert_offsets = torch.tensor([i * tokens_per_expert for i in range(args.num_experts + 1)],
                                       device=device, dtype=torch.int32)
        expert_offsets[-1] = num_tokens
        
        # Warmup
        for _ in range(args.warmup):
            _ = grouped_gemm(input_tensor, weights, expert_offsets)
            _ = grouped_gemm_torch(input_tensor, weights, expert_offsets)
        torch.cuda.synchronize()
        
        # Benchmark
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(args.iters):
            _ = grouped_gemm_torch(input_tensor, weights, expert_offsets)
        torch.cuda.synchronize()
        pytorch_time = (time.perf_counter() - start) / args.iters * 1000
        
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(args.iters):
            _ = grouped_gemm(input_tensor, weights, expert_offsets)
        torch.cuda.synchronize()
        cuda_time = (time.perf_counter() - start) / args.iters * 1000
        
        speedup = pytorch_time / cuda_time
        status = "✓" if speedup >= 1.0 else "✗"
        print(f"{num_tokens:>8} | {pytorch_time:>12.2f} | {cuda_time:>12.2f} | {speedup:>7.2f}x {status}")
    
    # Test 2: Full SwiGLU FFN - PACKED vs NON-PACKED
    print(f"\n{'='*80}")
    print("Full SwiGLU FFN: PACKED vs NON-PACKED (Key Comparison)")
    print(f"{'='*80}")
    print(f"{'Batch':>8} | {'PyTorch':>10} | {'Non-Packed':>12} | {'PACKED':>12} | {'Speedup vs Torch':>18}")
    print("-" * 80)
    
    for num_tokens in batch_sizes:
        input_tensor = torch.randn(num_tokens, args.hidden_dim, device=device, dtype=dtype)
        gate_w = torch.randn(args.num_experts, args.intermediate_dim, args.hidden_dim, device=device, dtype=dtype) * 0.01
        up_w = torch.randn(args.num_experts, args.intermediate_dim, args.hidden_dim, device=device, dtype=dtype) * 0.01
        down_w = torch.randn(args.num_experts, args.hidden_dim, args.intermediate_dim, device=device, dtype=dtype) * 0.01
        
        # Pack weights
        gate_up_packed = pack_gate_up_weights(gate_w, up_w)
        
        tokens_per_expert = num_tokens // args.num_experts
        expert_offsets = torch.tensor([i * tokens_per_expert for i in range(args.num_experts + 1)],
                                       device=device, dtype=torch.int32)
        expert_offsets[-1] = num_tokens
        
        # Warmup
        for _ in range(args.warmup):
            _ = grouped_gemm_swiglu_torch(input_tensor, gate_w, up_w, down_w, expert_offsets)
            _ = grouped_gemm_swiglu(input_tensor, gate_w, up_w, down_w, expert_offsets)
            _ = grouped_gemm_swiglu_packed(input_tensor, gate_up_packed, down_w, expert_offsets)
        torch.cuda.synchronize()
        
        # Benchmark PyTorch
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(args.iters):
            _ = grouped_gemm_swiglu_torch(input_tensor, gate_w, up_w, down_w, expert_offsets)
        torch.cuda.synchronize()
        pytorch_time = (time.perf_counter() - start) / args.iters * 1000
        
        # Benchmark Non-Packed CUDA
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(args.iters):
            _ = grouped_gemm_swiglu(input_tensor, gate_w, up_w, down_w, expert_offsets)
        torch.cuda.synchronize()
        nonpacked_time = (time.perf_counter() - start) / args.iters * 1000
        
        # Benchmark PACKED CUDA
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(args.iters):
            _ = grouped_gemm_swiglu_packed(input_tensor, gate_up_packed, down_w, expert_offsets)
        torch.cuda.synchronize()
        packed_time = (time.perf_counter() - start) / args.iters * 1000
        
        speedup_packed = pytorch_time / packed_time
        speedup_nonpacked = pytorch_time / nonpacked_time
        
        status = "✓" if speedup_packed >= 1.0 else "✗"
        print(f"{num_tokens:>8} | {pytorch_time:>10.2f} | {nonpacked_time:>12.2f} | {packed_time:>12.2f} | {speedup_packed:>7.2f}x {status}")
    
    print("=" * 80)
    print("\nPACKED = Industry-standard weight layout (gate+up concatenated)")
    print("X read ONCE for combined Gate+Up projection → reduced memory bandwidth")
    print("=" * 80)

if __name__ == '__main__':
    run_benchmark()
