"""
LightMoELayer Performance Benchmark (FAIR Comparison)

Compares:
1. Vectorized PyTorch (fair baseline - no per-token Python loops)
2. LightMoELayer (fused CUDA operators)

Note: The naive loop-based reference is excluded as it's unfairly slow.
"""

import torch
import time
import argparse
from light_moe.layers import LightMoELayer


def benchmark_fn(fn, warmup=5, iters=20):
    """Benchmark a function's execution time"""
    # Warmup
    for _ in range(warmup):
        with torch.no_grad():
            _ = fn()
        torch.cuda.synchronize()
    
    # Benchmark
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    
    torch.cuda.synchronize()
    start.record()
    
    for _ in range(iters):
        with torch.no_grad():
            _ = fn()
    
    end.record()
    torch.cuda.synchronize()
    
    return start.elapsed_time(end) / iters  # ms per iteration


def vectorized_moe_forward(x, gate_weight, gate_proj, up_proj, down_proj, num_experts, top_k):
    """
    Fair PyTorch baseline: Vectorized MoE using PyTorch ops.
    Similar to how HuggingFace/vLLM implement MoE in pure PyTorch.
    """
    from light_moe.ops.fused_gate_topk import fused_gate_topk_torch
    from light_moe.ops.permute import permute_tokens_torch, unpermute_tokens_torch
    from light_moe.ops.grouped_gemm import grouped_gemm_swiglu_torch
    
    original_shape = x.shape
    if x.dim() == 3:
        x = x.view(-1, x.size(-1))
    num_tokens = x.size(0)
    
    # Vectorized router (uses batched matmul + softmax + topk)
    topk_weights, topk_ids = fused_gate_topk_torch(x, gate_weight, top_k)
    
    # Vectorized permute (uses sort + index_select)
    permuted, indices, offsets = permute_tokens_torch(x, topk_ids, num_experts)
    
    # Grouped GEMM with PyTorch (expert loop but batched per-expert)
    output = grouped_gemm_swiglu_torch(permuted, gate_proj, up_proj, down_proj, offsets)
    
    # Vectorized unpermute (uses argsort + scatter)
    result = unpermute_tokens_torch(output, indices, topk_weights, num_tokens)
    
    if len(original_shape) == 3:
        result = result.view(original_shape)
    return result


def main():
    parser = argparse.ArgumentParser(description="LightMoELayer Fair Benchmark")
    parser.add_argument("--batch_sizes", type=str, default="32,64,128,256,512",
                        help="Comma-separated batch sizes")
    parser.add_argument("--seq_len", type=int, default=32, help="Sequence length")
    parser.add_argument("--hidden_dim", type=int, default=1024, help="Hidden dimension")
    parser.add_argument("--intermediate_dim", type=int, default=2048, help="Intermediate dimension")
    parser.add_argument("--num_experts", type=int, default=8, help="Number of experts")
    parser.add_argument("--top_k", type=int, default=2, help="Top-K experts")
    parser.add_argument("--warmup", type=int, default=10, help="Warmup iterations")
    parser.add_argument("--iters", type=int, default=50, help="Benchmark iterations")
    args = parser.parse_args()
    
    batch_sizes = [int(x) for x in args.batch_sizes.split(",")]
    
    print("=" * 85)
    print("LightMoELayer FAIR Performance Benchmark")
    print("=" * 85)
    print(f"Config: hidden={args.hidden_dim}, intermediate={args.intermediate_dim}, "
          f"experts={args.num_experts}, top_k={args.top_k}")
    print(f"Warmup: {args.warmup}, Iterations: {args.iters}")
    print("=" * 85)
    
    # Create optimized layer
    opt_layer = LightMoELayer(
        args.hidden_dim, args.intermediate_dim, args.num_experts, args.top_k
    ).cuda()
    
    # Extract weights for vectorized baseline
    gate_weight = opt_layer.gate_weight
    gate_proj = opt_layer.gate_proj
    up_proj = opt_layer.up_proj
    down_proj = opt_layer.down_proj
    
    print(f"\n{'Tokens':>10} | {'PyTorch Vec (ms)':>16} | {'LightMoE (ms)':>14} | {'Speedup':>10}")
    print("-" * 60)
    
    for batch_size in batch_sizes:
        num_tokens = batch_size * args.seq_len
        
        # Input tensor
        x = torch.randn(batch_size, args.seq_len, args.hidden_dim, 
                        device='cuda', dtype=torch.float16)
        
        # Benchmark vectorized PyTorch
        pytorch_fn = lambda: vectorized_moe_forward(
            x, gate_weight, gate_proj, up_proj, down_proj, 
            args.num_experts, args.top_k
        )
        pytorch_time = benchmark_fn(pytorch_fn, args.warmup, args.iters)
        
        # Benchmark LightMoE
        lightmoe_fn = lambda: opt_layer(x)
        lightmoe_time = benchmark_fn(lightmoe_fn, args.warmup, args.iters)
        
        # Speedup
        speedup = pytorch_time / lightmoe_time
        speedup_str = f"{speedup:.2f}x"
        if speedup > 1:
            speedup_str += " ✓"
        elif speedup < 1:
            speedup_str += " ✗"
        
        print(f"{num_tokens:>10} | {pytorch_time:>16.3f} | {lightmoe_time:>14.3f} | {speedup_str:>10}")
    
    print("=" * 85)
    print("\nBreakdown of optimizations:")
    print("  • fused_gate_topk: Fuses GEMM + Softmax + TopK into single kernel")
    print("  • permute_tokens: CUDA scatter (vs PyTorch sort + index_select)")
    print("  • grouped_gemm_swiglu_packed: CUTLASS GemmGrouped (vs PyTorch expert loop)")
    print("  • unpermute_tokens: CUDA gather (vs PyTorch argsort + scatter)")
    print("=" * 85)


if __name__ == "__main__":
    main()
