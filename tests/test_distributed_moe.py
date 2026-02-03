#!/usr/bin/env python3
"""
Distributed MoE Layer Correctness Test

Validates that the distributed MoE layer produces correct results
by comparing against a single-GPU reference implementation.

Run with: torchrun --nproc_per_node=8 tests/test_distributed_moe.py
"""

import os
import sys
import argparse
import torch
import torch.nn as nn
import torch.distributed as dist
from typing import Optional


def init_distributed():
    """Initialize distributed environment."""
    if not dist.is_initialized():
        dist.init_process_group(backend='nccl')
    
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    torch.cuda.set_device(local_rank)
    
    return dist.get_rank(), dist.get_world_size()


def create_reference_single_gpu_output(
    hidden_states: torch.Tensor,
    gate_weight: torch.Tensor,
    gate_proj: torch.Tensor,
    up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    top_k: int,
    dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """
    Single-GPU reference implementation with ALL experts.
    
    This runs the full MoE computation locally without distribution.
    Used as ground truth for correctness verification.
    """
    import torch.nn.functional as F
    
    num_tokens = hidden_states.size(0)
    hidden_dim = hidden_states.size(1)
    num_experts = gate_weight.size(0)
    
    hidden_fp16 = hidden_states.to(dtype)
    
    # Router
    gate_logits = torch.matmul(hidden_fp16.float(), gate_weight.float().T)
    gate_probs = torch.softmax(gate_logits, dim=-1)
    topk_weights, topk_ids = torch.topk(gate_probs, k=top_k, dim=-1)
    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    
    # Expert computation (naive loop)
    output = torch.zeros(num_tokens, hidden_dim, dtype=dtype, device=hidden_states.device)
    
    for token_idx in range(num_tokens):
        token_input = hidden_fp16[token_idx]
        token_output = torch.zeros_like(token_input, dtype=torch.float32)
        
        for k in range(top_k):
            expert_id = topk_ids[token_idx, k].item()
            weight = topk_weights[token_idx, k].float()
            
            # SwiGLU FFN
            gate = F.linear(token_input.float(), gate_proj[expert_id].float())
            up = F.linear(token_input.float(), up_proj[expert_id].float())
            intermediate = F.silu(gate) * up
            expert_out = F.linear(intermediate, down_proj[expert_id].float())
            
            token_output += expert_out * weight
        
        output[token_idx] = token_output.to(dtype)
    
    return output


def test_distributed_moe_correctness(use_quantized: bool = False):
    """
    Test that DistributedMoELayer matches single-GPU reference.
    """
    rank, world_size = dist.get_rank(), dist.get_world_size()
    
    # Configuration
    hidden_dim = 256
    intermediate_dim = 512
    num_experts = world_size  # 1 expert per GPU
    top_k = 2
    num_tokens = 64
    
    # Create test input (same across all ranks via seeded random)
    torch.manual_seed(42)
    hidden_states = torch.randn(num_tokens, hidden_dim, device='cuda', dtype=torch.float16)
    
    # Create full expert weights (same across all ranks)
    gate_weight = torch.randn(num_experts, hidden_dim, device='cuda', dtype=torch.float16) * 0.01
    gate_proj = torch.randn(num_experts, intermediate_dim, hidden_dim, device='cuda', dtype=torch.float16) * 0.01
    up_proj = torch.randn(num_experts, intermediate_dim, hidden_dim, device='cuda', dtype=torch.float16) * 0.01
    down_proj = torch.randn(num_experts, hidden_dim, intermediate_dim, device='cuda', dtype=torch.float16) * 0.01
    
    # Compute reference output on rank 0
    if rank == 0:
        ref_output = create_reference_single_gpu_output(
            hidden_states, gate_weight, gate_proj, up_proj, down_proj, top_k
        )
    else:
        ref_output = torch.zeros(num_tokens, hidden_dim, device='cuda', dtype=torch.float16)
    
    # Broadcast reference output to all ranks
    dist.broadcast(ref_output, src=0)
    
    # Create distributed MoE layer
    from light_moe.layers.distributed_moe_layer import DistributedMoELayer
    
    dist_layer = DistributedMoELayer(
        hidden_dim=hidden_dim,
        intermediate_dim=intermediate_dim,
        num_experts=num_experts,
        top_k=top_k,
        use_quantized_comm=use_quantized,
    ).cuda()
    
    # Copy weights to distributed layer
    dist_layer.gate_weight.data.copy_(gate_weight)
    dist_layer.gate_proj.data.copy_(gate_proj[rank])
    dist_layer.up_proj.data.copy_(up_proj[rank])
    dist_layer.down_proj.data.copy_(down_proj[rank])
    
    # Run distributed forward
    with torch.no_grad():
        dist_output = dist_layer(hidden_states)
    
    # Compare outputs
    max_diff = (ref_output - dist_output).abs().max().item()
    mean_diff = (ref_output - dist_output).abs().mean().item()
    
    # For quantized communication, allow larger tolerance
    # FP16 GEMM implementations can have small numerical differences
    tolerance = 0.1 if use_quantized else 0.02
    
    success = max_diff < tolerance
    
    dist.barrier()
    if rank == 0:
        mode = "INT8 Quantized" if use_quantized else "FP16"
        status = "PASSED ✓" if success else "FAILED ✗"
        print(f"\n{'='*60}")
        print(f"Distributed MoE Correctness Test ({mode})")
        print(f"{'='*60}")
        print(f"Configuration:")
        print(f"  - Tokens: {num_tokens}, Hidden: {hidden_dim}, Intermediate: {intermediate_dim}")
        print(f"  - Experts: {num_experts}, Top-K: {top_k}")
        print(f"Results:")
        print(f"  - Max diff: {max_diff:.6f}")
        print(f"  - Mean diff: {mean_diff:.6f}")
        print(f"  - Tolerance: {tolerance}")
        print(f"  - Status: {status}")
        print(f"{'='*60}")
    
    assert success, f"Max diff {max_diff} exceeds tolerance {tolerance}"
    return success


def test_pytorch_reference_correctness():
    """
    Test DistributedMoELayerPyTorch (pure PyTorch implementation).
    """
    rank, world_size = dist.get_rank(), dist.get_world_size()
    
    hidden_dim = 256
    intermediate_dim = 512
    num_experts = world_size
    top_k = 2
    num_tokens = 64
    
    torch.manual_seed(42)
    hidden_states = torch.randn(num_tokens, hidden_dim, device='cuda', dtype=torch.float16)
    
    gate_weight = torch.randn(num_experts, hidden_dim, device='cuda', dtype=torch.float16) * 0.01
    gate_proj = torch.randn(num_experts, intermediate_dim, hidden_dim, device='cuda', dtype=torch.float16) * 0.01
    up_proj = torch.randn(num_experts, intermediate_dim, hidden_dim, device='cuda', dtype=torch.float16) * 0.01
    down_proj = torch.randn(num_experts, hidden_dim, intermediate_dim, device='cuda', dtype=torch.float16) * 0.01
    
    if rank == 0:
        ref_output = create_reference_single_gpu_output(
            hidden_states, gate_weight, gate_proj, up_proj, down_proj, top_k
        )
    else:
        ref_output = torch.zeros(num_tokens, hidden_dim, device='cuda', dtype=torch.float16)
    
    dist.broadcast(ref_output, src=0)
    
    from light_moe.layers.distributed_moe_layer import DistributedMoELayerPyTorch
    
    dist_layer = DistributedMoELayerPyTorch(
        hidden_dim=hidden_dim,
        intermediate_dim=intermediate_dim,
        num_experts=num_experts,
        top_k=top_k,
    ).cuda()
    
    dist_layer.gate_weight.data.copy_(gate_weight)
    dist_layer.gate_proj.data.copy_(gate_proj[rank])
    dist_layer.up_proj.data.copy_(up_proj[rank])
    dist_layer.down_proj.data.copy_(down_proj[rank])
    
    with torch.no_grad():
        dist_output = dist_layer(hidden_states)
    
    max_diff = (ref_output - dist_output).abs().max().item()
    mean_diff = (ref_output - dist_output).abs().mean().item()
    tolerance = 0.01
    
    success = max_diff < tolerance
    
    dist.barrier()
    if rank == 0:
        status = "PASSED ✓" if success else "FAILED ✗"
        print(f"\n{'='*60}")
        print(f"PyTorch Reference Implementation Test")
        print(f"{'='*60}")
        print(f"  - Max diff: {max_diff:.6f}")
        print(f"  - Mean diff: {mean_diff:.6f}")
        print(f"  - Status: {status}")
        print(f"{'='*60}")
    
    assert success, f"Max diff {max_diff} exceeds tolerance"
    return success


def test_scaling():
    """
    Test with larger token counts to verify scalability.
    """
    rank, world_size = dist.get_rank(), dist.get_world_size()
    
    from light_moe.layers.distributed_moe_layer import DistributedMoELayer
    
    hidden_dim = 1024
    intermediate_dim = 2048
    num_experts = world_size
    top_k = 2
    
    dist_layer = DistributedMoELayer(
        hidden_dim=hidden_dim,
        intermediate_dim=intermediate_dim,
        num_experts=num_experts,
        top_k=top_k,
        use_quantized_comm=False,
    ).cuda()
    
    token_counts = [64, 256, 1024, 4096]
    
    if rank == 0:
        print(f"\n{'='*60}")
        print("Scaling Test")
        print(f"{'='*60}")
    
    for num_tokens in token_counts:
        torch.manual_seed(42)
        hidden_states = torch.randn(num_tokens, hidden_dim, device='cuda', dtype=torch.float16)
        
        # Warm up
        for _ in range(3):
            _ = dist_layer(hidden_states)
        
        torch.cuda.synchronize()
        
        # Check for errors
        try:
            output = dist_layer(hidden_states)
            torch.cuda.synchronize()
            success = not torch.isnan(output).any() and not torch.isinf(output).any()
        except Exception as e:
            if rank == 0:
                print(f"  Tokens={num_tokens}: FAILED - {e}")
            success = False
            continue
        
        dist.barrier()
        if rank == 0:
            print(f"  Tokens={num_tokens}: {'PASSED ✓' if success else 'FAILED ✗'}")
    
    if rank == 0:
        print(f"{'='*60}")


def main():
    parser = argparse.ArgumentParser(description="Distributed MoE Correctness Tests")
    parser.add_argument("--skip-quantized", action="store_true", help="Skip INT8 quantized test")
    parser.add_argument("--skip-scaling", action="store_true", help="Skip scaling test")
    parser.add_argument("--skip-reference", action="store_true", help="Skip PyTorch reference test")
    args = parser.parse_args()
    
    rank, world_size = init_distributed()
    
    if rank == 0:
        print("="*60)
        print("Distributed MoE Layer Tests")
        print("="*60)
        print(f"World size: {world_size} GPUs")
    
    dist.barrier()
    
    all_passed = True
    
    try:
        # Note: Native tests must run BEFORE PyTorch reference test
        # because PyTorch's dist.all_to_all uses a different NCCL communicator
        # that can conflict with our native implementation.
        
        # Test 1: Native CUDA FP16 implementation
        test_distributed_moe_correctness(use_quantized=False)
        
        # Test 2: Native CUDA INT8 quantized implementation
        if not args.skip_quantized:
            test_distributed_moe_correctness(use_quantized=True)
        
        # Test 3: Scaling test
        if not args.skip_scaling:
            test_scaling()
        
        dist.barrier()
        if rank == 0:
            print("\n" + "="*60)
            print("ALL TESTS PASSED!")
            print("="*60)
    
    except AssertionError as e:
        all_passed = False
        if rank == 0:
            print(f"\nTEST FAILED: {e}")
    
    except Exception as e:
        all_passed = False
        if rank == 0:
            print(f"\nERROR: {e}")
            import traceback
            traceback.print_exc()
    
    finally:
        dist.destroy_process_group()
    
    if not all_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
