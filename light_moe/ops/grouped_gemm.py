"""
Grouped GEMM operator for MoE Expert FFN computation.

This module provides efficient batched matrix multiplication
where each batch corresponds to tokens assigned to a specific expert.
"""

import torch
import torch.nn.functional as F
from typing import Tuple

# Try to import CUDA kernel
try:
    from light_moe import _C
    _HAS_CUDA = True
except ImportError:
    _HAS_CUDA = False


def grouped_gemm_torch(
    input: torch.Tensor,
    weights: torch.Tensor,
    expert_offsets: torch.Tensor,
) -> torch.Tensor:
    """
    PyTorch reference implementation of Grouped GEMM.
    
    Args:
        input: [total_tokens, in_features], dtype=float16
        weights: [num_experts, out_features, in_features], dtype=float16
        expert_offsets: [num_experts + 1], dtype=int32
        
    Returns:
        output: [total_tokens, out_features], dtype=float16
    """
    total_tokens = input.size(0)
    out_features = weights.size(1)
    num_experts = weights.size(0)
    
    output = torch.zeros(total_tokens, out_features, dtype=input.dtype, device=input.device)
    
    expert_offsets_cpu = expert_offsets.cpu().tolist()
    
    for expert_id in range(num_experts):
        start = expert_offsets_cpu[expert_id]
        end = expert_offsets_cpu[expert_id + 1]
        
        if end > start:
            expert_input = input[start:end]  # [num_tokens_for_expert, in_features]
            expert_weight = weights[expert_id]  # [out_features, in_features]
            # output = input @ weight.T
            output[start:end] = F.linear(expert_input, expert_weight)
    
    return output


def grouped_gemm_swiglu_torch(
    input: torch.Tensor,
    gate_weights: torch.Tensor,
    up_weights: torch.Tensor,
    down_weights: torch.Tensor,
    expert_offsets: torch.Tensor,
) -> torch.Tensor:
    """
    PyTorch reference implementation of Grouped GEMM with SwiGLU.
    
    Computes: output = SwiGLU(input @ gate, input @ up) @ down
    
    Args:
        input: [total_tokens, hidden_dim], dtype=float16
        gate_weights: [num_experts, intermediate_dim, hidden_dim], dtype=float16
        up_weights: [num_experts, intermediate_dim, hidden_dim], dtype=float16
        down_weights: [num_experts, hidden_dim, intermediate_dim], dtype=float16
        expert_offsets: [num_experts + 1], dtype=int32
        
    Returns:
        output: [total_tokens, hidden_dim], dtype=float16
    """
    total_tokens = input.size(0)
    hidden_dim = input.size(1)
    num_experts = gate_weights.size(0)
    
    output = torch.zeros(total_tokens, hidden_dim, dtype=input.dtype, device=input.device)
    
    expert_offsets_cpu = expert_offsets.cpu().tolist()
    
    for expert_id in range(num_experts):
        start = expert_offsets_cpu[expert_id]
        end = expert_offsets_cpu[expert_id + 1]
        
        if end > start:
            expert_input = input[start:end]
            
            # SwiGLU: silu(gate) * up, then down project
            gate = F.linear(expert_input, gate_weights[expert_id])
            up = F.linear(expert_input, up_weights[expert_id])
            intermediate = F.silu(gate) * up
            output[start:end] = F.linear(intermediate, down_weights[expert_id])
    
    return output


def grouped_gemm(
    input: torch.Tensor,
    weights: torch.Tensor,
    expert_offsets: torch.Tensor,
) -> torch.Tensor:
    """
    Grouped GEMM for Expert FFN computation.
    
    Uses CUDA kernel if available, otherwise falls back to PyTorch.
    
    Args:
        input: [total_tokens, in_features], dtype=float16
        weights: [num_experts, out_features, in_features], dtype=float16
        expert_offsets: [num_experts + 1], dtype=int32
        
    Returns:
        output: [total_tokens, out_features], dtype=float16
    """
    if _HAS_CUDA and input.is_cuda:
        return _C.grouped_gemm(input, weights, expert_offsets)
    else:
        return grouped_gemm_torch(input, weights, expert_offsets)


def grouped_gemm_swiglu(
    input: torch.Tensor,
    gate_weights: torch.Tensor,
    up_weights: torch.Tensor,
    down_weights: torch.Tensor,
    expert_offsets: torch.Tensor,
) -> torch.Tensor:
    """
    Fused Grouped GEMM with SwiGLU activation for Expert FFN.
    
    Uses CUDA kernel if available, otherwise falls back to PyTorch.
    
    Args:
        input: [total_tokens, hidden_dim], dtype=float16
        gate_weights: [num_experts, intermediate_dim, hidden_dim], dtype=float16
        up_weights: [num_experts, intermediate_dim, hidden_dim], dtype=float16
        down_weights: [num_experts, hidden_dim, intermediate_dim], dtype=float16
        expert_offsets: [num_experts + 1], dtype=int32
        
    Returns:
        output: [total_tokens, hidden_dim], dtype=float16
    """
    if _HAS_CUDA and input.is_cuda:
        return _C.grouped_gemm_swiglu(input, gate_weights, up_weights, down_weights, expert_offsets)
    else:
        return grouped_gemm_swiglu_torch(input, gate_weights, up_weights, down_weights, expert_offsets)


def pack_gate_up_weights(
    gate_weights: torch.Tensor,
    up_weights: torch.Tensor,
) -> torch.Tensor:
    """
    Pack gate and up weights into a single tensor for optimized GEMM.
    
    Industry-standard approach used by vLLM, Megatron-LM, TensorRT-LLM.
    Enables X to be read ONLY ONCE for the combined Gate+Up projection.
    
    Args:
        gate_weights: [num_experts, intermediate_dim, hidden_dim]
        up_weights: [num_experts, intermediate_dim, hidden_dim]
        
    Returns:
        gate_up_weights: [num_experts, 2*intermediate_dim, hidden_dim]
    """
    return torch.cat([gate_weights, up_weights], dim=1).contiguous()


def grouped_gemm_swiglu_packed(
    input: torch.Tensor,
    gate_up_weights: torch.Tensor,
    down_weights: torch.Tensor,
    expert_offsets: torch.Tensor,
) -> torch.Tensor:
    """
    Optimized Grouped GEMM + SwiGLU with PACKED gate+up weights (RECOMMENDED).
    
    Industry-standard approach: X is read ONLY ONCE for Gate+Up projection.
    Use pack_gate_up_weights() to create the packed weights tensor.
    
    Args:
        input: [total_tokens, hidden_dim], dtype=float16
        gate_up_weights: [num_experts, 2*intermediate_dim, hidden_dim], dtype=float16
        down_weights: [num_experts, hidden_dim, intermediate_dim], dtype=float16
        expert_offsets: [num_experts + 1], dtype=int32
        
    Returns:
        output: [total_tokens, hidden_dim], dtype=float16
    """
    if _HAS_CUDA and input.is_cuda:
        return _C.grouped_gemm_swiglu_packed(input, gate_up_weights, down_weights, expert_offsets)
    else:
        # Fallback: unpack and use torch implementation
        num_experts = gate_up_weights.size(0)
        intermediate_dim = gate_up_weights.size(1) // 2
        gate_weights = gate_up_weights[:, :intermediate_dim, :]
        up_weights = gate_up_weights[:, intermediate_dim:, :]
        return grouped_gemm_swiglu_torch(input, gate_weights, up_weights, down_weights, expert_offsets)

