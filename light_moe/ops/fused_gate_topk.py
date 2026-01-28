"""
Fused Gate + TopK Operator

This module provides both CUDA-optimized and pure PyTorch implementations
of the MoE gating and TopK selection.
"""

from typing import Tuple
import torch


def fused_gate_topk_torch(
    hidden_states: torch.Tensor,
    gate_weight: torch.Tensor,
    top_k: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Pure PyTorch reference implementation of Fused Gate + TopK.
    
    Args:
        hidden_states: [num_tokens, hidden_dim] or [batch, seq_len, hidden_dim]
        gate_weight: [num_experts, hidden_dim]
        top_k: Number of experts to select
        
    Returns:
        topk_weights: [num_tokens, top_k] - Normalized routing weights
        topk_indices: [num_tokens, top_k] - Selected expert indices
    """
    # Flatten if 3D
    original_shape = hidden_states.shape
    if hidden_states.dim() == 3:
        hidden_states = hidden_states.view(-1, hidden_states.size(-1))
    
    # Gate projection: [num_tokens, num_experts]
    gate_logits = torch.matmul(hidden_states.float(), gate_weight.float().T)
    
    # Softmax
    gate_probs = torch.softmax(gate_logits, dim=-1)
    
    # TopK selection
    topk_weights, topk_indices = torch.topk(gate_probs, k=top_k, dim=-1)
    
    # Normalize topk weights
    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    
    return topk_weights.float(), topk_indices.int()


def fused_gate_topk(
    hidden_states: torch.Tensor,
    gate_weight: torch.Tensor,
    top_k: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Fused Gate + TopK using CUDA kernel when available.
    
    Falls back to PyTorch implementation if CUDA extension is not built.
    
    Args:
        hidden_states: [num_tokens, hidden_dim] or [batch, seq_len, hidden_dim]
        gate_weight: [num_experts, hidden_dim]
        top_k: Number of experts to select
        
    Returns:
        topk_weights: [num_tokens, top_k] - Normalized routing weights
        topk_indices: [num_tokens, top_k] - Selected expert indices
    """
    # Check if CUDA kernel is available
    try:
        from light_moe import _C
        
        if hidden_states.is_cuda and hidden_states.dtype == torch.float16:
            return _C.fused_gate_topk(hidden_states, gate_weight, top_k)
    except ImportError:
        pass
    
    # Fallback to PyTorch
    return fused_gate_topk_torch(hidden_states, gate_weight, top_k)
