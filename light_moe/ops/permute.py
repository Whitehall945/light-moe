"""
Token Permute/Unpermute Operators

Efficiently reorder tokens by expert assignment for Grouped GEMM.
"""

from typing import Tuple
import torch


def permute_tokens_torch(
    hidden_states: torch.Tensor,
    expert_indices: torch.Tensor,
    num_experts: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Pure PyTorch reference implementation of token permutation.
    
    Groups tokens by their assigned experts for efficient Grouped GEMM.
    
    Args:
        hidden_states: [num_tokens, hidden_dim]
        expert_indices: [num_tokens, top_k]
        num_experts: Total number of experts
        
    Returns:
        permuted_states: [num_tokens * top_k, hidden_dim]
        sorted_indices: [num_tokens * top_k] - For unpermute
        expert_offsets: [num_experts + 1] - Start/end offsets for each expert
    """
    num_tokens = hidden_states.size(0)
    hidden_dim = hidden_states.size(1)
    top_k = expert_indices.size(1)
    
    # Flatten expert indices and create token indices
    flat_expert_indices = expert_indices.view(-1)  # [num_tokens * top_k]
    token_indices = torch.arange(num_tokens, device=hidden_states.device)
    token_indices = token_indices.unsqueeze(1).expand(-1, top_k).reshape(-1)
    
    # Sort by expert
    sorted_expert_indices, sort_order = torch.sort(flat_expert_indices, stable=True)
    
    # Permute hidden states
    expanded_hidden = hidden_states.unsqueeze(1).expand(-1, top_k, -1)
    expanded_hidden = expanded_hidden.reshape(-1, hidden_dim)
    permuted_states = expanded_hidden[sort_order]
    
    # Create sorted indices for unpermute
    original_positions = torch.arange(num_tokens * top_k, device=hidden_states.device)
    sorted_indices = original_positions[sort_order]
    
    # Compute expert offsets
    expert_offsets = torch.zeros(num_experts + 1, dtype=torch.int32, device=hidden_states.device)
    counts = torch.bincount(flat_expert_indices.int(), minlength=num_experts)
    expert_offsets[1:] = torch.cumsum(counts, dim=0)
    
    return permuted_states, sorted_indices.int(), expert_offsets


def unpermute_tokens_torch(
    permuted_states: torch.Tensor,
    sorted_indices: torch.Tensor,
    topk_weights: torch.Tensor,
    num_tokens: int,
) -> torch.Tensor:
    """
    Pure PyTorch reference implementation of token unpermutation.
    
    Restores original token order and applies weighted sum.
    
    Args:
        permuted_states: [num_tokens * top_k, hidden_dim]
        sorted_indices: [num_tokens * top_k]
        topk_weights: [num_tokens, top_k]
        num_tokens: Original number of tokens
        
    Returns:
        output: [num_tokens, hidden_dim]
    """
    hidden_dim = permuted_states.size(1)
    top_k = topk_weights.size(1)
    
    # Create inverse permutation
    total = num_tokens * top_k
    inverse_order = torch.argsort(sorted_indices)
    
    # Unpermute
    unpermuted = permuted_states[inverse_order]  # [num_tokens * top_k, hidden_dim]
    unpermuted = unpermuted.view(num_tokens, top_k, hidden_dim)
    
    # Apply weights and sum
    weights = topk_weights.unsqueeze(-1)  # [num_tokens, top_k, 1]
    output = (unpermuted.float() * weights).sum(dim=1)
    
    return output.to(permuted_states.dtype)


def permute_tokens(
    hidden_states: torch.Tensor,
    expert_indices: torch.Tensor,
    num_experts: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Permute tokens using CUDA kernel when available.
    """
    try:
        from light_moe import _C
        
        if hidden_states.is_cuda and hidden_states.dtype == torch.float16:
            return _C.permute_tokens(hidden_states, expert_indices, num_experts)
    except ImportError:
        pass
    
    return permute_tokens_torch(hidden_states, expert_indices, num_experts)


def unpermute_tokens(
    permuted_states: torch.Tensor,
    sorted_indices: torch.Tensor,
    topk_weights: torch.Tensor,
    num_tokens: int,
) -> torch.Tensor:
    """
    Unpermute tokens using CUDA kernel when available.
    """
    try:
        from light_moe import _C
        
        if permuted_states.is_cuda and permuted_states.dtype == torch.float16:
            return _C.unpermute_tokens(permuted_states, sorted_indices, topk_weights, num_tokens)
    except ImportError:
        pass
    
    return unpermute_tokens_torch(permuted_states, sorted_indices, topk_weights, num_tokens)
