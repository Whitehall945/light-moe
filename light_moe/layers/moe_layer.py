"""
MoE Layer Implementation

A complete Mixture of Experts layer using the fused operators.
"""

import torch
import torch.nn as nn
from typing import Optional

from light_moe.ops import fused_gate_topk, permute_tokens, unpermute_tokens


class MoELayer(nn.Module):
    """
    Mixture of Experts Layer with fused Gate + TopK routing.
    
    This layer implements:
    1. Gate projection and TopK expert selection (fused)
    2. Token permutation for Grouped GEMM
    3. Expert FFN computation
    4. Token unpermutation with weighted sum
    
    Args:
        hidden_dim: Hidden dimension size
        intermediate_dim: FFN intermediate dimension
        num_experts: Number of expert FFNs
        top_k: Number of experts to select per token
    """
    
    def __init__(
        self,
        hidden_dim: int,
        intermediate_dim: int,
        num_experts: int,
        top_k: int = 2,
    ):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.num_experts = num_experts
        self.top_k = top_k
        
        # Gate projection
        self.gate = nn.Linear(hidden_dim, num_experts, bias=False)
        
        # Expert FFN weights (all experts share the same architecture)
        # Shape: [num_experts, hidden_dim, intermediate_dim] for up projection
        self.w1 = nn.Parameter(torch.empty(num_experts, hidden_dim, intermediate_dim))
        self.w2 = nn.Parameter(torch.empty(num_experts, intermediate_dim, hidden_dim))
        self.w3 = nn.Parameter(torch.empty(num_experts, hidden_dim, intermediate_dim))
        
        self._init_weights()
    
    def _init_weights(self):
        nn.init.xavier_uniform_(self.gate.weight)
        nn.init.xavier_uniform_(self.w1)
        nn.init.xavier_uniform_(self.w2)
        nn.init.xavier_uniform_(self.w3)
    
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through MoE layer.
        
        Args:
            hidden_states: [batch, seq_len, hidden_dim] or [num_tokens, hidden_dim]
            
        Returns:
            output: Same shape as input
        """
        original_shape = hidden_states.shape
        
        # Flatten to [num_tokens, hidden_dim]
        if hidden_states.dim() == 3:
            hidden_states = hidden_states.view(-1, hidden_states.size(-1))
        
        num_tokens = hidden_states.size(0)
        
        # Step 1: Fused Gate + TopK routing
        # Get gate weights and convert to fp16 for fused kernel
        gate_weight = self.gate.weight.half()
        hidden_fp16 = hidden_states.half()
        
        topk_weights, topk_indices = fused_gate_topk(
            hidden_fp16, gate_weight, self.top_k
        )
        
        # Step 2: Permute tokens by expert assignment
        permuted_states, sorted_indices, expert_offsets = permute_tokens(
            hidden_fp16, topk_indices, self.num_experts
        )
        
        # Step 3: Expert FFN computation (Grouped GEMM)
        # For now, use a simple loop over experts
        # TODO: Replace with actual Grouped GEMM for better performance
        expert_outputs = torch.zeros_like(permuted_states)
        
        for e in range(self.num_experts):
            start = expert_offsets[e].item()
            end = expert_offsets[e + 1].item()
            
            if start == end:
                continue
            
            # Get tokens for this expert
            expert_input = permuted_states[start:end].float()
            
            # SwiGLU FFN: output = w2(swiglu(w1(x), w3(x)))
            gate = torch.matmul(expert_input, self.w1[e])
            up = torch.matmul(expert_input, self.w3[e])
            x = torch.nn.functional.silu(gate) * up
            x = torch.matmul(x, self.w2[e])
            
            expert_outputs[start:end] = x.half()
        
        # Step 4: Unpermute and weighted sum
        output = unpermute_tokens(
            expert_outputs, sorted_indices, topk_weights, num_tokens
        )
        
        # Restore original shape
        if len(original_shape) == 3:
            output = output.view(original_shape)
        
        return output.to(hidden_states.dtype)
