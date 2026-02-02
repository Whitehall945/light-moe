"""
LightMoELayer - High-performance MoE Layer using Fused Operators

This layer integrates:
1. Fused Gate + TopK (Router)
2. Token Permute (Scatter)
3. Packed Grouped GEMM + SwiGLU (Compute)
4. Token Unpermute (Gather + Weighted Sum)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple

from light_moe.ops.fused_gate_topk import fused_gate_topk, fused_gate_topk_torch
from light_moe.ops.permute import permute_tokens, unpermute_tokens
from light_moe.ops.grouped_gemm import (
    grouped_gemm_swiglu_packed, 
    grouped_gemm_swiglu_torch,
    pack_gate_up_weights
)


class LightMoELayer(nn.Module):
    """
    High-performance Mixture of Experts Layer using fused CUDA operators.
    
    Pipeline:
    1. Router: Fused Gate + TopK -> topk_weights, topk_ids
    2. Scatter: Permute tokens by expert assignment
    3. Compute: Packed Grouped GEMM + SwiGLU
    4. Gather: Unpermute tokens with weighted sum
    
    Args:
        hidden_dim: Input/output hidden dimension
        intermediate_dim: FFN intermediate dimension  
        num_experts: Number of expert FFNs
        top_k: Number of experts to select per token
        dtype: Weight dtype (default: float16 for Tensor Core)
    """
    
    def __init__(
        self,
        hidden_dim: int,
        intermediate_dim: int,
        num_experts: int,
        top_k: int = 2,
        dtype: torch.dtype = torch.float16,
    ):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.dtype = dtype
        
        # Router gate weights: [num_experts, hidden_dim]
        self.gate_weight = nn.Parameter(
            torch.empty(num_experts, hidden_dim, dtype=dtype)
        )
        
        # Expert FFN weights (SwiGLU: gate, up, down projections)
        # gate_proj: [num_experts, intermediate_dim, hidden_dim]
        # up_proj:   [num_experts, intermediate_dim, hidden_dim]
        # down_proj: [num_experts, hidden_dim, intermediate_dim]
        self.gate_proj = nn.Parameter(
            torch.empty(num_experts, intermediate_dim, hidden_dim, dtype=dtype)
        )
        self.up_proj = nn.Parameter(
            torch.empty(num_experts, intermediate_dim, hidden_dim, dtype=dtype)
        )
        self.down_proj = nn.Parameter(
            torch.empty(num_experts, hidden_dim, intermediate_dim, dtype=dtype)
        )
        
        # Packed weights buffer (will be computed on first forward or explicitly)
        self.register_buffer('_gate_up_packed', None)
        
        self.reset_parameters()
    
    def reset_parameters(self):
        """Initialize weights with small random values"""
        nn.init.normal_(self.gate_weight, std=0.01)
        nn.init.normal_(self.gate_proj, std=0.01)
        nn.init.normal_(self.up_proj, std=0.01)
        nn.init.normal_(self.down_proj, std=0.01)
        self._gate_up_packed = None
    
    def pack_weights(self):
        """Pack gate and up weights for optimized GEMM"""
        with torch.no_grad():
            self._gate_up_packed = pack_gate_up_weights(self.gate_proj, self.up_proj)
    
    @property
    def gate_up_packed(self) -> torch.Tensor:
        """Get packed gate+up weights, computing if needed"""
        if self._gate_up_packed is None:
            self.pack_weights()
        return self._gate_up_packed
    
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through MoE layer.
        
        Args:
            hidden_states: [batch, seq_len, hidden_dim] or [num_tokens, hidden_dim]
            
        Returns:
            output: Same shape as input
        """
        original_shape = hidden_states.shape
        original_dtype = hidden_states.dtype
        
        # Flatten to [num_tokens, hidden_dim]
        if hidden_states.dim() == 3:
            batch, seq_len, dim = hidden_states.shape
            hidden_states = hidden_states.view(-1, dim)
        else:
            batch, seq_len = None, None
            
        num_tokens = hidden_states.size(0)
        
        # Convert to fp16 for fused kernels
        hidden_fp16 = hidden_states.to(self.dtype)
        
        # ============================================================
        # Step 1: Router - Fused Gate + TopK
        # ============================================================
        # topk_weights: [num_tokens, top_k] - normalized routing weights
        # topk_ids: [num_tokens, top_k] - selected expert indices
        topk_weights, topk_ids = fused_gate_topk(
            hidden_fp16, self.gate_weight, self.top_k
        )
        
        # ============================================================
        # Step 2: Scatter - Permute tokens by expert assignment
        # ============================================================
        # permuted_hidden: [num_tokens * top_k, hidden_dim]
        # sorted_indices: [num_tokens * top_k] - for unpermute
        # expert_offsets: [num_experts + 1] - cumsum of tokens per expert
        permuted_hidden, sorted_indices, expert_offsets = permute_tokens(
            hidden_fp16, topk_ids, self.num_experts
        )
        
        # ============================================================
        # Step 3: Compute - Packed Grouped GEMM + SwiGLU
        # ============================================================
        # expert_output: [num_tokens * top_k, hidden_dim]
        expert_output = grouped_gemm_swiglu_packed(
            permuted_hidden,
            self.gate_up_packed,
            self.down_proj,
            expert_offsets
        )
        
        # ============================================================
        # Step 4: Gather - Unpermute tokens with weighted sum
        # ============================================================
        # output: [num_tokens, hidden_dim]
        output = unpermute_tokens(
            expert_output, sorted_indices, topk_weights, num_tokens
        )
        
        # Restore original shape and dtype
        if len(original_shape) == 3:
            output = output.view(batch, seq_len, self.hidden_dim)
        
        return output.to(original_dtype)


class MoELayerReference(nn.Module):
    """
    Pure PyTorch reference implementation for correctness verification.
    
    This is intentionally simple and slow but guaranteed correct.
    """
    
    def __init__(
        self,
        hidden_dim: int,
        intermediate_dim: int,
        num_experts: int,
        top_k: int = 2,
        dtype: torch.dtype = torch.float16,
    ):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.dtype = dtype
        
        self.gate_weight = nn.Parameter(
            torch.empty(num_experts, hidden_dim, dtype=dtype)
        )
        self.gate_proj = nn.Parameter(
            torch.empty(num_experts, intermediate_dim, hidden_dim, dtype=dtype)
        )
        self.up_proj = nn.Parameter(
            torch.empty(num_experts, intermediate_dim, hidden_dim, dtype=dtype)
        )
        self.down_proj = nn.Parameter(
            torch.empty(num_experts, hidden_dim, intermediate_dim, dtype=dtype)
        )
        
        self.reset_parameters()
    
    def reset_parameters(self):
        nn.init.normal_(self.gate_weight, std=0.01)
        nn.init.normal_(self.gate_proj, std=0.01)
        nn.init.normal_(self.up_proj, std=0.01)
        nn.init.normal_(self.down_proj, std=0.01)
    
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Naive loop-based implementation for reference"""
        original_shape = hidden_states.shape
        original_dtype = hidden_states.dtype
        
        if hidden_states.dim() == 3:
            batch, seq_len, dim = hidden_states.shape
            hidden_states = hidden_states.view(-1, dim)
        else:
            batch, seq_len = None, None
            
        num_tokens = hidden_states.size(0)
        hidden_fp16 = hidden_states.to(self.dtype)
        
        # Router (PyTorch reference)
        topk_weights, topk_ids = fused_gate_topk_torch(
            hidden_fp16, self.gate_weight, self.top_k
        )
        
        # Naive expert computation
        output = torch.zeros(num_tokens, self.hidden_dim, dtype=self.dtype, device=hidden_states.device)
        
        for token_idx in range(num_tokens):
            token_input = hidden_fp16[token_idx]  # [hidden_dim]
            token_output = torch.zeros_like(token_input)
            
            for k in range(self.top_k):
                expert_id = topk_ids[token_idx, k].item()
                weight = topk_weights[token_idx, k]
                
                # SwiGLU FFN
                gate = F.linear(token_input, self.gate_proj[expert_id])
                up = F.linear(token_input, self.up_proj[expert_id])
                intermediate = F.silu(gate) * up
                expert_out = F.linear(intermediate, self.down_proj[expert_id])
                
                token_output += expert_out * weight
            
            output[token_idx] = token_output
        
        if len(original_shape) == 3:
            output = output.view(batch, seq_len, self.hidden_dim)
            
        return output.to(original_dtype)
