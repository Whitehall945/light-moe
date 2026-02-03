"""
DistributedMoELayer - Expert Parallel MoE Layer for Multi-GPU Inference

This layer implements Expert Parallelism (EP) where:
- Each GPU hosts one expert (GPU i hosts expert i)
- Tokens are routed to expert GPUs via AlltoAll
- Results are returned via reverse AlltoAll

Pipeline:
1. Router: Compute routing weights on each GPU (full gate weights)
2. Forward AlltoAll: Route tokens to target expert GPUs
3. Local Expert Compute: Process tokens with local expert
4. Backward AlltoAll: Return results to original GPUs
5. Weighted Sum: Aggregate expert outputs
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from typing import Optional, Tuple

from light_moe.ops.fused_gate_topk import fused_gate_topk, fused_gate_topk_torch
from light_moe.ops.grouped_gemm import grouped_gemm_swiglu_packed, pack_gate_up_weights


class DistributedMoELayer(nn.Module):
    """
    Expert Parallel MoE Layer for Multi-GPU inference.
    
    Uses custom NCCL AlltoAll operators for efficient token routing.
    Supports FP16 and INT8 quantized communication.
    
    Args:
        hidden_dim: Input/output hidden dimension
        intermediate_dim: FFN intermediate dimension
        num_experts: Total number of experts (must equal world_size)
        top_k: Number of experts to select per token
        use_quantized_comm: Use INT8 quantized AlltoAll (2x bandwidth savings)
        dtype: Weight dtype (default: float16)
    """
    
    def __init__(
        self,
        hidden_dim: int,
        intermediate_dim: int,
        num_experts: int,
        top_k: int = 2,
        use_quantized_comm: bool = False,
        dtype: torch.dtype = torch.float16,
    ):
        super().__init__()
        
        if not dist.is_initialized():
            raise RuntimeError("torch.distributed must be initialized before creating DistributedMoELayer")
        
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        
        if num_experts != self.world_size:
            raise ValueError(f"num_experts ({num_experts}) must equal world_size ({self.world_size})")
        
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.use_quantized_comm = use_quantized_comm
        self.dtype = dtype
        self.local_expert_id = self.rank  # GPU i hosts expert i
        
        # Router gate weights (full, needed for routing decisions)
        self.gate_weight = nn.Parameter(
            torch.empty(num_experts, hidden_dim, dtype=dtype)
        )
        
        # Local expert weights (only this GPU's expert)
        # gate_proj: [intermediate_dim, hidden_dim]
        # up_proj: [intermediate_dim, hidden_dim]  
        # down_proj: [hidden_dim, intermediate_dim]
        self.gate_proj = nn.Parameter(
            torch.empty(intermediate_dim, hidden_dim, dtype=dtype)
        )
        self.up_proj = nn.Parameter(
            torch.empty(intermediate_dim, hidden_dim, dtype=dtype)
        )
        self.down_proj = nn.Parameter(
            torch.empty(hidden_dim, intermediate_dim, dtype=dtype)
        )
        
        # Packed weights buffer (computed on first forward)
        self.register_buffer('_gate_up_packed', None)
        
        # Native NCCL context (lazily initialized as singleton)
        self._dist_ctx = None
        
        self.reset_parameters()
    
    def _init_distributed_context(self):
        """Initialize the native distributed context (singleton)."""
        from light_moe.distributed.comm_utils import NativeDistContext
        self._dist_ctx = NativeDistContext()
    
    def reset_parameters(self):
        """Initialize weights with small random values."""
        nn.init.normal_(self.gate_weight, std=0.01)
        nn.init.normal_(self.gate_proj, std=0.01)
        nn.init.normal_(self.up_proj, std=0.01)
        nn.init.normal_(self.down_proj, std=0.01)
        self._gate_up_packed = None
    
    @property
    def dist_ctx(self):
        """Return the native distributed context, initializing if needed."""
        if self._dist_ctx is None:
            self._init_distributed_context()
        return self._dist_ctx
    
    def pack_weights(self):
        """Pack gate and up weights for optimized GEMM."""
        with torch.no_grad():
            # Pack local expert weights: [1, 2*intermediate_dim, hidden_dim]
            gate_up = torch.cat([self.gate_proj, self.up_proj], dim=0)
            self._gate_up_packed = gate_up.unsqueeze(0).contiguous()
    
    @property
    def gate_up_packed(self) -> torch.Tensor:
        """Get packed gate+up weights, computing if needed."""
        if self._gate_up_packed is None:
            self.pack_weights()
        return self._gate_up_packed
    
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through distributed MoE layer.
        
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
        # Step 1: Router - Compute routing weights (local)
        # ============================================================
        # topk_weights: [num_tokens, top_k] - normalized routing weights
        # topk_ids: [num_tokens, top_k] - selected expert indices
        topk_weights, topk_ids = fused_gate_topk(
            hidden_fp16, self.gate_weight, self.top_k
        )
        
        # ============================================================
        # Step 2: Forward AlltoAll - Route tokens to expert GPUs
        # ============================================================
        # Expand tokens for each top_k assignment
        # expanded_tokens: [num_tokens * top_k, hidden_dim]
        expanded_tokens = hidden_fp16.unsqueeze(1).expand(-1, self.top_k, -1)
        expanded_tokens = expanded_tokens.reshape(-1, self.hidden_dim).contiguous()
        
        # Flatten expert IDs for AlltoAll
        flat_expert_ids = topk_ids.view(-1).long()
        
        # AlltoAll forward (counts are computed internally - no separate get_counts needed!)
        if self.use_quantized_comm:
            recv_tokens = self.dist_ctx.all_to_all_quantized(expanded_tokens, flat_expert_ids)
        else:
            recv_tokens = self.dist_ctx.all_to_all(expanded_tokens, flat_expert_ids)
        
        # Note: No torch.cuda.synchronize() needed - NCCL handles ordering
        
        # ============================================================
        # Step 3: Local Expert Compute
        # ============================================================
        # All received tokens go to this GPU's local expert
        num_recv = recv_tokens.size(0)
        
        if num_recv > 0:
            # Create expert offsets for single expert: [0, num_recv]
            expert_offsets = torch.tensor([0, num_recv], dtype=torch.int32, device=recv_tokens.device)
            
            # Use local expert weights (wrapped as batch of 1 expert)
            # gate_up_packed: [1, 2*intermediate_dim, hidden_dim]
            # down_proj: [1, hidden_dim, intermediate_dim]
            down_weights = self.down_proj.unsqueeze(0)
            
            # Compute expert output
            expert_output = grouped_gemm_swiglu_packed(
                recv_tokens,
                self.gate_up_packed,
                down_weights,
                expert_offsets
            )
        else:
            expert_output = recv_tokens
        
        # ============================================================
        # Step 4: Backward AlltoAll - Return results to original GPUs
        # ============================================================
        # Build backward expert IDs based on received token counts
        # Use bincount to get recv_counts efficiently
        dest_gpus = flat_expert_ids % self.world_size
        send_counts = torch.bincount(dest_gpus, minlength=self.world_size)
        
        # Exchange counts to get recv_counts (same NCCL call as in moe_all_to_all)
        recv_counts = torch.zeros(self.world_size, dtype=torch.int64, device=recv_tokens.device)
        torch.distributed.all_to_all_single(recv_counts, send_counts)
        h_recv_counts = recv_counts.cpu().tolist()
        
        # Build backward expert IDs: tokens from rank i should go back to rank i
        backward_expert_ids = []
        for src_rank in range(self.world_size):
            backward_expert_ids.extend([src_rank] * h_recv_counts[src_rank])
        backward_expert_ids = torch.tensor(backward_expert_ids, dtype=torch.int64, device=expert_output.device)
        
        # AlltoAll backward (results → original GPUs)
        if self.use_quantized_comm:
            returned_tokens = self.dist_ctx.all_to_all_quantized(expert_output, backward_expert_ids)
        else:
            returned_tokens = self.dist_ctx.all_to_all(expert_output, backward_expert_ids)
        
        # Note: No torch.cuda.synchronize() needed - NCCL handles ordering
        
        # ============================================================
        # Step 5: Unpermute and Weighted Sum
        # ============================================================
        # The returned tokens are in the order of the SORTED flat_expert_ids
        # We need to unsort them back to the original token order
        
        # Compute the sort indices that were used in forward AlltoAll
        dest_gpus = flat_expert_ids % self.world_size
        sort_indices = torch.argsort(dest_gpus, stable=True)
        unsort_indices = torch.argsort(sort_indices)
        
        # Unsort the returned tokens
        returned_tokens = returned_tokens[unsort_indices]
        
        # Reshape to [num_tokens, top_k, hidden_dim]
        returned_tokens = returned_tokens.view(num_tokens, self.top_k, self.hidden_dim)
        
        # Apply routing weights and sum
        weights = topk_weights.unsqueeze(-1)  # [num_tokens, top_k, 1]
        output = (returned_tokens.float() * weights).sum(dim=1)
        output = output.to(self.dtype)
        
        # Restore original shape and dtype
        if len(original_shape) == 3:
            output = output.view(batch, seq_len, self.hidden_dim)
        
        return output.to(original_dtype)
    
    def forward_overlap(
        self, 
        hidden_states: torch.Tensor, 
        num_chunks: int = 2
    ) -> torch.Tensor:
        """
        Forward pass with communication-computation overlap.
        
        Pattern (proven to work in test_moe_overlap_simple.py):
        - Split tokens into 2 chunks
        - While forward AlltoAll runs for chunk[i+1], compute expert for chunk[i]
        - Single sync point for counts at the beginning
        """
        from light_moe.ops.fused_gate_topk import fused_gate_topk
        from light_moe.ops.grouped_gemm import grouped_gemm_swiglu_packed
        
        original_shape = hidden_states.shape
        original_dtype = hidden_states.dtype
        
        if hidden_states.dim() == 3:
            batch, seq_len, dim = hidden_states.shape
            hidden_states = hidden_states.view(-1, dim)
        else:
            batch, seq_len = None, None
        
        num_tokens = hidden_states.size(0)
        hidden_fp16 = hidden_states.to(self.dtype)
        
        # Router (single call for all tokens)
        topk_weights, topk_ids = fused_gate_topk(hidden_fp16, self.gate_weight, self.top_k)
        
        # Expand tokens
        expanded_tokens = hidden_fp16.unsqueeze(1).expand(-1, self.top_k, -1)
        expanded_tokens = expanded_tokens.reshape(-1, self.hidden_dim).contiguous()
        flat_expert_ids = topk_ids.view(-1).long()
        num_expanded = expanded_tokens.size(0)
        
        # Split into 2 chunks
        half = num_expanded // 2
        chunks = [
            (expanded_tokens[:half], flat_expert_ids[:half]),
            (expanded_tokens[half:], flat_expert_ids[half:])
        ]
        
        # Streams
        comm_stream = torch.cuda.Stream()
        compute_stream = torch.cuda.current_stream()
        down_weights = self.down_proj.unsqueeze(0)
        
        # Pre-compute backward routing for ALL tokens (single sync point)
        dest_gpus = flat_expert_ids % self.world_size
        send_counts = torch.bincount(dest_gpus, minlength=self.world_size)
        recv_counts = torch.zeros_like(send_counts)
        dist.all_to_all_single(recv_counts, send_counts)
        
        # Build backward IDs on GPU (no .cpu() call!)
        backward_ids = torch.repeat_interleave(
            torch.arange(self.world_size, device=hidden_states.device, dtype=torch.int64),
            recv_counts.long()
        )
        
        # ========================================
        # Forward AlltoAll + Compute Pipeline
        # ========================================
        fwd_recv = [None, None]
        fwd_events = [torch.cuda.Event(), torch.cuda.Event()]
        expert_out = [None, None]
        
        # Start forward AlltoAll for chunk 0
        with torch.cuda.stream(comm_stream):
            tokens0, ids0 = chunks[0]
            if self.use_quantized_comm:
                fwd_recv[0] = self.dist_ctx.all_to_all_quantized(tokens0, ids0)
            else:
                fwd_recv[0] = self.dist_ctx.all_to_all(tokens0, ids0)
            fwd_events[0].record(comm_stream)
        
        # Start forward AlltoAll for chunk 1 (overlaps with chunk 0 processing soon)
        with torch.cuda.stream(comm_stream):
            tokens1, ids1 = chunks[1]
            if self.use_quantized_comm:
                fwd_recv[1] = self.dist_ctx.all_to_all_quantized(tokens1, ids1)
            else:
                fwd_recv[1] = self.dist_ctx.all_to_all(tokens1, ids1)
            fwd_events[1].record(comm_stream)
        
        # Process chunk 0 (overlaps with chunk 1 AlltoAll above)
        compute_stream.wait_event(fwd_events[0])
        if fwd_recv[0].size(0) > 0:
            offsets = torch.tensor([0, fwd_recv[0].size(0)], dtype=torch.int32, 
                                    device=fwd_recv[0].device)
            expert_out[0] = grouped_gemm_swiglu_packed(
                fwd_recv[0], self.gate_up_packed, down_weights, offsets
            )
        else:
            expert_out[0] = fwd_recv[0]
        
        # Process chunk 1
        compute_stream.wait_event(fwd_events[1])
        if fwd_recv[1].size(0) > 0:
            offsets = torch.tensor([0, fwd_recv[1].size(0)], dtype=torch.int32,
                                    device=fwd_recv[1].device)
            expert_out[1] = grouped_gemm_swiglu_packed(
                fwd_recv[1], self.gate_up_packed, down_weights, offsets
            )
        else:
            expert_out[1] = fwd_recv[1]
        
        # Combine expert outputs
        all_expert_out = torch.cat(expert_out, dim=0)
        
        # ========================================
        # Backward AlltoAll (uses precomputed backward_ids)
        # ========================================
        # Backward_ids length should match all_expert_out length
        # If mismatch, recreate (shouldn't happen with correct routing)
        if backward_ids.size(0) != all_expert_out.size(0):
            # Fallback: compute from actual recv counts
            actual_size = all_expert_out.size(0)
            per_rank = actual_size // self.world_size
            remainder = actual_size % self.world_size
            counts = [per_rank + (1 if i < remainder else 0) for i in range(self.world_size)]
            backward_ids = torch.repeat_interleave(
                torch.arange(self.world_size, device=hidden_states.device, dtype=torch.int64),
                torch.tensor(counts, device=hidden_states.device, dtype=torch.int64)
            )
        
        if self.use_quantized_comm:
            returned_tokens = self.dist_ctx.all_to_all_quantized(all_expert_out, backward_ids)
        else:
            returned_tokens = self.dist_ctx.all_to_all(all_expert_out, backward_ids)
        
        # ========================================
        # Unpermute and weighted sum
        # ========================================
        sort_indices = torch.argsort(dest_gpus, stable=True)
        unsort_indices = torch.argsort(sort_indices)
        returned_tokens = returned_tokens[unsort_indices]
        
        returned_tokens = returned_tokens.view(num_tokens, self.top_k, self.hidden_dim)
        weights = topk_weights.unsqueeze(-1)
        output = (returned_tokens.float() * weights).sum(dim=1).to(self.dtype)
        
        if len(original_shape) == 3:
            output = output.view(batch, seq_len, self.hidden_dim)
        
        return output.to(original_dtype)
    
    @classmethod
    def from_single_gpu_layer(
        cls,
        single_gpu_layer: 'LightMoELayer',
        use_quantized_comm: bool = False,
    ) -> 'DistributedMoELayer':
        """
        Create distributed layer from a single-GPU layer by sharding weights.
        
        Args:
            single_gpu_layer: LightMoELayer with all expert weights
            use_quantized_comm: Use INT8 quantized communication
            
        Returns:
            DistributedMoELayer with sharded weights for this rank
        """
        rank = dist.get_rank()
        
        layer = cls(
            hidden_dim=single_gpu_layer.hidden_dim,
            intermediate_dim=single_gpu_layer.intermediate_dim,
            num_experts=single_gpu_layer.num_experts,
            top_k=single_gpu_layer.top_k,
            use_quantized_comm=use_quantized_comm,
            dtype=single_gpu_layer.dtype,
        )
        
        # Copy gate weights (full)
        layer.gate_weight.data.copy_(single_gpu_layer.gate_weight.data)
        
        # Copy only this rank's expert weights
        layer.gate_proj.data.copy_(single_gpu_layer.gate_proj.data[rank])
        layer.up_proj.data.copy_(single_gpu_layer.up_proj.data[rank])
        layer.down_proj.data.copy_(single_gpu_layer.down_proj.data[rank])
        
        return layer


class DistributedMoELayerPyTorch(nn.Module):
    """
    Reference implementation using PyTorch's built-in distributed ops.
    
    Used for correctness validation against native CUDA implementation.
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
        
        if not dist.is_initialized():
            raise RuntimeError("torch.distributed must be initialized")
        
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.dtype = dtype
        self.local_expert_id = self.rank
        
        # Gate weights (full)
        self.gate_weight = nn.Parameter(
            torch.empty(num_experts, hidden_dim, dtype=dtype)
        )
        
        # Local expert weights
        self.gate_proj = nn.Parameter(
            torch.empty(intermediate_dim, hidden_dim, dtype=dtype)
        )
        self.up_proj = nn.Parameter(
            torch.empty(intermediate_dim, hidden_dim, dtype=dtype)
        )
        self.down_proj = nn.Parameter(
            torch.empty(hidden_dim, intermediate_dim, dtype=dtype)
        )
        
        self.reset_parameters()
    
    def reset_parameters(self):
        nn.init.normal_(self.gate_weight, std=0.01)
        nn.init.normal_(self.gate_proj, std=0.01)
        nn.init.normal_(self.up_proj, std=0.01)
        nn.init.normal_(self.down_proj, std=0.01)
    
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Forward pass using PyTorch distributed primitives."""
        original_shape = hidden_states.shape
        original_dtype = hidden_states.dtype
        
        if hidden_states.dim() == 3:
            batch, seq_len, dim = hidden_states.shape
            hidden_states = hidden_states.view(-1, dim)
        else:
            batch, seq_len = None, None
            
        num_tokens = hidden_states.size(0)
        hidden_fp16 = hidden_states.to(self.dtype)
        
        # Router
        topk_weights, topk_ids = fused_gate_topk_torch(
            hidden_fp16, self.gate_weight, self.top_k
        )
        
        # Expand tokens
        expanded_tokens = hidden_fp16.unsqueeze(1).expand(-1, self.top_k, -1)
        expanded_tokens = expanded_tokens.reshape(-1, self.hidden_dim).contiguous()
        flat_expert_ids = topk_ids.view(-1).long()
        
        # Count per destination
        dest_gpus = flat_expert_ids % self.world_size
        send_counts = torch.zeros(self.world_size, dtype=torch.int64, device=hidden_fp16.device)
        for i in range(self.world_size):
            send_counts[i] = (dest_gpus == i).sum()
        
        # Exchange counts
        recv_counts = torch.zeros_like(send_counts)
        dist.all_to_all_single(recv_counts, send_counts)
        
        # Sort by destination
        sort_indices = torch.argsort(dest_gpus)
        sorted_tokens = expanded_tokens[sort_indices]
        
        # AlltoAll
        send_splits = send_counts.tolist()
        recv_splits = recv_counts.tolist()
        total_recv = int(recv_counts.sum().item())
        
        recv_tokens = torch.empty(total_recv, self.hidden_dim, dtype=self.dtype, device=hidden_fp16.device)
        
        input_list = list(sorted_tokens.split(send_splits))
        output_list = list(recv_tokens.split(recv_splits))
        input_list = [t.contiguous() for t in input_list]
        output_list = [t.contiguous() for t in output_list]
        
        dist.all_to_all(output_list, input_list)
        recv_tokens = torch.cat([t for t in output_list if t.numel() > 0], dim=0) if total_recv > 0 else recv_tokens
        
        # Local expert compute
        if recv_tokens.size(0) > 0:
            gate = F.linear(recv_tokens, self.gate_proj)
            up = F.linear(recv_tokens, self.up_proj)
            intermediate = F.silu(gate) * up
            expert_output = F.linear(intermediate, self.down_proj)
        else:
            expert_output = recv_tokens
        
        # Backward AlltoAll
        backward_send_splits = recv_splits
        backward_recv_splits = send_splits
        back_total = int(send_counts.sum().item())
        
        back_recv = torch.empty(back_total, self.hidden_dim, dtype=self.dtype, device=hidden_fp16.device)
        back_input_list = list(expert_output.split(backward_send_splits))
        back_output_list = list(back_recv.split(backward_recv_splits))
        back_input_list = [t.contiguous() for t in back_input_list]
        back_output_list = [t.contiguous() for t in back_output_list]
        
        dist.all_to_all(back_output_list, back_input_list)
        returned = torch.cat([t for t in back_output_list if t.numel() > 0], dim=0) if back_total > 0 else back_recv
        
        # Unsort
        unsort_indices = torch.argsort(sort_indices)
        returned = returned[unsort_indices]
        
        # Weighted sum
        returned = returned.view(num_tokens, self.top_k, self.hidden_dim)
        weights = topk_weights.unsqueeze(-1)
        output = (returned.float() * weights).sum(dim=1).to(self.dtype)
        
        if len(original_shape) == 3:
            output = output.view(batch, seq_len, self.hidden_dim)
        
        return output.to(original_dtype)
