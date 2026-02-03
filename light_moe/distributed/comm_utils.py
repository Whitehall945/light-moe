"""
Communication utilities for Expert Parallelism

Provides:
- Expert parallel group management
- NCCL communicator wrapper for PyTorch integration
"""

import torch
import torch.distributed as dist
from typing import Optional

# Global expert parallel group
_EXPERT_PARALLEL_GROUP: Optional[dist.ProcessGroup] = None
_EXPERT_PARALLEL_RANK: int = 0
_EXPERT_PARALLEL_WORLD_SIZE: int = 1


def init_expert_parallel_group(
    world_size: Optional[int] = None,
    rank: Optional[int] = None,
    backend: str = 'nccl'
) -> dist.ProcessGroup:
    """
    Initialize expert parallel process group.
    
    For 8-expert, 8-GPU setup, all GPUs are in the same EP group.
    
    Args:
        world_size: Total number of GPUs (default: from env)
        rank: This GPU's rank (default: from env)
        backend: Communication backend ('nccl' recommended)
    
    Returns:
        PyTorch ProcessGroup for expert parallelism
    """
    global _EXPERT_PARALLEL_GROUP, _EXPERT_PARALLEL_RANK, _EXPERT_PARALLEL_WORLD_SIZE
    
    if not dist.is_initialized():
        dist.init_process_group(backend=backend)
    
    if world_size is None:
        world_size = dist.get_world_size()
    if rank is None:
        rank = dist.get_rank()
    
    # For simple EP: all GPUs in one group
    # Each GPU hosts one expert (GPU i hosts expert i)
    ranks = list(range(world_size))
    _EXPERT_PARALLEL_GROUP = dist.new_group(ranks, backend=backend)
    _EXPERT_PARALLEL_RANK = rank
    _EXPERT_PARALLEL_WORLD_SIZE = world_size
    
    return _EXPERT_PARALLEL_GROUP


def get_expert_parallel_group() -> dist.ProcessGroup:
    """Get the expert parallel process group."""
    global _EXPERT_PARALLEL_GROUP
    if _EXPERT_PARALLEL_GROUP is None:
        raise RuntimeError("Expert parallel group not initialized. Call init_expert_parallel_group() first.")
    return _EXPERT_PARALLEL_GROUP


def get_expert_parallel_rank() -> int:
    """Get rank within expert parallel group."""
    global _EXPERT_PARALLEL_RANK
    return _EXPERT_PARALLEL_RANK


def get_expert_parallel_world_size() -> int:
    """Get world size of expert parallel group."""
    global _EXPERT_PARALLEL_WORLD_SIZE
    return _EXPERT_PARALLEL_WORLD_SIZE


def all_to_all_tokens(
    tokens: torch.Tensor,
    expert_ids: torch.Tensor,
    group: Optional[dist.ProcessGroup] = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    AlltoAll token distribution for Expert Parallelism.
    
    Routes tokens to their assigned expert's GPU.
    
    Args:
        tokens: Input tokens [num_tokens, hidden_dim]
        expert_ids: Expert assignment [num_tokens]
        group: Expert parallel group (default: global EP group)
    
    Returns:
        recv_tokens: Tokens received from all GPUs [recv_count, hidden_dim]
        send_counts: Number of tokens sent to each GPU [world_size]
        recv_counts: Number of tokens received from each GPU [world_size]
    """
    if group is None:
        group = get_expert_parallel_group()
    
    world_size = dist.get_world_size(group)
    rank = dist.get_rank(group)
    
    # Count tokens per destination GPU
    # Expert ID maps to GPU ID in EP mode
    dest_gpus = expert_ids % world_size
    send_counts = torch.zeros(world_size, dtype=torch.int64, device=tokens.device)
    for i in range(world_size):
        send_counts[i] = (dest_gpus == i).sum()
    
    # Exchange counts
    recv_counts = torch.zeros(world_size, dtype=torch.int64, device=tokens.device)
    dist.all_to_all_single(recv_counts, send_counts, group=group)
    
    # Sort tokens by destination
    sort_indices = torch.argsort(dest_gpus)
    sorted_tokens = tokens[sort_indices]
    
    # Prepare AlltoAll buffers
    send_splits = send_counts.tolist()
    recv_splits = recv_counts.tolist()
    
    total_recv = int(recv_counts.sum().item())
    recv_tokens = torch.empty(total_recv, tokens.size(1), dtype=tokens.dtype, device=tokens.device)
    
    # AlltoAll tokens
    input_list = list(sorted_tokens.split(send_splits))
    output_list = list(recv_tokens.split(recv_splits))
    
    # Ensure all tensors are contiguous
    input_list = [t.contiguous() if t.numel() > 0 else t for t in input_list]
    output_list = [t.contiguous() if t.numel() > 0 else t for t in output_list]
    
    dist.all_to_all(output_list, input_list, group=group)
    
    # Concatenate outputs
    recv_tokens = torch.cat([t for t in output_list if t.numel() > 0], dim=0) if total_recv > 0 else recv_tokens
    
    return recv_tokens, send_counts, recv_counts


def all_to_all_tokens_backward(
    processed_tokens: torch.Tensor,
    send_counts: torch.Tensor,  # Original send counts (now recv)
    recv_counts: torch.Tensor,  # Original recv counts (now send)
    group: Optional[dist.ProcessGroup] = None
) -> torch.Tensor:
    """
    Reverse AlltoAll: Return processed tokens to original GPUs.
    
    Args:
        processed_tokens: Tokens after expert computation
        send_counts: send_counts from forward pass
        recv_counts: recv_counts from forward pass
    
    Returns:
        Tokens in original order
    """
    if group is None:
        group = get_expert_parallel_group()
    
    # Swap send/recv for backward
    send_splits = recv_counts.tolist()  # What we received is what we send back
    recv_splits = send_counts.tolist()  # What we sent is what we receive back
    
    total_recv = int(send_counts.sum().item())
    output_tokens = torch.empty(total_recv, processed_tokens.size(1), 
                                 dtype=processed_tokens.dtype, device=processed_tokens.device)
    
    input_list = list(processed_tokens.split(send_splits))
    output_list = list(output_tokens.split(recv_splits))
    
    input_list = [t.contiguous() if t.numel() > 0 else t for t in input_list]
    output_list = [t.contiguous() if t.numel() > 0 else t for t in output_list]
    
    dist.all_to_all(output_list, input_list, group=group)
    
    output_tokens = torch.cat([t for t in output_list if t.numel() > 0], dim=0) if total_recv > 0 else output_tokens
    
    return output_tokens


def get_nccl_comm_from_group(group: dist.ProcessGroup):
    """
    Extract NCCL communicator handle from PyTorch ProcessGroup.
    
    This is needed for calling custom CUDA kernels that use NCCL directly.
    """
    # PyTorch internal API - may change between versions
    try:
        nccl_comm = dist.distributed_c10d._get_default_group()._get_backend(group)._get_comm()
        return nccl_comm
    except Exception:
        # Fallback: return None and use PyTorch's all_to_all instead
        return None


# ============================================================================
# Native CUDA Implementation (Option B - Self-managed NCCL)
# ============================================================================

class NativeDistContext:
    """
    Native distributed context using hand-written CUDA operators.
    
    Uses torch.distributed for control plane (ID exchange),
    but native NCCL calls for data plane (better for overlap/quantization).
    
    Usage:
        # Initialize (must be called by all ranks)
        ctx = NativeDistContext()
        
        # AlltoAll tokens
        recv_tokens = ctx.all_to_all(tokens, expert_ids)
        
        # Note: Don't delete ctx - it's a singleton now
    """
    
    _instance = None  # Singleton instance
    
    def __new__(cls):
        """Create singleton instance."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        """Initialize native distributed context (only once)."""
        if self._initialized:
            return
        
        from light_moe._C import DistContext, get_nccl_unique_id
        
        if not dist.is_initialized():
            raise RuntimeError("torch.distributed must be initialized first")
        
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        
        # Create C++ context
        self._ctx = DistContext(self.rank, self.world_size)
        
        # Exchange NCCL unique ID using PyTorch's control plane
        if self.rank == 0:
            uid = get_nccl_unique_id()
        else:
            uid = None
        
        # Broadcast ID to all ranks
        obj_list = [uid]
        dist.broadcast_object_list(obj_list, src=0)
        uid = obj_list[0]
        
        # Initialize NCCL communicator in C++ layer
        self._ctx.init(uid)
        
        self._initialized = True
        
        if self.rank == 0:
            print(f"[NativeDistContext] Initialized with world_size={self.world_size}")
    
    def all_to_all(
        self, 
        tokens: torch.Tensor, 
        expert_ids: torch.Tensor
    ) -> torch.Tensor:
        """
        AlltoAll token distribution using native CUDA implementation.
        
        Args:
            tokens: [num_tokens, hidden_dim] (float16)
            expert_ids: [num_tokens] (int64) - expert assignment
            
        Returns:
            recv_tokens: [recv_count, hidden_dim] (float16)
        """
        from light_moe._C import moe_all_to_all
        return moe_all_to_all(tokens, expert_ids, self._ctx)
    
    def get_counts(
        self, 
        expert_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Get send/recv token counts for AlltoAll.
        
        Args:
            expert_ids: [num_tokens] (int64)
            
        Returns:
            (send_counts, recv_counts), each [world_size] (int32)
        """
        from light_moe._C import get_all_to_all_counts
        return get_all_to_all_counts(expert_ids, self._ctx)
    
    def is_initialized(self) -> bool:
        """Check if context is initialized."""
        return self._ctx.is_initialized()
    
    def all_to_all_quantized(
        self,
        tokens: torch.Tensor,
        expert_ids: torch.Tensor
    ) -> torch.Tensor:
        """
        INT8 Quantized AlltoAll for 2x bandwidth reduction.
        
        Flow: FP16 → INT8 (quantize) → communicate → INT8 → FP16 (dequantize)
        
        Args:
            tokens: [num_tokens, hidden_dim] (float16)
            expert_ids: [num_tokens] (int64) - expert assignments
            
        Returns:
            recv_tokens: [recv_count, hidden_dim] (float16, dequantized)
        """
        from light_moe._C import moe_all_to_all_quantized
        return moe_all_to_all_quantized(tokens, expert_ids, self._ctx)
