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
