"""
Light-MoE Distributed Module
Expert Parallelism utilities for multi-GPU MoE inference
"""

from .comm_utils import (
    init_expert_parallel_group,
    get_expert_parallel_group,
    get_expert_parallel_rank,
    get_expert_parallel_world_size,
)

__all__ = [
    'init_expert_parallel_group',
    'get_expert_parallel_group',
    'get_expert_parallel_rank',
    'get_expert_parallel_world_size',
]
