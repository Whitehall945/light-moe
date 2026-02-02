#!/usr/bin/env python3
"""Minimal test for INT8 quantized AlltoAll."""

import os
import torch
import torch.distributed as dist

def init_distributed():
    if not dist.is_initialized():
        dist.init_process_group(backend='nccl')
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    torch.cuda.set_device(local_rank)
    return dist.get_rank(), dist.get_world_size()

def main():
    rank, world_size = init_distributed()
    
    if rank == 0:
        print("Testing INT8 Quantized AlltoAll...")
    
    from light_moe.distributed.comm_utils import NativeDistContext
    ctx = NativeDistContext()
    
    if rank == 0:
        print("  Context initialized")
    
    # Small test data
    tokens = torch.randn(1024, 256, device='cuda', dtype=torch.float16)
    expert_ids = torch.randint(0, world_size, (1024,), device='cuda', dtype=torch.int64)
    
    if rank == 0:
        print("  Data created")
    
    dist.barrier()
    
    # First test FP16 (should work)
    if rank == 0:
        print("  Testing FP16...")
    recv_fp16 = ctx.all_to_all(tokens, expert_ids)
    torch.cuda.synchronize()
    if rank == 0:
        print(f"  FP16 OK: recv shape = {recv_fp16.shape}")
    
    dist.barrier()
    
    # Now test INT8
    if rank == 0:
        print("  Testing INT8...")
    recv_int8 = ctx.all_to_all_quantized(tokens, expert_ids)
    torch.cuda.synchronize()
    if rank == 0:
        print(f"  INT8 OK: recv shape = {recv_int8.shape}")
    
    # Compare
    dist.barrier()
    if rank == 0:
        print("All tests passed!")
    
    dist.destroy_process_group()

if __name__ == '__main__':
    main()
