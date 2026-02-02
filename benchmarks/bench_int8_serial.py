#!/usr/bin/env python3
"""
Phase 3 Benchmark: INT8 vs FP16 Serial AlltoAll
Tests bandwidth reduction from quantization (no overlap).
"""

import os
import time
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
    
    from light_moe.distributed.comm_utils import NativeDistContext
    ctx = NativeDistContext()
    
    # Test config
    num_tokens = 16384
    hidden_dim = 4096
    num_iters = 20
    warmup = 5
    
    tokens = torch.randn(num_tokens, hidden_dim, device='cuda', dtype=torch.float16)
    expert_ids = torch.randint(0, world_size, (num_tokens,), device='cuda', dtype=torch.int64)
    
    if rank == 0:
        print(f"\n{'='*60}")
        print("Phase 3 Benchmark: INT8 vs FP16 Serial AlltoAll")
        print(f"{'='*60}")
        print(f"Tokens: {num_tokens}, Hidden: {hidden_dim}")
        print(f"Data per GPU: {num_tokens * hidden_dim * 2 / 1024 / 1024:.1f} MB (FP16)")
        print(f"                {num_tokens * hidden_dim / 1024 / 1024:.1f} MB (INT8)")
        print(f"{'='*60}\n")
    
    dist.barrier()
    
    # Warmup
    for _ in range(warmup):
        _ = ctx.all_to_all(tokens, expert_ids)
        _ = ctx.all_to_all_quantized(tokens, expert_ids)
        torch.cuda.synchronize()
    
    # Benchmark FP16
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(num_iters):
        _ = ctx.all_to_all(tokens, expert_ids)
        torch.cuda.synchronize()
    fp16_time = (time.perf_counter() - t0) / num_iters * 1000
    
    dist.barrier()
    
    # Benchmark INT8
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(num_iters):
        _ = ctx.all_to_all_quantized(tokens, expert_ids)
        torch.cuda.synchronize()
    int8_time = (time.perf_counter() - t0) / num_iters * 1000
    
    dist.barrier()
    
    if rank == 0:
        print(f"Results:")
        print(f"  FP16 Serial AlltoAll:  {fp16_time:8.2f} ms")
        print(f"  INT8 Serial AlltoAll:  {int8_time:8.2f} ms")
        print()
        
        speedup = fp16_time / int8_time if int8_time > 0 else 0
        saved = (fp16_time - int8_time) / fp16_time * 100 if fp16_time > 0 else 0
        
        print(f"Speedup: {speedup:.2f}x")
        print(f"Time saved: {saved:.1f}%")
        print(f"\n{'='*60}")
    
    dist.destroy_process_group()

if __name__ == '__main__':
    main()
