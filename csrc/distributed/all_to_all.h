#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <nccl.h>
#include <cstdint>

namespace light_moe {
namespace distributed {

// ============================================================================
// Token AlltoAll for MoE Expert Parallelism
// ============================================================================

/**
 * MoE Token AlltoAll: Routes tokens to their assigned expert's GPU
 * 
 * Pipeline:
 * 1. Count tokens per destination GPU
 * 2. Exchange counts (AlltoAll of integers)
 * 3. Compute displacements (prefix sum)
 * 4. Pack tokens by destination
 * 5. AlltoAllv of packed tokens
 * 6. Unpack received tokens
 * 
 * @param local_tokens    Input tokens [num_tokens, hidden_dim]
 * @param expert_ids      Expert assignment for each token [num_tokens]
 * @param recv_tokens     Output buffer (will be allocated)
 * @param recv_count      Output: Number of tokens received
 * @param hidden_dim      Hidden dimension
 * @param num_tokens      Number of local tokens
 * @param num_experts     Total number of experts (= world_size for EP)
 * @param comm            NCCL communicator
 * @param stream          CUDA stream
 */
void moe_token_all_to_all(
    const half* local_tokens,
    const int32_t* expert_ids,
    half** recv_tokens,
    int* recv_count,
    int hidden_dim,
    int num_tokens,
    int num_experts,
    ncclComm_t comm,
    cudaStream_t stream
);

/**
 * Reverse AlltoAll: Send processed tokens back to original GPUs
 * 
 * @param processed_tokens  Processed tokens from local expert [local_count, hidden_dim]
 * @param recv_counts       Counts from forward pass [world_size]
 * @param send_counts       Counts from forward pass [world_size]
 * @param output_tokens     Output buffer [original_count, hidden_dim]
 */
void moe_token_all_to_all_backward(
    const half* processed_tokens,
    const int* recv_counts,
    const int* send_counts,
    half* output_tokens,
    int hidden_dim,
    ncclComm_t comm,
    cudaStream_t stream
);

// ============================================================================
// Helper Kernels
// ============================================================================

/**
 * Count how many tokens go to each expert (destination GPU)
 * Uses atomic add for simplicity
 */
__global__ void count_tokens_per_gpu_kernel(
    const int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ counts,
    int num_tokens,
    int num_gpus
);

/**
 * Compute write positions for each token using atomics
 * Returns the position in the packed buffer where each token should go
 */
__global__ void compute_write_positions_kernel(
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ offsets,
    int32_t* __restrict__ positions,
    int32_t* __restrict__ atomic_counters,
    int num_tokens
);

/**
 * Pack tokens by destination GPU for efficient AlltoAll
 * Vectorized copy for bandwidth efficiency
 */
__global__ void pack_tokens_kernel(
    const half* __restrict__ input,
    const int32_t* __restrict__ positions,
    half* __restrict__ output,
    int num_tokens,
    int hidden_dim
);

/**
 * Store original indices for unpermute after expert computation
 */
__global__ void store_indices_kernel(
    const int32_t* __restrict__ positions,
    int32_t* __restrict__ reverse_indices,
    int num_tokens
);

} // namespace distributed
} // namespace light_moe
