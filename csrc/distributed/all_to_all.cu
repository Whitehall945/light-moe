/**
 * MoE Token AlltoAll Implementation
 * 
 * Implements the token distribution for Expert Parallelism:
 * - Each GPU hosts 1 expert (for 8-GPU, 8-expert setup)
 * - Tokens are routed to their assigned expert's GPU
 * - Uses NCCL AlltoAllv for variable-length communication
 */

#include "all_to_all.h"
#include "nccl_utils.h"
#include "../include/common.h"

#include <cub/cub.cuh>

namespace light_moe {
namespace distributed {

// ============================================================================
// Helper Kernels Implementation
// ============================================================================

__global__ void count_tokens_per_gpu_kernel(
    const int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ counts,
    int num_tokens,
    int num_gpus
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < num_tokens) {
        int expert = expert_ids[tid];
        // Expert ID maps directly to GPU ID in EP mode
        int dest_gpu = expert % num_gpus;
        atomicAdd(&counts[dest_gpu], 1);
    }
}

__global__ void compute_write_positions_kernel(
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ offsets,
    int32_t* __restrict__ positions,
    int32_t* __restrict__ atomic_counters,
    int num_tokens,
    int num_gpus
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < num_tokens) {
        int expert = expert_ids[tid];
        int dest_gpu = expert % num_gpus;
        // Get position within this GPU's segment
        int local_pos = atomicAdd(&atomic_counters[dest_gpu], 1);
        // Absolute position = offset + local position
        positions[tid] = offsets[dest_gpu] + local_pos;
    }
}

__global__ void pack_tokens_kernel(
    const half* __restrict__ input,
    const int32_t* __restrict__ positions,
    half* __restrict__ output,
    int num_tokens,
    int hidden_dim
) {
    int token_idx = blockIdx.x;
    if (token_idx >= num_tokens) return;
    
    int dest_pos = positions[token_idx];
    
    // Vectorized copy (8 halfs = 128 bits = float4)
    const float4* input_f4 = reinterpret_cast<const float4*>(input + token_idx * hidden_dim);
    float4* output_f4 = reinterpret_cast<float4*>(output + dest_pos * hidden_dim);
    
    int vec_count = hidden_dim / 8;  // 8 halfs per float4
    for (int i = threadIdx.x; i < vec_count; i += blockDim.x) {
        output_f4[i] = input_f4[i];
    }
    
    // Handle remainder
    int remainder_start = vec_count * 8;
    for (int i = remainder_start + threadIdx.x; i < hidden_dim; i += blockDim.x) {
        output[dest_pos * hidden_dim + i] = input[token_idx * hidden_dim + i];
    }
}

__global__ void store_indices_kernel(
    const int32_t* __restrict__ positions,
    int32_t* __restrict__ reverse_indices,
    int num_tokens
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < num_tokens) {
        // reverse_indices[new_position] = original_index
        int new_pos = positions[tid];
        reverse_indices[new_pos] = tid;
    }
}

// ============================================================================
// Main AlltoAll Implementation
// ============================================================================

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
) {
    int world_size;
    NCCL_CHECK(ncclCommCount(comm, &world_size));
    
    // ========================================
    // Step 1: Count tokens per destination GPU
    // ========================================
    int32_t* d_send_counts;
    CUDA_CHECK(cudaMallocAsync(&d_send_counts, world_size * sizeof(int32_t), stream));
    CUDA_CHECK(cudaMemsetAsync(d_send_counts, 0, world_size * sizeof(int32_t), stream));
    
    int block_size = 256;
    int grid_size = (num_tokens + block_size - 1) / block_size;
    
    count_tokens_per_gpu_kernel<<<grid_size, block_size, 0, stream>>>(
        expert_ids, d_send_counts, num_tokens, world_size
    );
    
    // ========================================
    // Step 2: Exchange counts via AlltoAll
    // ========================================
    int32_t* d_recv_counts;
    CUDA_CHECK(cudaMallocAsync(&d_recv_counts, world_size * sizeof(int32_t), stream));
    
    all_to_all_counts(d_send_counts, d_recv_counts, comm, stream);
    
    // ========================================
    // Step 3: Compute displacements (prefix sum)
    // ========================================
    int32_t* d_send_displs;
    int32_t* d_recv_displs;
    CUDA_CHECK(cudaMallocAsync(&d_send_displs, (world_size + 1) * sizeof(int32_t), stream));
    CUDA_CHECK(cudaMallocAsync(&d_recv_displs, (world_size + 1) * sizeof(int32_t), stream));
    
    // Exclusive prefix sum for send displacements
    void* d_temp_storage = nullptr;
    size_t temp_storage_bytes = 0;
    cub::DeviceScan::ExclusiveSum(d_temp_storage, temp_storage_bytes,
                                   d_send_counts, d_send_displs, world_size + 1, stream);
    CUDA_CHECK(cudaMallocAsync(&d_temp_storage, temp_storage_bytes, stream));
    // Append 0 at end for total count
    CUDA_CHECK(cudaMemsetAsync(d_send_counts + world_size, 0, sizeof(int32_t), stream));
    cub::DeviceScan::ExclusiveSum(d_temp_storage, temp_storage_bytes,
                                   d_send_counts, d_send_displs, world_size + 1, stream);
    CUDA_CHECK(cudaFreeAsync(d_temp_storage, stream));
    
    // Same for recv displacements
    d_temp_storage = nullptr;
    temp_storage_bytes = 0;
    cub::DeviceScan::ExclusiveSum(d_temp_storage, temp_storage_bytes,
                                   d_recv_counts, d_recv_displs, world_size + 1, stream);
    CUDA_CHECK(cudaMallocAsync(&d_temp_storage, temp_storage_bytes, stream));
    // Need to copy recv_counts and append 0 for prefix sum
    int32_t* d_recv_counts_ext;
    CUDA_CHECK(cudaMallocAsync(&d_recv_counts_ext, (world_size + 1) * sizeof(int32_t), stream));
    CUDA_CHECK(cudaMemcpyAsync(d_recv_counts_ext, d_recv_counts, 
                                world_size * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemsetAsync(d_recv_counts_ext + world_size, 0, sizeof(int32_t), stream));
    cub::DeviceScan::ExclusiveSum(d_temp_storage, temp_storage_bytes,
                                   d_recv_counts_ext, d_recv_displs, world_size + 1, stream);
    CUDA_CHECK(cudaFreeAsync(d_temp_storage, stream));
    
    // Get total recv count (last element of prefix sum)
    int32_t h_total_recv;
    CUDA_CHECK(cudaMemcpyAsync(&h_total_recv, d_recv_displs + world_size, 
                                sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));  // Need this value on host
    *recv_count = h_total_recv;
    
    // ========================================
    // Step 4: Pack tokens by destination
    // ========================================
    half* d_packed_send;
    CUDA_CHECK(cudaMallocAsync(&d_packed_send, num_tokens * hidden_dim * sizeof(half), stream));
    
    int32_t* d_positions;
    int32_t* d_atomic_counters;
    CUDA_CHECK(cudaMallocAsync(&d_positions, num_tokens * sizeof(int32_t), stream));
    CUDA_CHECK(cudaMallocAsync(&d_atomic_counters, world_size * sizeof(int32_t), stream));
    CUDA_CHECK(cudaMemsetAsync(d_atomic_counters, 0, world_size * sizeof(int32_t), stream));
    
    // Compute write positions
    compute_write_positions_kernel<<<grid_size, block_size, 0, stream>>>(
        expert_ids, d_send_displs, d_positions, d_atomic_counters, num_tokens, world_size
    );
    
    // Pack tokens
    pack_tokens_kernel<<<num_tokens, 256, 0, stream>>>(
        local_tokens, d_positions, d_packed_send, num_tokens, hidden_dim
    );
    
    // ========================================
    // Step 5: AlltoAllv of packed tokens
    // ========================================
    CUDA_CHECK(cudaMallocAsync(recv_tokens, h_total_recv * hidden_dim * sizeof(half), stream));
    
    // Need host copies of counts and displacements for NCCL
    // (NCCL requires host-side arrays for counts)
    std::vector<int> h_send_counts(world_size);
    std::vector<int> h_recv_counts(world_size);
    std::vector<int> h_send_displs(world_size);
    std::vector<int> h_recv_displs(world_size);
    
    CUDA_CHECK(cudaMemcpyAsync(h_send_counts.data(), d_send_counts, 
                                world_size * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_recv_counts.data(), d_recv_counts, 
                                world_size * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_send_displs.data(), d_send_displs, 
                                world_size * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_recv_displs.data(), d_recv_displs, 
                                world_size * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    
    // Scale displacements and counts by hidden_dim for byte-level addressing
    for (int i = 0; i < world_size; i++) {
        h_send_counts[i] *= hidden_dim;
        h_recv_counts[i] *= hidden_dim;
        h_send_displs[i] *= hidden_dim;
        h_recv_displs[i] *= hidden_dim;
    }
    
    all_to_allv(
        d_packed_send,
        h_send_counts.data(),
        h_send_displs.data(),
        *recv_tokens,
        h_recv_counts.data(),
        h_recv_displs.data(),
        sizeof(half),
        ncclFloat16,
        comm,
        stream
    );
    
    // ========================================
    // Cleanup
    // ========================================
    CUDA_CHECK(cudaFreeAsync(d_send_counts, stream));
    CUDA_CHECK(cudaFreeAsync(d_recv_counts, stream));
    CUDA_CHECK(cudaFreeAsync(d_recv_counts_ext, stream));
    CUDA_CHECK(cudaFreeAsync(d_send_displs, stream));
    CUDA_CHECK(cudaFreeAsync(d_recv_displs, stream));
    CUDA_CHECK(cudaFreeAsync(d_packed_send, stream));
    CUDA_CHECK(cudaFreeAsync(d_positions, stream));
    CUDA_CHECK(cudaFreeAsync(d_atomic_counters, stream));
    
    CUDA_CHECK(cudaGetLastError());
}

void moe_token_all_to_all_backward(
    const half* processed_tokens,
    const int* recv_counts,   // These are send_counts from forward
    const int* send_counts,   // These are recv_counts from forward
    half* output_tokens,
    int hidden_dim,
    ncclComm_t comm,
    cudaStream_t stream
) {
    int world_size;
    NCCL_CHECK(ncclCommCount(comm, &world_size));
    
    // Compute displacements
    std::vector<int> send_displs(world_size, 0);
    std::vector<int> recv_displs(world_size, 0);
    
    for (int i = 1; i < world_size; i++) {
        send_displs[i] = send_displs[i-1] + recv_counts[i-1] * hidden_dim;
        recv_displs[i] = recv_displs[i-1] + send_counts[i-1] * hidden_dim;
    }
    
    // Scale counts
    std::vector<int> scaled_send(world_size);
    std::vector<int> scaled_recv(world_size);
    for (int i = 0; i < world_size; i++) {
        scaled_send[i] = recv_counts[i] * hidden_dim;  // Swap for backward
        scaled_recv[i] = send_counts[i] * hidden_dim;
    }
    
    all_to_allv(
        processed_tokens,
        scaled_send.data(),
        send_displs.data(),
        output_tokens,
        scaled_recv.data(),
        recv_displs.data(),
        sizeof(half),
        ncclFloat16,
        comm,
        stream
    );
}

} // namespace distributed
} // namespace light_moe
