/**
 * Token Permute/Unpermute Kernels
 * 
 * These kernels efficiently reorder tokens based on expert assignments:
 * - permute_tokens: Groups tokens by their assigned experts
 * - unpermute_tokens: Restores original order and applies weighted sum
 * 
 * This is critical for efficient Grouped GEMM execution where each
 * expert processes a contiguous batch of tokens.
 */

#include <cooperative_groups.h>
#include <cub/cub.cuh>

#include "permute.h"
#include "common.h"

#include <ATen/cuda/CUDAContext.h>

namespace cg = cooperative_groups;

namespace light_moe {

constexpr int PERMUTE_BLOCK_SIZE = 256;

/**
 * Count tokens per expert kernel
 * Uses atomic operations to build histogram
 */
__global__ void count_tokens_per_expert_kernel(
    const int32_t* __restrict__ expert_indices,  // [num_tokens, top_k]
    int32_t* __restrict__ expert_counts,         // [num_experts]
    int num_tokens,
    int top_k,
    int num_experts
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_tokens * top_k;
    
    if (tid < total) {
        int expert = expert_indices[tid];
        // Bounds check - skip if expert ID is invalid
        if (expert >= 0 && expert < num_experts) {
            atomicAdd(&expert_counts[expert], 1);
        }
    }
}

/**
 * Permute tokens kernel
 * 
 * Two-pass algorithm:
 * 1. First pass: count tokens per expert (done separately)
 * 2. Second pass: place tokens at correct positions using atomic increment
 */
__global__ void permute_tokens_kernel(
    const half* __restrict__ hidden_states,      // [num_tokens, hidden_dim]
    const int32_t* __restrict__ expert_indices,  // [num_tokens, top_k]
    half* __restrict__ permuted_states,          // [num_tokens * top_k, hidden_dim]
    int32_t* __restrict__ sorted_indices,        // [num_tokens * top_k]
    int32_t* __restrict__ expert_offsets,        // [num_experts]
    int num_tokens,
    int hidden_dim,
    int top_k,
    int num_experts,
    int max_output_tokens
) {
    int token_idx = blockIdx.x;
    int k_idx = blockIdx.y;
    
    if (token_idx >= num_tokens || k_idx >= top_k) return;
    
    // Get expert assignment for this token-k pair
    int expert = expert_indices[token_idx * top_k + k_idx];
    
    // Bounds check on expert
    if (expert < 0 || expert >= num_experts) return;
    
    // Atomically get position for this token in the expert's batch
    int pos = atomicAdd(&expert_offsets[expert], 1);
    
    // Bounds check on pos before writing
    if (pos < 0 || pos >= max_output_tokens) return;
    
    // Copy hidden state to permuted position
    // Each thread in block handles part of hidden_dim
    for (int d = threadIdx.x; d < hidden_dim; d += blockDim.x) {
        permuted_states[pos * hidden_dim + d] = hidden_states[token_idx * hidden_dim + d];
    }
    
    // Store original index for unpermute (only one thread per token-k pair)
    if (threadIdx.x == 0) {
        sorted_indices[pos] = token_idx * top_k + k_idx;
    }
}

/**
 * Unpermute and weighted sum kernel
 * 
 * Each thread block handles one output token, accumulating
 * contributions from its top_k expert outputs.
 */
__global__ void unpermute_tokens_kernel(
    const half* __restrict__ permuted_states,    // [num_tokens * top_k, hidden_dim]
    const int32_t* __restrict__ sorted_indices,  // [num_tokens * top_k]
    const float* __restrict__ topk_weights,      // [num_tokens, top_k]
    half* __restrict__ output,                   // [num_tokens, hidden_dim]
    int num_tokens,
    int hidden_dim,
    int top_k
) {
    extern __shared__ float smem_accum[];
    
    int token_idx = blockIdx.x;
    if (token_idx >= num_tokens) return;
    
    // Zero accumulator in shared memory
    for (int d = threadIdx.x; d < hidden_dim; d += blockDim.x) {
        smem_accum[d] = 0.0f;
    }
    __syncthreads();
    
    // Search for this token's entries in sorted_indices
    // This is O(total) but can be optimized with inverse permutation
    int total = num_tokens * top_k;
    
    for (int i = 0; i < total; i++) {
        int orig_idx = sorted_indices[i];
        int orig_token = orig_idx / top_k;
        int orig_k = orig_idx % top_k;
        
        if (orig_token == token_idx) {
            float weight = topk_weights[token_idx * top_k + orig_k];
            
            for (int d = threadIdx.x; d < hidden_dim; d += blockDim.x) {
                float val = __half2float(permuted_states[i * hidden_dim + d]);
                atomicAdd(&smem_accum[d], val * weight);
            }
        }
    }
    
    __syncthreads();
    
    // Write output
    for (int d = threadIdx.x; d < hidden_dim; d += blockDim.x) {
        output[token_idx * hidden_dim + d] = __float2half(smem_accum[d]);
    }
}

// CUDA launcher
void permute_tokens_cuda(
    const half* hidden_states,
    const int32_t* expert_indices,
    half* permuted_states,
    int32_t* sorted_indices,
    int32_t* expert_offsets,
    int num_tokens,
    int hidden_dim,
    int num_experts,
    int top_k,
    cudaStream_t stream
) {
    // Step 1: Zero expert offsets
    CUDA_CHECK(cudaMemsetAsync(expert_offsets, 0, (num_experts + 1) * sizeof(int32_t), stream));
    
    // Step 2: Count tokens per expert
    int count_blocks = (num_tokens * top_k + PERMUTE_BLOCK_SIZE - 1) / PERMUTE_BLOCK_SIZE;
    count_tokens_per_expert_kernel<<<count_blocks, PERMUTE_BLOCK_SIZE, 0, stream>>>(
        expert_indices, expert_offsets, num_tokens, top_k, num_experts
    );
    
    // Step 3: Compute exclusive prefix sum to get starting offsets
    int32_t* temp_offsets;
    CUDA_CHECK(cudaMallocAsync(&temp_offsets, (num_experts + 1) * sizeof(int32_t), stream));
    
    // Use CUB's DeviceScan for prefix sum
    void* d_temp_storage = nullptr;
    size_t temp_storage_bytes = 0;
    cub::DeviceScan::ExclusiveSum(
        d_temp_storage, temp_storage_bytes,
        expert_offsets, expert_offsets, num_experts + 1, stream
    );
    
    // Allocate temporary storage
    CUDA_CHECK(cudaMallocAsync(&d_temp_storage, temp_storage_bytes, stream));
    
    // Run exclusive prefix sum (in-place on expert_offsets)
    cub::DeviceScan::ExclusiveSum(
        d_temp_storage, temp_storage_bytes,
        expert_offsets, expert_offsets, num_experts + 1, stream
    );
    
    CUDA_CHECK(cudaFreeAsync(d_temp_storage, stream));
    
    // Copy prefix sum offsets to temp_offsets for atomic counter use
    CUDA_CHECK(cudaMemcpyAsync(temp_offsets, expert_offsets, 
                                num_experts * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
    
    // Step 4: Permute tokens
    int max_output_tokens = num_tokens * top_k;
    dim3 permute_grid(num_tokens, top_k);
    permute_tokens_kernel<<<permute_grid, PERMUTE_BLOCK_SIZE, 0, stream>>>(
        hidden_states, expert_indices, permuted_states, sorted_indices, temp_offsets,
        num_tokens, hidden_dim, top_k, num_experts, max_output_tokens
    );
    
    CUDA_CHECK(cudaFreeAsync(temp_offsets, stream));
    CUDA_CHECK(cudaGetLastError());
}

void unpermute_tokens_cuda(
    const half* permuted_states,
    const int32_t* sorted_indices,
    const float* topk_weights,
    half* output,
    int num_tokens,
    int hidden_dim,
    int top_k,
    cudaStream_t stream
) {
    size_t smem_size = hidden_dim * sizeof(float);
    
    unpermute_tokens_kernel<<<num_tokens, PERMUTE_BLOCK_SIZE, smem_size, stream>>>(
        permuted_states, sorted_indices, topk_weights, output,
        num_tokens, hidden_dim, top_k
    );
    
    CUDA_CHECK(cudaGetLastError());
}

// PyTorch interface
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> permute_tokens(
    const torch::Tensor& hidden_states,
    const torch::Tensor& expert_indices,
    int num_experts
) {
    TORCH_CHECK(hidden_states.is_cuda(), "hidden_states must be on CUDA");
    TORCH_CHECK(expert_indices.is_cuda(), "expert_indices must be on CUDA");
    TORCH_CHECK(hidden_states.dtype() == torch::kFloat16, "hidden_states must be float16");
    TORCH_CHECK(expert_indices.dtype() == torch::kInt32, "expert_indices must be int32");
    
    int num_tokens = hidden_states.size(0);
    int hidden_dim = hidden_states.size(1);
    int top_k = expert_indices.size(1);
    
    auto options_f16 = torch::TensorOptions().dtype(torch::kFloat16).device(hidden_states.device());
    auto options_i32 = torch::TensorOptions().dtype(torch::kInt32).device(hidden_states.device());
    
    auto permuted_states = torch::empty({num_tokens * top_k, hidden_dim}, options_f16);
    auto sorted_indices = torch::empty({num_tokens * top_k}, options_i32);
    auto expert_offsets = torch::empty({num_experts + 1}, options_i32);
    
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    
    permute_tokens_cuda(
        reinterpret_cast<const half*>(hidden_states.data_ptr<at::Half>()),
        expert_indices.data_ptr<int32_t>(),
        reinterpret_cast<half*>(permuted_states.data_ptr<at::Half>()),
        sorted_indices.data_ptr<int32_t>(),
        expert_offsets.data_ptr<int32_t>(),
        num_tokens,
        hidden_dim,
        num_experts,
        top_k,
        stream
    );
    
    return std::make_tuple(permuted_states, sorted_indices, expert_offsets);
}

torch::Tensor unpermute_tokens(
    const torch::Tensor& permuted_states,
    const torch::Tensor& sorted_indices,
    const torch::Tensor& topk_weights,
    int num_tokens
) {
    TORCH_CHECK(permuted_states.is_cuda(), "permuted_states must be on CUDA");
    TORCH_CHECK(sorted_indices.is_cuda(), "sorted_indices must be on CUDA");
    TORCH_CHECK(topk_weights.is_cuda(), "topk_weights must be on CUDA");
    
    int hidden_dim = permuted_states.size(1);
    int top_k = topk_weights.size(1);
    
    auto output = torch::empty({num_tokens, hidden_dim}, permuted_states.options());
    
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    
    unpermute_tokens_cuda(
        reinterpret_cast<const half*>(permuted_states.data_ptr<at::Half>()),
        sorted_indices.data_ptr<int32_t>(),
        topk_weights.data_ptr<float>(),
        reinterpret_cast<half*>(output.data_ptr<at::Half>()),
        num_tokens,
        hidden_dim,
        top_k,
        stream
    );
    
    return output;
}

} // namespace light_moe
