#pragma once

#include <torch/extension.h>

namespace light_moe {

/**
 * Permute tokens based on expert assignments
 * 
 * Reorders tokens so that tokens assigned to the same expert are contiguous.
 * This enables efficient Grouped GEMM execution.
 * 
 * @param hidden_states [num_tokens, hidden_dim] - Input hidden states
 * @param expert_indices [num_tokens, top_k] - Expert assignments from TopK
 * @param num_experts Total number of experts
 * @return tuple of:
 *   - permuted_states [num_tokens * top_k, hidden_dim]
 *   - sorted_indices [num_tokens * top_k] - Original token indices for unpermute
 *   - expert_offsets [num_experts + 1] - Start/end offsets for each expert
 */
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> permute_tokens(
    const torch::Tensor& hidden_states,
    const torch::Tensor& expert_indices,
    int num_experts
);

/**
 * Unpermute tokens back to original order
 * 
 * @param permuted_states [num_tokens * top_k, hidden_dim]
 * @param sorted_indices [num_tokens * top_k]
 * @param topk_weights [num_tokens, top_k]
 * @param num_tokens Original number of tokens
 * @return output [num_tokens, hidden_dim] - Weighted sum of expert outputs
 */
torch::Tensor unpermute_tokens(
    const torch::Tensor& permuted_states,
    const torch::Tensor& sorted_indices,
    const torch::Tensor& topk_weights,
    int num_tokens
);

// CUDA kernel launchers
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
);

void unpermute_tokens_cuda(
    const half* permuted_states,
    const int32_t* sorted_indices,
    const float* topk_weights,
    half* output,
    int num_tokens,
    int hidden_dim,
    int top_k,
    cudaStream_t stream
);

} // namespace light_moe
