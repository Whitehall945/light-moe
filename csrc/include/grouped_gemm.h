#pragma once

#include <torch/extension.h>
#include <vector>

namespace light_moe {

/**
 * Grouped GEMM for MoE Expert FFN computation
 * 
 * Performs batched matrix multiplications where each group corresponds
 * to one expert processing its assigned tokens.
 * 
 * For SwiGLU FFN: output = (gate * up) * down
 * This kernel handles the grouped GEMM portion.
 * 
 * @param input [total_tokens, hidden_dim] - Permuted input tokens
 * @param weights [num_experts, out_features, in_features] - Expert weights
 * @param expert_offsets [num_experts + 1] - Start/end offsets for each expert
 * @return output [total_tokens, out_features]
 */
torch::Tensor grouped_gemm(
    const torch::Tensor& input,
    const torch::Tensor& weights,
    const torch::Tensor& expert_offsets
);

/**
 * Grouped GEMM with SwiGLU activation fused
 * 
 * Computes: output = SwiGLU(input @ W_gate, input @ W_up) @ W_down
 * All GEMMs are performed per-expert using the token groupings.
 * 
 * @param input [total_tokens, hidden_dim] - Permuted input tokens
 * @param gate_weights [num_experts, intermediate_dim, hidden_dim]
 * @param up_weights [num_experts, intermediate_dim, hidden_dim]
 * @param down_weights [num_experts, hidden_dim, intermediate_dim]
 * @param expert_offsets [num_experts + 1] - Token offsets per expert
 * @return output [total_tokens, hidden_dim]
 */
torch::Tensor grouped_gemm_swiglu(
    const torch::Tensor& input,
    const torch::Tensor& gate_weights,
    const torch::Tensor& up_weights,
    const torch::Tensor& down_weights,
    const torch::Tensor& expert_offsets
);

/**
 * Grouped GEMM + SwiGLU with PACKED gate+up weights (RECOMMENDED)
 * 
 * Industry-standard approach: Pack Wgate and Wup into a single tensor
 * for true X-read-once GEMM. Used by vLLM, Megatron-LM, TensorRT-LLM.
 * 
 * Pack weights with: gate_up_weights = torch.cat([gate_weights, up_weights], dim=1)
 * 
 * @param input [total_tokens, hidden_dim] - Permuted input tokens
 * @param gate_up_weights [num_experts, 2*intermediate_dim, hidden_dim] - PACKED!
 * @param down_weights [num_experts, hidden_dim, intermediate_dim]
 * @param expert_offsets [num_experts + 1] - Token offsets per expert
 * @return output [total_tokens, hidden_dim]
 */
torch::Tensor grouped_gemm_swiglu_packed(
    const torch::Tensor& input,
    const torch::Tensor& gate_up_weights,
    const torch::Tensor& down_weights,
    const torch::Tensor& expert_offsets
);

} // namespace light_moe

