#pragma once

#include <torch/extension.h>
#include <vector>

namespace light_moe {

/**
 * Fused Gate + TopK operation for MoE routing
 * 
 * This kernel fuses the following operations:
 * 1. Gate projection: gate_logits = hidden_states @ gate_weight.T
 * 2. Softmax: gate_probs = softmax(gate_logits)
 * 3. TopK selection: topk_weights, topk_indices = topk(gate_probs, k)
 * 4. Normalization: topk_weights = topk_weights / sum(topk_weights)
 * 
 * @param hidden_states [num_tokens, hidden_dim] - Input hidden states
 * @param gate_weight [num_experts, hidden_dim] - Gate projection weights
 * @param top_k Number of experts to select
 * @return tuple of (topk_weights [num_tokens, top_k], topk_indices [num_tokens, top_k])
 */
std::tuple<torch::Tensor, torch::Tensor> fused_gate_topk(
    const torch::Tensor& hidden_states,
    const torch::Tensor& gate_weight,
    int top_k
);

} // namespace light_moe
