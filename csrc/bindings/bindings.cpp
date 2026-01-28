/**
 * Python bindings for Light-MoE CUDA kernels
 */

#include <pybind11/pybind11.h>
#include <torch/extension.h>

#include "fused_gate_topk.h"
#include "permute.h"

namespace py = pybind11;

PYBIND11_MODULE(_C, m) {
    m.doc() = "Light-MoE CUDA kernels";
    
    // Fused Gate + TopK
    m.def("fused_gate_topk", &light_moe::fused_gate_topk,
          py::arg("hidden_states"),
          py::arg("gate_weight"),
          py::arg("top_k"),
          R"doc(
          Fused Gate + TopK operation for MoE routing.
          
          Args:
              hidden_states: Input tensor of shape [num_tokens, hidden_dim] or 
                           [batch, seq_len, hidden_dim], dtype=float16
              gate_weight: Gate projection weights [num_experts, hidden_dim], dtype=float16
              top_k: Number of experts to select
              
          Returns:
              Tuple of:
                - topk_weights: [num_tokens, top_k], dtype=float32
                - topk_indices: [num_tokens, top_k], dtype=int32
          )doc");
    
    // Token Permute
    m.def("permute_tokens", &light_moe::permute_tokens,
          py::arg("hidden_states"),
          py::arg("expert_indices"),
          py::arg("num_experts"),
          R"doc(
          Permute tokens by expert assignments for Grouped GEMM.
          
          Args:
              hidden_states: [num_tokens, hidden_dim], dtype=float16
              expert_indices: [num_tokens, top_k], dtype=int32
              num_experts: Total number of experts
              
          Returns:
              Tuple of:
                - permuted_states: [num_tokens * top_k, hidden_dim]
                - sorted_indices: [num_tokens * top_k]
                - expert_offsets: [num_experts + 1]
          )doc");
    
    // Token Unpermute
    m.def("unpermute_tokens", &light_moe::unpermute_tokens,
          py::arg("permuted_states"),
          py::arg("sorted_indices"),
          py::arg("topk_weights"),
          py::arg("num_tokens"),
          R"doc(
          Unpermute tokens and apply weighted sum.
          
          Args:
              permuted_states: [num_tokens * top_k, hidden_dim], dtype=float16
              sorted_indices: [num_tokens * top_k], dtype=int32
              topk_weights: [num_tokens, top_k], dtype=float32
              num_tokens: Original number of tokens
              
          Returns:
              output: [num_tokens, hidden_dim], dtype=float16
          )doc");
}
