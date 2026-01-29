/**
 * Python bindings for Light-MoE CUDA kernels
 */

#include <pybind11/pybind11.h>
#include <torch/extension.h>

#include "fused_gate_topk.h"
#include "permute.h"
#include "grouped_gemm.h"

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
    
    // Grouped GEMM
    m.def("grouped_gemm", &light_moe::grouped_gemm,
          py::arg("input"),
          py::arg("weights"),
          py::arg("expert_offsets"),
          R"doc(
          Grouped GEMM for Expert FFN computation.
          
          Args:
              input: [total_tokens, in_features], dtype=float16
              weights: [num_experts, out_features, in_features], dtype=float16
              expert_offsets: [num_experts + 1], dtype=int32
              
          Returns:
              output: [total_tokens, out_features], dtype=float16
          )doc");
    
    // Grouped GEMM with SwiGLU
    m.def("grouped_gemm_swiglu", &light_moe::grouped_gemm_swiglu,
          py::arg("input"),
          py::arg("gate_weights"),
          py::arg("up_weights"),
          py::arg("down_weights"),
          py::arg("expert_offsets"),
          R"doc(
          Fused Grouped GEMM with SwiGLU activation for Expert FFN.
          
          Computes: output = SwiGLU(input @ gate, input @ up) @ down
          
          Args:
              input: [total_tokens, hidden_dim], dtype=float16
              gate_weights: [num_experts, intermediate_dim, hidden_dim], dtype=float16
              up_weights: [num_experts, intermediate_dim, hidden_dim], dtype=float16
              down_weights: [num_experts, hidden_dim, intermediate_dim], dtype=float16
              expert_offsets: [num_experts + 1], dtype=int32
              
          Returns:
              output: [total_tokens, hidden_dim], dtype=float16
          )doc");
    
    // Grouped GEMM with SwiGLU - PACKED weights (RECOMMENDED)
    m.def("grouped_gemm_swiglu_packed", &light_moe::grouped_gemm_swiglu_packed,
          py::arg("input"),
          py::arg("gate_up_weights"),
          py::arg("down_weights"),
          py::arg("expert_offsets"),
          R"doc(
          Optimized Grouped GEMM + SwiGLU with PACKED gate+up weights.
          
          Industry-standard approach: X is read ONLY ONCE for Gate+Up projection.
          Used by vLLM, Megatron-LM, TensorRT-LLM.
          
          Pack weights with: gate_up_weights = torch.cat([gate, up], dim=1)
          
          Args:
              input: [total_tokens, hidden_dim], dtype=float16
              gate_up_weights: [num_experts, 2*intermediate_dim, hidden_dim], dtype=float16
              down_weights: [num_experts, hidden_dim, intermediate_dim], dtype=float16
              expert_offsets: [num_experts + 1], dtype=int32
              
          Returns:
              output: [total_tokens, hidden_dim], dtype=float16
          )doc");
}

