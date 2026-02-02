/**
 * Python bindings for Light-MoE CUDA kernels
 */

#include <pybind11/pybind11.h>
#include <torch/extension.h>

#include "fused_gate_topk.h"
#include "permute.h"
#include "grouped_gemm.h"
#include "dist_ops.h"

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
    
    // ========================================
    // Distributed Operations
    // ========================================
    

    // DistContext class for self-managed NCCL communicator
    py::class_<light_moe::distributed::DistContext>(m, "DistContext")
        .def(py::init<int, int>(),
             py::arg("rank"),
             py::arg("world_size"),
             "Create distributed context for Expert Parallelism")
        .def("init", &light_moe::distributed::DistContext::init,
             py::arg("unique_id_bytes"),
             "Initialize NCCL communicator with broadcasted unique ID")
        .def("get_rank", &light_moe::distributed::DistContext::getRank)
        .def("get_world_size", &light_moe::distributed::DistContext::getWorldSize)
        .def("is_initialized", &light_moe::distributed::DistContext::isInitialized);
    
    // Static method to generate NCCL unique ID
    m.def("get_nccl_unique_id", &light_moe::distributed::get_nccl_unique_id,
          R"doc(
          Generate NCCL unique ID for communicator initialization.
          Only rank 0 should call this, then broadcast to all ranks.
          
          Returns:
              bytes: NCCL unique ID as byte vector
          )doc");
    
    // MoE AlltoAll with self-managed NCCL
    m.def("moe_all_to_all", &light_moe::distributed::moe_all_to_all,
          py::arg("tokens"),
          py::arg("expert_ids"),
          py::arg("ctx"),
          R"doc(
          MoE Token AlltoAll using custom NCCL communicator.
          
          Routes tokens to their assigned expert's GPU for Expert Parallelism.
          
          Args:
              tokens: [num_tokens, hidden_dim], dtype=float16
              expert_ids: [num_tokens], dtype=int64 (expert assignment)
              ctx: DistContext with initialized NCCL communicator
              
          Returns:
              recv_tokens: [recv_count, hidden_dim], dtype=float16
          )doc");
    
    // Get counts for forward/backward pass
    m.def("get_all_to_all_counts", &light_moe::distributed::get_all_to_all_counts,
          py::arg("expert_ids"),
          py::arg("ctx"),
          R"doc(
          Get send/recv token counts for AlltoAll operation.
          
          Useful for tracking how many tokens each GPU sends/receives.
          
          Args:
              expert_ids: [num_tokens], dtype=int64
              ctx: DistContext with initialized NCCL communicator
              
          Returns:
              Tuple of (send_counts, recv_counts), each [world_size], dtype=int32
          )doc");
    
    // Phase 3: INT8 Quantized AlltoAll
    m.def("moe_all_to_all_quantized", &light_moe::distributed::moe_all_to_all_quantized,
          py::arg("tokens"),
          py::arg("expert_ids"),
          py::arg("ctx"),
          R"doc(
          INT8 Quantized MoE AlltoAll for 2x bandwidth reduction.
          
          Flow: FP16 → INT8 (quantize) → communicate → INT8 → FP16 (dequantize)
          
          Args:
              tokens: [num_tokens, hidden_dim], dtype=float16
              expert_ids: [num_tokens], dtype=int64
              ctx: DistContext
              
          Returns:
              recv_tokens: [recv_count, hidden_dim], dtype=float16 (dequantized)
          )doc");
}

