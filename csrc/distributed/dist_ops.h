#pragma once

/**
 * Light-MoE Distributed Operations
 * 
 * Pure C++ header for Python bindings - NO CUDA device code.
 * 
 * Design Philosophy (Option B - Self-managed NCCL):
 * - Python handles control plane (ID exchange via torch.distributed)
 * - C++ holds NCCL comm handle for data plane
 * - Enables: overlap, quantized comm, custom protocols
 */

#include <torch/extension.h>
#include <vector>
#include <cstdint>

namespace light_moe {
namespace distributed {

/**
 * Context class holding NCCL resources for distributed operations.
 * 
 * Lifecycle:
 * 1. Python creates DistContext(rank, world_size)
 * 2. Rank 0 calls get_nccl_unique_id() to generate ncclUniqueId
 * 3. Python broadcasts ID to all ranks via torch.distributed
 * 4. All ranks call init(unique_id_bytes) to initialize NCCL comm
 * 5. Python calls moe_all_to_all() which uses the internal comm
 * 6. Destructor cleans up NCCL resources
 */
class DistContext {
public:
    DistContext(int rank, int world_size);
    ~DistContext();

    // Non-copyable
    DistContext(const DistContext&) = delete;
    DistContext& operator=(const DistContext&) = delete;

    // Initialize NCCL with broadcasted unique ID
    void init(const std::vector<uint8_t>& unique_id_bytes);

    // Accessors
    int getRank() const { return rank_; }
    int getWorldSize() const { return world_size_; }
    bool isInitialized() const { return initialized_; }

    // Internal accessor (implementation in .cu file)
    void* getComm() const;      // Returns ncclComm_t as void*

private:
    void* comm_ = nullptr;      // ncclComm_t
    int rank_;
    int world_size_;
    bool initialized_ = false;
};

// ============================================================================
// Static Functions
// ============================================================================

/**
 * Generate NCCL unique ID (only rank 0 should call this)
 * Returns bytes that can be broadcasted via torch.distributed
 */
std::vector<uint8_t> get_nccl_unique_id();

// ============================================================================
// Distributed Operations
// ============================================================================

/**
 * MoE AlltoAll: Routes tokens to expert GPUs
 * 
 * @param tokens      Input tokens [num_tokens, hidden_dim] (half)
 * @param expert_ids  Expert assignment [num_tokens] (int64)
 * @param ctx         DistContext with initialized NCCL comm
 * @return            Received tokens [recv_count, hidden_dim] (half)
 */
torch::Tensor moe_all_to_all(
    torch::Tensor tokens,
    torch::Tensor expert_ids,
    DistContext& ctx
);

/**
 * Get send/recv counts for AlltoAll (useful for backward pass)
 */
std::tuple<torch::Tensor, torch::Tensor> get_all_to_all_counts(
    torch::Tensor expert_ids,
    DistContext& ctx
);

// ============================================================================
// Phase 3: INT8 Quantized AlltoAll for 2x Bandwidth Reduction
// ============================================================================

/**
 * Quantized MoE AlltoAll: FP16 → INT8 → communicate → INT8 → FP16
 * 
 * Uses per-token absmax quantization to reduce bandwidth by ~50%.
 * 
 * @param tokens      [num_tokens, hidden_dim] in FP16
 * @param expert_ids  [num_tokens] expert assignments
 * @param ctx         DistContext
 * @return            [recv_count, hidden_dim] in FP16 (dequantized)
 */
torch::Tensor moe_all_to_all_quantized(
    torch::Tensor tokens,
    torch::Tensor expert_ids,
    DistContext& ctx
);

} // namespace distributed
} // namespace light_moe
