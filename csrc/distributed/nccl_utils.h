#pragma once

#include <cuda_runtime.h>
#include <nccl.h>
#include <cstdint>

namespace light_moe {
namespace distributed {

// ============================================================================
// NCCL Error Checking
// ============================================================================
#define NCCL_CHECK(cmd) do {                                    \
    ncclResult_t result = cmd;                                  \
    if (result != ncclSuccess) {                                \
        fprintf(stderr, "NCCL Error at %s:%d - %s\n",           \
                __FILE__, __LINE__, ncclGetErrorString(result)); \
        exit(EXIT_FAILURE);                                     \
    }                                                           \
} while(0)

// ============================================================================
// NCCL Communicator Wrapper
// ============================================================================

class NCCLCommunicator {
public:
    NCCLCommunicator() : comm_(nullptr), rank_(-1), world_size_(-1), initialized_(false) {}
    
    ~NCCLCommunicator() {
        if (initialized_ && comm_ != nullptr) {
            ncclCommDestroy(comm_);
        }
    }
    
    // Initialize from unique ID (for multi-process)
    void init(int rank, int world_size, ncclUniqueId unique_id);
    
    // Initialize for single-node multi-GPU (simpler)
    void init_single_node(int rank, int world_size, int device_id);
    
    // Getters
    ncclComm_t comm() const { return comm_; }
    int rank() const { return rank_; }
    int world_size() const { return world_size_; }
    bool initialized() const { return initialized_; }
    
    // Barrier
    void barrier(cudaStream_t stream);
    
private:
    ncclComm_t comm_;
    int rank_;
    int world_size_;
    bool initialized_;
};

// ============================================================================
// Global Communicator Access (Singleton Pattern)
// ============================================================================

NCCLCommunicator& get_nccl_comm();

// Initialize global communicator
void init_nccl(int rank, int world_size, int device_id);

// Destroy global communicator
void destroy_nccl();

// ============================================================================
// AlltoAll Primitives
// ============================================================================

/**
 * AlltoAll for variable-length token distribution
 * 
 * @param send_buf      Send buffer [total_send, hidden_dim]
 * @param send_counts   Number of elements to send to each rank [world_size]
 * @param send_displs   Displacement in send buffer for each rank [world_size]
 * @param recv_buf      Receive buffer [total_recv, hidden_dim]
 * @param recv_counts   Number of elements to receive from each rank [world_size]
 * @param recv_displs   Displacement in recv buffer for each rank [world_size]
 * @param elem_size     Size of each element in bytes
 * @param dtype         NCCL data type
 * @param comm          NCCL communicator
 * @param stream        CUDA stream
 */
void all_to_allv(
    const void* send_buf,
    const int* send_counts,
    const int* send_displs,
    void* recv_buf,
    const int* recv_counts,
    const int* recv_displs,
    size_t elem_size,
    ncclDataType_t dtype,
    ncclComm_t comm,
    cudaStream_t stream
);

/**
 * Exchange send/recv counts before AlltoAllv
 * This is a critical step to know how much data to receive
 */
void all_to_all_counts(
    const int* send_counts,  // [world_size] on device
    int* recv_counts,        // [world_size] on device
    ncclComm_t comm,
    cudaStream_t stream
);

} // namespace distributed
} // namespace light_moe
