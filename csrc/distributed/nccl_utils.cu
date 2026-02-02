/**
 * NCCL Utilities Implementation
 * 
 * Provides NCCL communicator management and AlltoAll primitives
 * for Expert Parallelism in MoE inference.
 */

#include "nccl_utils.h"
#include "../include/common.h"

#include <mutex>
#include <stdexcept>

namespace light_moe {
namespace distributed {

// ============================================================================
// NCCLCommunicator Implementation
// ============================================================================

void NCCLCommunicator::init(int rank, int world_size, ncclUniqueId unique_id) {
    if (initialized_) {
        throw std::runtime_error("NCCLCommunicator already initialized");
    }
    
    rank_ = rank;
    world_size_ = world_size;
    
    NCCL_CHECK(ncclCommInitRank(&comm_, world_size, unique_id, rank));
    initialized_ = true;
}

void NCCLCommunicator::init_single_node(int rank, int world_size, int device_id) {
    if (initialized_) {
        throw std::runtime_error("NCCLCommunicator already initialized");
    }
    
    rank_ = rank;
    world_size_ = world_size;
    
    CUDA_CHECK(cudaSetDevice(device_id));
    
    // For single-node, we can use ncclCommInitAll or get unique ID from rank 0
    // Here we use the simple approach: each process gets its own unique ID
    // In practice, rank 0 broadcasts the unique ID to all ranks
    ncclUniqueId id;
    if (rank == 0) {
        NCCL_CHECK(ncclGetUniqueId(&id));
    }
    // In real distributed setting, broadcast id from rank 0 to all ranks
    // For now, this is a placeholder - actual broadcast handled by PyTorch
    
    NCCL_CHECK(ncclCommInitRank(&comm_, world_size, id, rank));
    initialized_ = true;
}

void NCCLCommunicator::barrier(cudaStream_t stream) {
    if (!initialized_) {
        throw std::runtime_error("NCCLCommunicator not initialized");
    }
    // Use AllReduce with 0 elements as barrier
    NCCL_CHECK(ncclAllReduce(nullptr, nullptr, 0, ncclFloat, ncclSum, comm_, stream));
}

// ============================================================================
// Global Communicator Singleton
// ============================================================================

static NCCLCommunicator g_nccl_comm;
static std::mutex g_nccl_mutex;

NCCLCommunicator& get_nccl_comm() {
    return g_nccl_comm;
}

void init_nccl(int rank, int world_size, int device_id) {
    std::lock_guard<std::mutex> lock(g_nccl_mutex);
    // Note: For PyTorch integration, we'll use PyTorch's NCCL comm instead
    // This is for standalone testing
    g_nccl_comm.init_single_node(rank, world_size, device_id);
}

void destroy_nccl() {
    std::lock_guard<std::mutex> lock(g_nccl_mutex);
    // Destructor will handle cleanup
    g_nccl_comm = NCCLCommunicator();
}

// ============================================================================
// AlltoAll Implementation
// ============================================================================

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
) {
    int world_size;
    NCCL_CHECK(ncclCommCount(comm, &world_size));
    
    // CRITICAL: Use ncclGroupStart/End to prevent deadlock
    // All send/recv operations within group are executed atomically
    // This prevents the scenario where rank 0 waits to send to rank 1
    // while rank 1 is busy sending to rank 2
    NCCL_CHECK(ncclGroupStart());
    
    for (int peer = 0; peer < world_size; peer++) {
        // Send to peer
        if (send_counts[peer] > 0) {
            const char* send_ptr = static_cast<const char*>(send_buf) + 
                                   send_displs[peer] * elem_size;
            NCCL_CHECK(ncclSend(
                send_ptr,
                send_counts[peer],
                dtype,
                peer,
                comm,
                stream
            ));
        }
        
        // Receive from peer
        if (recv_counts[peer] > 0) {
            char* recv_ptr = static_cast<char*>(recv_buf) + 
                             recv_displs[peer] * elem_size;
            NCCL_CHECK(ncclRecv(
                recv_ptr,
                recv_counts[peer],
                dtype,
                peer,
                comm,
                stream
            ));
        }
    }
    
    NCCL_CHECK(ncclGroupEnd());
}

void all_to_all_counts(
    const int* send_counts,
    int* recv_counts,
    ncclComm_t comm,
    cudaStream_t stream
) {
    int world_size;
    NCCL_CHECK(ncclCommCount(comm, &world_size));
    
    // Exchange counts: each rank sends its send_counts[i] to rank i
    // and receives into recv_counts[i] from rank i
    NCCL_CHECK(ncclGroupStart());
    
    for (int peer = 0; peer < world_size; peer++) {
        // Send my count for this peer to that peer
        NCCL_CHECK(ncclSend(
            send_counts + peer,
            1,
            ncclInt32,
            peer,
            comm,
            stream
        ));
        
        // Receive count that peer will send to me
        NCCL_CHECK(ncclRecv(
            recv_counts + peer,
            1,
            ncclInt32,
            peer,
            comm,
            stream
        ));
    }
    
    NCCL_CHECK(ncclGroupEnd());
}

} // namespace distributed
} // namespace light_moe
