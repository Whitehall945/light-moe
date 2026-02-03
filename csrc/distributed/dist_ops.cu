/**
 * Light-MoE Distributed Operations - CUDA Implementation
 * 
 * Merges: DistContext, NCCL utilities, AlltoAll operations
 * All CUDA/NCCL code is contained here.
 */

#include "dist_ops.h"
#include "quantize.cuh"

#include <nccl.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cub/cub.cuh>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>

#include <stdexcept>
#include <string>

namespace light_moe {
namespace distributed {

// ============================================================================
// Error Checking Macros
// ============================================================================

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err = call;                                                 \
        if (err != cudaSuccess) {                                               \
            throw std::runtime_error(std::string("CUDA error at ") +            \
                                     __FILE__ + ":" + std::to_string(__LINE__) + \
                                     ": " + cudaGetErrorString(err));           \
        }                                                                       \
    } while (0)

#define NCCL_CHECK(call)                                                        \
    do {                                                                        \
        ncclResult_t result = call;                                             \
        if (result != ncclSuccess) {                                            \
            throw std::runtime_error(std::string("NCCL error at ") +            \
                                     __FILE__ + ":" + std::to_string(__LINE__) + \
                                     ": " + ncclGetErrorString(result));        \
        }                                                                       \
    } while (0)

// ============================================================================
// DistContext Implementation
// ============================================================================

DistContext::DistContext(int rank, int world_size)
    : rank_(rank), world_size_(world_size), initialized_(false) {
    // Note: We use PyTorch's current stream (at::cuda::getCurrentCUDAStream()) for all ops,
    // so no need to create our own stream here.
}

DistContext::~DistContext() {
    if (initialized_ && comm_) {
        ncclCommDestroy(static_cast<ncclComm_t>(comm_));
    }
}

void DistContext::init(const std::vector<uint8_t>& unique_id_bytes) {
    if (initialized_) {
        throw std::runtime_error("DistContext already initialized");
    }
    if (unique_id_bytes.size() != sizeof(ncclUniqueId)) {
        throw std::runtime_error("Invalid unique_id size");
    }

    ncclUniqueId id;
    memcpy(&id, unique_id_bytes.data(), sizeof(id));

    ncclComm_t comm;
    NCCL_CHECK(ncclCommInitRank(&comm, world_size_, id, rank_));
    comm_ = static_cast<void*>(comm);
    initialized_ = true;
}

void* DistContext::getComm() const {
    if (!initialized_) {
        throw std::runtime_error("DistContext not initialized");
    }
    return comm_;
}

std::vector<uint8_t> get_nccl_unique_id() {
    ncclUniqueId id;
    NCCL_CHECK(ncclGetUniqueId(&id));
    
    std::vector<uint8_t> bytes(sizeof(id));
    memcpy(bytes.data(), &id, sizeof(id));
    return bytes;
}

// ============================================================================
// CUDA Kernels
// ============================================================================

__global__ void count_tokens_per_gpu_kernel(
    const int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ counts,
    int num_tokens,
    int num_gpus
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < num_tokens) {
        int expert = expert_ids[tid];
        int dest_gpu = expert % num_gpus;
        atomicAdd(&counts[dest_gpu], 1);
    }
}

__global__ void compute_write_positions_kernel(
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ offsets,
    int32_t* __restrict__ positions,
    int32_t* __restrict__ atomic_counters,
    int num_tokens,
    int num_gpus
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < num_tokens) {
        int expert = expert_ids[tid];
        int dest_gpu = expert % num_gpus;
        int local_pos = atomicAdd(&atomic_counters[dest_gpu], 1);
        positions[tid] = offsets[dest_gpu] + local_pos;
    }
}

__global__ void pack_tokens_kernel(
    const half* __restrict__ input,
    const int32_t* __restrict__ positions,
    half* __restrict__ output,
    int num_tokens,
    int hidden_dim
) {
    int token_idx = blockIdx.x;
    if (token_idx >= num_tokens) return;
    
    int dest_pos = positions[token_idx];
    
    // Vectorized copy (8 halfs = 128 bits = float4)
    const float4* input_f4 = reinterpret_cast<const float4*>(input + token_idx * hidden_dim);
    float4* output_f4 = reinterpret_cast<float4*>(output + dest_pos * hidden_dim);
    
    int vec_count = hidden_dim / 8;
    for (int i = threadIdx.x; i < vec_count; i += blockDim.x) {
        output_f4[i] = input_f4[i];
    }
    
    // Handle remainder
    int remainder_start = vec_count * 8;
    for (int i = remainder_start + threadIdx.x; i < hidden_dim; i += blockDim.x) {
        output[dest_pos * hidden_dim + i] = input[token_idx * hidden_dim + i];
    }
}

// ============================================================================
// NCCL Communication Primitives
// ============================================================================

static void all_to_all_counts(
    const int32_t* send_counts,
    int32_t* recv_counts,
    ncclComm_t comm,
    cudaStream_t stream
) {
    int world_size;
    NCCL_CHECK(ncclCommCount(comm, &world_size));
    
    NCCL_CHECK(ncclGroupStart());
    for (int i = 0; i < world_size; i++) {
        NCCL_CHECK(ncclSend(send_counts + i, 1, ncclInt32, i, comm, stream));
        NCCL_CHECK(ncclRecv(recv_counts + i, 1, ncclInt32, i, comm, stream));
    }
    NCCL_CHECK(ncclGroupEnd());
}

static void all_to_allv(
    const void* sendbuf,
    const int* sendcounts,
    const int* sdispls,
    void* recvbuf,
    const int* recvcounts,
    const int* rdispls,
    size_t elem_size,
    ncclDataType_t datatype,
    ncclComm_t comm,
    cudaStream_t stream
) {
    int world_size;
    NCCL_CHECK(ncclCommCount(comm, &world_size));
    
    const char* sendbuf_bytes = static_cast<const char*>(sendbuf);
    char* recvbuf_bytes = static_cast<char*>(recvbuf);
    
    NCCL_CHECK(ncclGroupStart());
    for (int i = 0; i < world_size; i++) {
        if (sendcounts[i] > 0) {
            NCCL_CHECK(ncclSend(
                sendbuf_bytes + sdispls[i] * elem_size,
                sendcounts[i],
                datatype,
                i, comm, stream
            ));
        }
        if (recvcounts[i] > 0) {
            NCCL_CHECK(ncclRecv(
                recvbuf_bytes + rdispls[i] * elem_size,
                recvcounts[i],
                datatype,
                i, comm, stream
            ));
        }
    }
    NCCL_CHECK(ncclGroupEnd());
}

// ============================================================================
// Public API Implementation
// ============================================================================

torch::Tensor moe_all_to_all(
    torch::Tensor tokens,
    torch::Tensor expert_ids,
    DistContext& ctx
) {
    // Input validation
    TORCH_CHECK(tokens.is_cuda(), "tokens must be on CUDA");
    TORCH_CHECK(expert_ids.is_cuda(), "expert_ids must be on CUDA");
    TORCH_CHECK(tokens.dim() == 2, "tokens must be 2D [num_tokens, hidden_dim]");
    TORCH_CHECK(expert_ids.dim() == 1, "expert_ids must be 1D [num_tokens]");
    TORCH_CHECK(tokens.size(0) == expert_ids.size(0), "token count mismatch");
    TORCH_CHECK(ctx.isInitialized(), "DistContext not initialized");

    int num_tokens = tokens.size(0);
    int hidden_dim = tokens.size(1);
    int world_size = ctx.getWorldSize();

    // Use PyTorch's current stream to respect caller's stream context (for overlap)
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    ncclComm_t comm = static_cast<ncclComm_t>(ctx.getComm());

    // Convert to required types
    torch::Tensor tokens_half = tokens.to(torch::kFloat16).contiguous();
    torch::Tensor expert_ids_int = expert_ids.to(torch::kInt32).contiguous();

    // Step 1: Count tokens per destination GPU
    auto send_counts = torch::zeros({world_size}, 
        torch::TensorOptions().dtype(torch::kInt32).device(tokens.device()));
    
    int block_size = 256;
    int grid_size = (num_tokens + block_size - 1) / block_size;
    
    // Guard: only launch kernel if there are tokens to count
    if (num_tokens > 0) {
        count_tokens_per_gpu_kernel<<<grid_size, block_size, 0, stream>>>(
            expert_ids_int.data_ptr<int32_t>(),
            send_counts.data_ptr<int32_t>(),
            num_tokens,
            world_size
        );
    }

    // Step 2: Exchange counts
    auto recv_counts = torch::zeros({world_size}, 
        torch::TensorOptions().dtype(torch::kInt32).device(tokens.device()));

    all_to_all_counts(
        send_counts.data_ptr<int32_t>(),
        recv_counts.data_ptr<int32_t>(),
        comm,
        stream
    );

    // Copy counts to host
    int h_send_counts[64], h_recv_counts[64];
    CUDA_CHECK(cudaMemcpyAsync(h_send_counts, send_counts.data_ptr<int32_t>(),
                                world_size * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_recv_counts, recv_counts.data_ptr<int32_t>(),
                                world_size * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // Compute displacements
    int total_recv = 0;
    int h_send_displs[64] = {0}, h_recv_displs[64] = {0};
    for (int i = 0; i < world_size; i++) {
        total_recv += h_recv_counts[i];
        if (i > 0) {
            h_send_displs[i] = h_send_displs[i-1] + h_send_counts[i-1];
            h_recv_displs[i] = h_recv_displs[i-1] + h_recv_counts[i-1];
        }
    }

    // Step 3: Pack tokens by destination
    auto packed_send = torch::empty({num_tokens, hidden_dim},
        torch::TensorOptions().dtype(torch::kFloat16).device(tokens.device()));
    
    auto d_send_displs = torch::from_blob(h_send_displs, {world_size}, 
        torch::TensorOptions().dtype(torch::kInt32)).to(tokens.device()).contiguous();
    auto positions = torch::empty({num_tokens}, 
        torch::TensorOptions().dtype(torch::kInt32).device(tokens.device()));
    auto atomic_counters = torch::zeros({world_size}, 
        torch::TensorOptions().dtype(torch::kInt32).device(tokens.device()));

    // Guard: only launch kernels if there are tokens to process
    if (num_tokens > 0) {
        compute_write_positions_kernel<<<grid_size, block_size, 0, stream>>>(
            expert_ids_int.data_ptr<int32_t>(),
            d_send_displs.data_ptr<int32_t>(),
            positions.data_ptr<int32_t>(),
            atomic_counters.data_ptr<int32_t>(),
            num_tokens,
            world_size
        );

        pack_tokens_kernel<<<num_tokens, 256, 0, stream>>>(
            reinterpret_cast<const half*>(tokens_half.data_ptr<at::Half>()),
            positions.data_ptr<int32_t>(),
            reinterpret_cast<half*>(packed_send.data_ptr<at::Half>()),
            num_tokens,
            hidden_dim
        );
    }

    // Step 4: AlltoAllv
    auto recv_tokens = torch::empty({total_recv, hidden_dim},
        torch::TensorOptions().dtype(torch::kFloat16).device(tokens.device()));

    int scaled_send_counts[64], scaled_recv_counts[64];
    int scaled_send_displs[64], scaled_recv_displs[64];
    for (int i = 0; i < world_size; i++) {
        scaled_send_counts[i] = h_send_counts[i] * hidden_dim;
        scaled_recv_counts[i] = h_recv_counts[i] * hidden_dim;
        scaled_send_displs[i] = h_send_displs[i] * hidden_dim;
        scaled_recv_displs[i] = h_recv_displs[i] * hidden_dim;
    }

    all_to_allv(
        packed_send.data_ptr<at::Half>(),
        scaled_send_counts,
        scaled_send_displs,
        recv_tokens.data_ptr<at::Half>(),
        scaled_recv_counts,
        scaled_recv_displs,
        sizeof(half),
        ncclFloat16,
        comm,
        stream
    );

    // Phase 2: No sync here! The caller is responsible for synchronization.
    // For overlap, call this on a separate stream and use events to coordinate.
    // For sync usage, call torch.cuda.synchronize() after this function.
    return recv_tokens;
}

std::tuple<torch::Tensor, torch::Tensor> get_all_to_all_counts(
    torch::Tensor expert_ids,
    DistContext& ctx
) {
    TORCH_CHECK(expert_ids.is_cuda(), "expert_ids must be on CUDA");
    TORCH_CHECK(ctx.isInitialized(), "DistContext not initialized");

    int num_tokens = expert_ids.size(0);
    int world_size = ctx.getWorldSize();
    
    // Use PyTorch's current stream for consistency
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    ncclComm_t comm = static_cast<ncclComm_t>(ctx.getComm());

    auto expert_ids_int = expert_ids.to(torch::kInt32).contiguous();

    auto send_counts = torch::zeros({world_size},
        torch::TensorOptions().dtype(torch::kInt32).device(expert_ids.device()));
    
    int block_size = 256;
    int grid_size = (num_tokens + block_size - 1) / block_size;
    
    // Guard: only launch kernel if there are tokens to count
    if (num_tokens > 0) {
        count_tokens_per_gpu_kernel<<<grid_size, block_size, 0, stream>>>(
            expert_ids_int.data_ptr<int32_t>(),
            send_counts.data_ptr<int32_t>(),
            num_tokens,
            world_size
        );
    }

    auto recv_counts = torch::zeros({world_size},
        torch::TensorOptions().dtype(torch::kInt32).device(expert_ids.device()));

    all_to_all_counts(
        send_counts.data_ptr<int32_t>(),
        recv_counts.data_ptr<int32_t>(),
        comm,
        stream
    );

    CUDA_CHECK(cudaStreamSynchronize(stream));
    return std::make_tuple(send_counts, recv_counts);
}

// ============================================================================
// Phase 3: INT8 Quantized AlltoAll
// ============================================================================

// Pack INT8 tokens by destination GPU
__global__ void pack_int8_tokens_kernel(
    const int8_t* __restrict__ input,
    const int32_t* __restrict__ positions,
    int8_t* __restrict__ output,
    int num_tokens,
    int hidden_dim
) {
    int token_idx = blockIdx.x;
    if (token_idx >= num_tokens) return;
    
    int write_pos = positions[token_idx];
    const int8_t* src = input + token_idx * hidden_dim;
    int8_t* dst = output + write_pos * hidden_dim;
    
    for (int i = threadIdx.x; i < hidden_dim; i += blockDim.x) {
        dst[i] = src[i];
    }
}

// Pack scales by destination GPU
__global__ void pack_scales_kernel(
    const float* __restrict__ input,
    const int32_t* __restrict__ positions,
    float* __restrict__ output,
    int num_tokens
) {
    int token_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (token_idx >= num_tokens) return;
    
    int write_pos = positions[token_idx];
    output[write_pos] = input[token_idx];
}

torch::Tensor moe_all_to_all_quantized(
    torch::Tensor tokens,
    torch::Tensor expert_ids,
    DistContext& ctx
) {
    // Input validation
    TORCH_CHECK(tokens.is_cuda(), "tokens must be on CUDA");
    TORCH_CHECK(expert_ids.is_cuda(), "expert_ids must be on CUDA");
    TORCH_CHECK(tokens.dim() == 2, "tokens must be 2D [num_tokens, hidden_dim]");
    TORCH_CHECK(expert_ids.dim() == 1, "expert_ids must be 1D [num_tokens]");
    TORCH_CHECK(tokens.size(0) == expert_ids.size(0), "token count mismatch");
    TORCH_CHECK(ctx.isInitialized(), "DistContext not initialized");

    int num_tokens = tokens.size(0);
    int hidden_dim = tokens.size(1);
    int world_size = ctx.getWorldSize();

    // Use PyTorch's current stream to respect caller's stream context (for overlap)
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    ncclComm_t comm = static_cast<ncclComm_t>(ctx.getComm());

    // Convert inputs
    torch::Tensor tokens_half = tokens.to(torch::kFloat16).contiguous();
    torch::Tensor expert_ids_int = expert_ids.to(torch::kInt32).contiguous();

    // Step 1: Count tokens per destination GPU
    auto send_counts = torch::zeros({world_size}, 
        torch::TensorOptions().dtype(torch::kInt32).device(tokens.device()));
    
    int block_size = 256;
    int grid_size = (num_tokens + block_size - 1) / block_size;
    
    // Guard: only launch kernel if there are tokens to count
    if (num_tokens > 0) {
        count_tokens_per_gpu_kernel<<<grid_size, block_size, 0, stream>>>(
            expert_ids_int.data_ptr<int32_t>(),
            send_counts.data_ptr<int32_t>(),
            num_tokens,
            world_size
        );
    }

    // Step 2: Exchange counts to know recv sizes
    auto recv_counts = torch::zeros({world_size}, 
        torch::TensorOptions().dtype(torch::kInt32).device(tokens.device()));

    all_to_all_counts(
        send_counts.data_ptr<int32_t>(),
        recv_counts.data_ptr<int32_t>(),
        comm,
        stream
    );

    // Sync to get counts on host
    int h_send_counts[64], h_recv_counts[64];
    CUDA_CHECK(cudaMemcpyAsync(h_send_counts, send_counts.data_ptr<int32_t>(),
                                world_size * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_recv_counts, recv_counts.data_ptr<int32_t>(),
                                world_size * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // Compute displacements and totals
    int h_send_displs[64] = {0}, h_recv_displs[64] = {0};
    int total_send = 0, total_recv = 0;
    for (int i = 0; i < world_size; i++) {
        h_send_displs[i] = total_send;
        h_recv_displs[i] = total_recv;
        total_send += h_send_counts[i];
        total_recv += h_recv_counts[i];
    }

    // Step 3: Quantize tokens to INT8
    auto tokens_int8 = torch::empty({num_tokens, hidden_dim},
        torch::TensorOptions().dtype(torch::kInt8).device(tokens.device()));
    auto send_scales = torch::empty({num_tokens},
        torch::TensorOptions().dtype(torch::kFloat32).device(tokens.device()));

    // Guard: only quantize if there are tokens
    if (num_tokens > 0) {
        quantize_fp16_to_int8(
            reinterpret_cast<const half*>(tokens_half.data_ptr<at::Half>()),
            tokens_int8.data_ptr<int8_t>(),
            send_scales.data_ptr<float>(),
            num_tokens,
            hidden_dim,
            stream
        );
    }

    // Step 4: Compute write positions for packing
    auto d_send_displs = torch::from_blob(h_send_displs, {world_size}, 
        torch::TensorOptions().dtype(torch::kInt32)).to(tokens.device()).contiguous();
    auto positions = torch::empty({num_tokens}, 
        torch::TensorOptions().dtype(torch::kInt32).device(tokens.device()));
    auto atomic_counters = torch::zeros({world_size}, 
        torch::TensorOptions().dtype(torch::kInt32).device(tokens.device()));

    // Guard: only launch kernel if there are tokens to process
    if (num_tokens > 0) {
        compute_write_positions_kernel<<<grid_size, block_size, 0, stream>>>(
            expert_ids_int.data_ptr<int32_t>(),
            d_send_displs.data_ptr<int32_t>(),
            positions.data_ptr<int32_t>(),
            atomic_counters.data_ptr<int32_t>(),
            num_tokens,
            world_size
        );
    }

    // Step 5: Pack INT8 tokens and scales
    auto packed_int8 = torch::empty({num_tokens, hidden_dim},
        torch::TensorOptions().dtype(torch::kInt8).device(tokens.device()));
    auto packed_scales = torch::empty({num_tokens},
        torch::TensorOptions().dtype(torch::kFloat32).device(tokens.device()));

    if (num_tokens > 0) {
        pack_int8_tokens_kernel<<<num_tokens, 256, 0, stream>>>(
            tokens_int8.data_ptr<int8_t>(),
            positions.data_ptr<int32_t>(),
            packed_int8.data_ptr<int8_t>(),
            num_tokens,
            hidden_dim
        );
        
        int scale_grid = (num_tokens + 255) / 256;
        pack_scales_kernel<<<scale_grid, 256, 0, stream>>>(
            send_scales.data_ptr<float>(),
            positions.data_ptr<int32_t>(),
            packed_scales.data_ptr<float>(),
            num_tokens
        );
    }

    // Step 6: AlltoAllv for INT8 data AND scales in SINGLE group (avoid deadlock!)
    auto recv_int8 = torch::empty({total_recv, hidden_dim},
        torch::TensorOptions().dtype(torch::kInt8).device(tokens.device()));
    auto recv_scales = torch::empty({total_recv},
        torch::TensorOptions().dtype(torch::kFloat32).device(tokens.device()));

    // Scale counts by hidden_dim for INT8 AlltoAllv
    int scaled_send_counts[64], scaled_recv_counts[64];
    int scaled_send_displs[64], scaled_recv_displs[64];
    for (int i = 0; i < world_size; i++) {
        scaled_send_counts[i] = h_send_counts[i] * hidden_dim;
        scaled_recv_counts[i] = h_recv_counts[i] * hidden_dim;
        scaled_send_displs[i] = h_send_displs[i] * hidden_dim;
        scaled_recv_displs[i] = h_recv_displs[i] * hidden_dim;
    }

    // Single NCCL group for both INT8 tokens and scales
    NCCL_CHECK(ncclGroupStart());
    for (int i = 0; i < world_size; i++) {
        // INT8 tokens
        if (scaled_send_counts[i] > 0) {
            NCCL_CHECK(ncclSend(
                packed_int8.data_ptr<int8_t>() + scaled_send_displs[i],
                scaled_send_counts[i],
                ncclInt8,
                i, comm, stream
            ));
        }
        if (scaled_recv_counts[i] > 0) {
            NCCL_CHECK(ncclRecv(
                recv_int8.data_ptr<int8_t>() + scaled_recv_displs[i],
                scaled_recv_counts[i],
                ncclInt8,
                i, comm, stream
            ));
        }
        // Scales
        if (h_send_counts[i] > 0) {
            NCCL_CHECK(ncclSend(
                packed_scales.data_ptr<float>() + h_send_displs[i],
                h_send_counts[i],
                ncclFloat32,
                i, comm, stream
            ));
        }
        if (h_recv_counts[i] > 0) {
            NCCL_CHECK(ncclRecv(
                recv_scales.data_ptr<float>() + h_recv_displs[i],
                h_recv_counts[i],
                ncclFloat32,
                i, comm, stream
            ));
        }
    }
    NCCL_CHECK(ncclGroupEnd());

    // Step 8: Dequantize INT8 back to FP16
    auto recv_tokens = torch::empty({total_recv, hidden_dim},
        torch::TensorOptions().dtype(torch::kFloat16).device(tokens.device()));

    // Guard: only dequantize if there are received tokens
    if (total_recv > 0) {
        dequantize_int8_to_fp16(
            recv_int8.data_ptr<int8_t>(),
            recv_scales.data_ptr<float>(),
            reinterpret_cast<half*>(recv_tokens.data_ptr<at::Half>()),
            total_recv,
            hidden_dim,
            stream
        );
    }

    // No sync - caller is responsible (for overlap)
    return recv_tokens;
}

} // namespace distributed
} // namespace light_moe
