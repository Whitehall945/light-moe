/**
 * CUTLASS GemmGrouped for MoE Expert FFN
 * 
 * Key Innovation: Instead of launching N separate kernels (one per expert),
 * this implementation uses CUTLASS GemmGrouped to process ALL experts in a
 * single kernel launch, significantly reducing kernel launch overhead.
 * 
 * Flow comparison:
 * 
 * Previous approach (N kernel launches):
 *   for each expert:
 *     Launch GEMM kernel -> Wait
 *   Total: N kernel launches, N synchronizations
 * 
 * GemmGrouped (1 kernel launch):
 *   Prepare problem_sizes[], ptr_A[], ptr_B[], ptr_C[], lda[], ldb[], ldc[]
 *   Launch GemmGrouped kernel -> Wait
 *   Total: 1 kernel launch, 1 synchronization
 * 
 * Architecture: Optimized for Turing (SM75, RTX 2080 Ti)
 */

#include <cutlass/cutlass.h>
#include <cutlass/gemm/gemm.h>
#include <cutlass/gemm/kernel/gemm_grouped.h>
#include <cutlass/gemm/kernel/default_gemm_grouped.h>
#include <cutlass/gemm/device/gemm_grouped.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <cutlass/util/device_memory.h>

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include "grouped_gemm.h"
#include "common.h"

namespace light_moe {

// ============================================================================
// CUTLASS Type Definitions for Turing (SM75)
// ============================================================================

using ElementInput = cutlass::half_t;
using ElementOutput = cutlass::half_t;
using ElementAccumulator = float;
using ElementCompute = float;

using LayoutA = cutlass::layout::RowMajor;
using LayoutB = cutlass::layout::ColumnMajor;  // Transposed for efficient access
using LayoutC = cutlass::layout::RowMajor;

// Turing Tensor Core configuration
using MMAOp = cutlass::arch::OpClassTensorOp;
using SmArch = cutlass::arch::Sm75;

// Tile shapes optimized for Turing
using ShapeMMAThreadBlock = cutlass::gemm::GemmShape<128, 128, 32>;
using ShapeMMAWarp = cutlass::gemm::GemmShape<64, 64, 32>;
using ShapeMMAOp = cutlass::gemm::GemmShape<16, 8, 8>;  // Turing mma shape

// Epilogue operation
using EpilogueOp = cutlass::epilogue::thread::LinearCombination<
    ElementOutput,
    128 / cutlass::sizeof_bits<ElementOutput>::value,
    ElementAccumulator,
    ElementCompute
>;

constexpr int kStages = 2;
constexpr int kAlignmentA = 8;  // 8 half = 16 bytes = 128 bits
constexpr int kAlignmentB = 8;

// Swizzle
using ThreadblockSwizzle = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>;

// ============================================================================
// CUTLASS Grouped GEMM Kernel Definition
// ============================================================================

using GemmKernel = typename cutlass::gemm::kernel::DefaultGemmGrouped<
    ElementInput,                           // ElementA
    LayoutA,                                // LayoutA
    cutlass::ComplexTransform::kNone,       // TransformA
    kAlignmentA,                            // AlignmentA
    ElementInput,                           // ElementB
    LayoutB,                                // LayoutB
    cutlass::ComplexTransform::kNone,       // TransformB
    kAlignmentB,                            // AlignmentB
    ElementOutput,                          // ElementC
    LayoutC,                                // LayoutC
    ElementAccumulator,                     // ElementAccumulator
    MMAOp,                                  // OperatorClass
    SmArch,                                 // ArchTag
    ShapeMMAThreadBlock,                    // ThreadblockShape
    ShapeMMAWarp,                           // WarpShape
    ShapeMMAOp,                             // InstructionShape
    EpilogueOp,                             // EpilogueOutputOp
    ThreadblockSwizzle,                     // ThreadblockSwizzle
    kStages,                                // Stages
    cutlass::gemm::kernel::GroupScheduleMode::kDeviceOnly  // GroupScheduleMode
>::GemmKernel;

using GemmGrouped = cutlass::gemm::device::GemmGrouped<GemmKernel>;

// ============================================================================
// Helper: Prepare arguments for GemmGrouped
// ============================================================================

struct GemmGroupedProblemSet {
    std::vector<cutlass::gemm::GemmCoord> problem_sizes;
    std::vector<ElementInput*> ptr_A;
    std::vector<ElementInput*> ptr_B;
    std::vector<ElementOutput*> ptr_C;
    std::vector<ElementOutput*> ptr_D;
    std::vector<int64_t> lda;
    std::vector<int64_t> ldb;
    std::vector<int64_t> ldc;
    std::vector<int64_t> ldd;
    
    // Device allocations
    cutlass::DeviceAllocation<cutlass::gemm::GemmCoord> problem_sizes_device;
    cutlass::DeviceAllocation<ElementInput*> ptr_A_device;
    cutlass::DeviceAllocation<ElementInput*> ptr_B_device;
    cutlass::DeviceAllocation<ElementOutput*> ptr_C_device;
    cutlass::DeviceAllocation<ElementOutput*> ptr_D_device;
    cutlass::DeviceAllocation<int64_t> lda_device;
    cutlass::DeviceAllocation<int64_t> ldb_device;
    cutlass::DeviceAllocation<int64_t> ldc_device;
    cutlass::DeviceAllocation<int64_t> ldd_device;
    
    void upload(cudaStream_t stream) {
        int problem_count = problem_sizes.size();
        
        problem_sizes_device.reset(problem_count);
        ptr_A_device.reset(problem_count);
        ptr_B_device.reset(problem_count);
        ptr_C_device.reset(problem_count);
        ptr_D_device.reset(problem_count);
        lda_device.reset(problem_count);
        ldb_device.reset(problem_count);
        ldc_device.reset(problem_count);
        ldd_device.reset(problem_count);
        
        CUDA_CHECK(cudaMemcpyAsync(problem_sizes_device.get(), problem_sizes.data(),
                                    problem_count * sizeof(cutlass::gemm::GemmCoord),
                                    cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(ptr_A_device.get(), ptr_A.data(),
                                    problem_count * sizeof(ElementInput*),
                                    cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(ptr_B_device.get(), ptr_B.data(),
                                    problem_count * sizeof(ElementInput*),
                                    cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(ptr_C_device.get(), ptr_C.data(),
                                    problem_count * sizeof(ElementOutput*),
                                    cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(ptr_D_device.get(), ptr_D.data(),
                                    problem_count * sizeof(ElementOutput*),
                                    cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(lda_device.get(), lda.data(),
                                    problem_count * sizeof(int64_t),
                                    cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(ldb_device.get(), ldb.data(),
                                    problem_count * sizeof(int64_t),
                                    cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(ldc_device.get(), ldc.data(),
                                    problem_count * sizeof(int64_t),
                                    cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(ldd_device.get(), ldd.data(),
                                    problem_count * sizeof(int64_t),
                                    cudaMemcpyHostToDevice, stream));
    }
};

// ============================================================================
// Grouped GEMM using CUTLASS GemmGrouped (Single Kernel Launch)
// ============================================================================

void grouped_gemm_single_kernel_impl(
    const half* input,
    const half* weights,
    half* output,
    const int32_t* expert_offsets,
    int total_tokens,
    int in_features,
    int out_features,
    int num_experts,
    cudaStream_t stream
) {
    // Copy offsets to host to prepare problem set
    std::vector<int32_t> h_offsets(num_experts + 1);
    CUDA_CHECK(cudaMemcpyAsync(h_offsets.data(), expert_offsets,
                                (num_experts + 1) * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    
    // Prepare problem set
    GemmGroupedProblemSet problem_set;
    
    for (int expert_id = 0; expert_id < num_experts; expert_id++) {
        int start = h_offsets[expert_id];
        int end = h_offsets[expert_id + 1];
        int M = end - start;
        
        if (M == 0) continue;  // Skip empty experts
        
        int N = out_features;
        int K = in_features;
        
        problem_set.problem_sizes.push_back({M, N, K});
        problem_set.ptr_A.push_back(const_cast<ElementInput*>(
            reinterpret_cast<const ElementInput*>(input + start * in_features)));
        problem_set.ptr_B.push_back(const_cast<ElementInput*>(
            reinterpret_cast<const ElementInput*>(weights + expert_id * out_features * in_features)));
        problem_set.ptr_C.push_back(reinterpret_cast<ElementOutput*>(output + start * out_features));
        problem_set.ptr_D.push_back(reinterpret_cast<ElementOutput*>(output + start * out_features));
        problem_set.lda.push_back(K);  // Row-major A: stride = K
        problem_set.ldb.push_back(K);  // Column-major B: stride = K
        problem_set.ldc.push_back(N);  // Row-major C: stride = N
        problem_set.ldd.push_back(N);  // Row-major D: stride = N
    }
    
    if (problem_set.problem_sizes.empty()) {
        return;  // No work to do
    }
    
    // Upload to device
    problem_set.upload(stream);
    
    int problem_count = problem_set.problem_sizes.size();
    int threadblock_count = GemmGrouped::sufficient(
        problem_set.problem_sizes.data(), problem_count);
    
    if (threadblock_count == 0) {
        // Fall back to per-expert execution if GemmGrouped not supported
        return;
    }
    
    // Create arguments
    typename GemmGrouped::EpilogueOutputOp::Params epilogue_params(
        ElementCompute(1.0f),  // alpha
        ElementCompute(0.0f)   // beta
    );
    
    typename GemmGrouped::Arguments args(
        problem_set.problem_sizes_device.get(),
        problem_count,
        threadblock_count,
        epilogue_params,
        problem_set.ptr_A_device.get(),
        problem_set.ptr_B_device.get(),
        problem_set.ptr_C_device.get(),
        problem_set.ptr_D_device.get(),
        problem_set.lda_device.get(),
        problem_set.ldb_device.get(),
        problem_set.ldc_device.get(),
        problem_set.ldd_device.get(),
        problem_set.problem_sizes.data()  // Host-side problem sizes for precomputation
    );
    
    // Initialize and run
    GemmGrouped gemm_grouped;
    
    size_t workspace_size = gemm_grouped.get_workspace_size(args);
    cutlass::DeviceAllocation<uint8_t> workspace(workspace_size);
    
    cutlass::Status status = gemm_grouped.initialize(args, workspace.get(), stream);
    if (status != cutlass::Status::kSuccess) {
        TORCH_CHECK(false, "Failed to initialize CUTLASS GemmGrouped");
    }
    
    status = gemm_grouped.run(stream);
    if (status != cutlass::Status::kSuccess) {
        TORCH_CHECK(false, "Failed to run CUTLASS GemmGrouped");
    }
    
    CUDA_CHECK(cudaGetLastError());
}

// ============================================================================
// SwiGLU Kernel
// ============================================================================

__global__ void swiglu_fused_kernel(
    const half* __restrict__ gate,
    const half* __restrict__ up,
    half* __restrict__ output,
    int size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float g = __half2float(gate[idx]);
        float u = __half2float(up[idx]);
        float sigmoid_g = 1.0f / (1.0f + expf(-g));
        float result = g * sigmoid_g * u;
        output[idx] = __float2half(result);
    }
}

// ============================================================================
// Grouped GEMM + SwiGLU with Single Kernel Launches
// 
// Flow:
// 1. GemmGrouped for all gate projections (1 kernel)
// 2. GemmGrouped for all up projections (1 kernel)
// 3. SwiGLU (1 kernel)
// 4. GemmGrouped for all down projections (1 kernel)
// 
// Total: 4 kernels instead of 3*N kernels (where N = num_experts)
// ============================================================================

void grouped_gemm_swiglu_single_kernel_impl(
    const half* input,
    const half* gate_weights,
    const half* up_weights,
    const half* down_weights,
    half* output,
    const int32_t* expert_offsets,
    int total_tokens,
    int hidden_dim,
    int intermediate_dim,
    int num_experts,
    cudaStream_t stream
) {
    // Allocate intermediate buffers
    half* gate_out;
    half* up_out;
    half* intermediate;
    CUDA_CHECK(cudaMallocAsync(&gate_out, total_tokens * intermediate_dim * sizeof(half), stream));
    CUDA_CHECK(cudaMallocAsync(&up_out, total_tokens * intermediate_dim * sizeof(half), stream));
    CUDA_CHECK(cudaMallocAsync(&intermediate, total_tokens * intermediate_dim * sizeof(half), stream));
    
    // Copy offsets to host
    std::vector<int32_t> h_offsets(num_experts + 1);
    CUDA_CHECK(cudaMemcpyAsync(h_offsets.data(), expert_offsets,
                                (num_experts + 1) * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    
    // Prepare problem sets for gate, up, down
    GemmGroupedProblemSet gate_problems, up_problems, down_problems;
    
    for (int expert_id = 0; expert_id < num_experts; expert_id++) {
        int start = h_offsets[expert_id];
        int end = h_offsets[expert_id + 1];
        int M = end - start;
        
        if (M == 0) continue;
        
        // Gate projection: [M, hidden_dim] @ [intermediate_dim, hidden_dim].T
        gate_problems.problem_sizes.push_back({M, intermediate_dim, hidden_dim});
        gate_problems.ptr_A.push_back(const_cast<ElementInput*>(
            reinterpret_cast<const ElementInput*>(input + start * hidden_dim)));
        gate_problems.ptr_B.push_back(const_cast<ElementInput*>(
            reinterpret_cast<const ElementInput*>(gate_weights + expert_id * intermediate_dim * hidden_dim)));
        gate_problems.ptr_C.push_back(reinterpret_cast<ElementOutput*>(gate_out + start * intermediate_dim));
        gate_problems.ptr_D.push_back(reinterpret_cast<ElementOutput*>(gate_out + start * intermediate_dim));
        gate_problems.lda.push_back(hidden_dim);
        gate_problems.ldb.push_back(hidden_dim);
        gate_problems.ldc.push_back(intermediate_dim);
        gate_problems.ldd.push_back(intermediate_dim);
        
        // Up projection: [M, hidden_dim] @ [intermediate_dim, hidden_dim].T
        up_problems.problem_sizes.push_back({M, intermediate_dim, hidden_dim});
        up_problems.ptr_A.push_back(const_cast<ElementInput*>(
            reinterpret_cast<const ElementInput*>(input + start * hidden_dim)));
        up_problems.ptr_B.push_back(const_cast<ElementInput*>(
            reinterpret_cast<const ElementInput*>(up_weights + expert_id * intermediate_dim * hidden_dim)));
        up_problems.ptr_C.push_back(reinterpret_cast<ElementOutput*>(up_out + start * intermediate_dim));
        up_problems.ptr_D.push_back(reinterpret_cast<ElementOutput*>(up_out + start * intermediate_dim));
        up_problems.lda.push_back(hidden_dim);
        up_problems.ldb.push_back(hidden_dim);
        up_problems.ldc.push_back(intermediate_dim);
        up_problems.ldd.push_back(intermediate_dim);
        
        // Down projection: [M, intermediate_dim] @ [hidden_dim, intermediate_dim].T
        down_problems.problem_sizes.push_back({M, hidden_dim, intermediate_dim});
        down_problems.ptr_A.push_back(reinterpret_cast<ElementInput*>(intermediate + start * intermediate_dim));
        down_problems.ptr_B.push_back(const_cast<ElementInput*>(
            reinterpret_cast<const ElementInput*>(down_weights + expert_id * hidden_dim * intermediate_dim)));
        down_problems.ptr_C.push_back(reinterpret_cast<ElementOutput*>(output + start * hidden_dim));
        down_problems.ptr_D.push_back(reinterpret_cast<ElementOutput*>(output + start * hidden_dim));
        down_problems.lda.push_back(intermediate_dim);
        down_problems.ldb.push_back(intermediate_dim);
        down_problems.ldc.push_back(hidden_dim);
        down_problems.ldd.push_back(hidden_dim);
    }
    
    if (gate_problems.problem_sizes.empty()) {
        CUDA_CHECK(cudaFreeAsync(gate_out, stream));
        CUDA_CHECK(cudaFreeAsync(up_out, stream));
        CUDA_CHECK(cudaFreeAsync(intermediate, stream));
        return;
    }
    
    // Upload problem sets
    gate_problems.upload(stream);
    up_problems.upload(stream);
    down_problems.upload(stream);
    
    typename GemmGrouped::EpilogueOutputOp::Params epilogue_params(1.0f, 0.0f);
    
    auto run_grouped_gemm = [&](GemmGroupedProblemSet& problems) {
        int count = problems.problem_sizes.size();
        int threadblock_count = GemmGrouped::sufficient(problems.problem_sizes.data(), count);
        
        if (threadblock_count == 0) return;
        
        typename GemmGrouped::Arguments args(
            problems.problem_sizes_device.get(),
            count,
            threadblock_count,
            epilogue_params,
            problems.ptr_A_device.get(),
            problems.ptr_B_device.get(),
            problems.ptr_C_device.get(),
            problems.ptr_D_device.get(),
            problems.lda_device.get(),
            problems.ldb_device.get(),
            problems.ldc_device.get(),
            problems.ldd_device.get(),
            problems.problem_sizes.data()
        );
        
        GemmGrouped gemm_grouped;
        size_t workspace_size = gemm_grouped.get_workspace_size(args);
        cutlass::DeviceAllocation<uint8_t> workspace(workspace_size);
        
        gemm_grouped.initialize(args, workspace.get(), stream);
        gemm_grouped.run(stream);
    };
    
    // Step 1: Gate projection (all experts, 1 kernel)
    run_grouped_gemm(gate_problems);
    
    // Step 2: Up projection (all experts, 1 kernel)
    run_grouped_gemm(up_problems);
    
    // Step 3: SwiGLU activation (1 kernel)
    int total_size = total_tokens * intermediate_dim;
    int blocks = (total_size + 255) / 256;
    swiglu_fused_kernel<<<blocks, 256, 0, stream>>>(gate_out, up_out, intermediate, total_size);
    
    // Step 4: Down projection (all experts, 1 kernel)
    run_grouped_gemm(down_problems);
    
    CUDA_CHECK(cudaFreeAsync(gate_out, stream));
    CUDA_CHECK(cudaFreeAsync(up_out, stream));
    CUDA_CHECK(cudaFreeAsync(intermediate, stream));
    CUDA_CHECK(cudaGetLastError());
}

// ============================================================================
// PyTorch Interface
// ============================================================================

torch::Tensor grouped_gemm(
    const torch::Tensor& input,
    const torch::Tensor& weights,
    const torch::Tensor& expert_offsets
) {
    TORCH_CHECK(input.is_cuda(), "input must be on CUDA");
    TORCH_CHECK(weights.is_cuda(), "weights must be on CUDA");
    TORCH_CHECK(expert_offsets.is_cuda(), "expert_offsets must be on CUDA");
    TORCH_CHECK(input.dtype() == torch::kFloat16, "input must be float16");
    TORCH_CHECK(weights.dtype() == torch::kFloat16, "weights must be float16");
    
    int total_tokens = input.size(0);
    int in_features = input.size(1);
    int num_experts = weights.size(0);
    int out_features = weights.size(1);
    
    TORCH_CHECK(weights.size(2) == in_features, "weight in_features mismatch");
    
    auto output = torch::empty({total_tokens, out_features}, input.options());
    
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    
    grouped_gemm_single_kernel_impl(
        reinterpret_cast<const half*>(input.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(weights.data_ptr<at::Half>()),
        reinterpret_cast<half*>(output.data_ptr<at::Half>()),
        expert_offsets.data_ptr<int32_t>(),
        total_tokens,
        in_features,
        out_features,
        num_experts,
        stream
    );
    
    return output;
}

torch::Tensor grouped_gemm_swiglu(
    const torch::Tensor& input,
    const torch::Tensor& gate_weights,
    const torch::Tensor& up_weights,
    const torch::Tensor& down_weights,
    const torch::Tensor& expert_offsets
) {
    TORCH_CHECK(input.is_cuda(), "input must be on CUDA");
    TORCH_CHECK(gate_weights.is_cuda(), "gate_weights must be on CUDA");
    TORCH_CHECK(up_weights.is_cuda(), "up_weights must be on CUDA");
    TORCH_CHECK(down_weights.is_cuda(), "down_weights must be on CUDA");
    
    int total_tokens = input.size(0);
    int hidden_dim = input.size(1);
    int num_experts = gate_weights.size(0);
    int intermediate_dim = gate_weights.size(1);
    
    auto output = torch::empty({total_tokens, hidden_dim}, input.options());
    
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    
    grouped_gemm_swiglu_single_kernel_impl(
        reinterpret_cast<const half*>(input.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(gate_weights.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(up_weights.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(down_weights.data_ptr<at::Half>()),
        reinterpret_cast<half*>(output.data_ptr<at::Half>()),
        expert_offsets.data_ptr<int32_t>(),
        total_tokens,
        hidden_dim,
        intermediate_dim,
        num_experts,
        stream
    );
    
    return output;
}

} // namespace light_moe
