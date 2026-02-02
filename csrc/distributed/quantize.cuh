/**
 * INT8 Quantization Kernels for Communication Optimization
 * 
 * Per-token absmax quantization to reduce AlltoAll bandwidth by 2x.
 * FP16 (2 bytes) -> INT8 (1 byte) + scale (4 bytes per token)
 */

#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>

namespace light_moe {
namespace distributed {

/**
 * Quantize FP16 tokens to INT8 with per-token absmax scaling
 * 
 * Each token gets its own scale = max(abs(token)) / 127.0
 * 
 * @param input     [num_tokens, hidden_dim] in FP16
 * @param output    [num_tokens, hidden_dim] in INT8
 * @param scales    [num_tokens] in FP32 (one scale per token)
 * @param num_tokens   Number of tokens
 * @param hidden_dim   Hidden dimension
 */
__global__ void quantize_fp16_to_int8_kernel(
    const half* __restrict__ input,
    int8_t* __restrict__ output,
    float* __restrict__ scales,
    int num_tokens,
    int hidden_dim
) {
    // One block per token, threads process elements in parallel
    int token_idx = blockIdx.x;
    if (token_idx >= num_tokens) return;
    
    const half* token_in = input + token_idx * hidden_dim;
    int8_t* token_out = output + token_idx * hidden_dim;
    
    // Step 1: Find absmax for this token (reduction)
    __shared__ float shared_max[256];
    float local_max = 0.0f;
    
    for (int i = threadIdx.x; i < hidden_dim; i += blockDim.x) {
        float val = fabsf(__half2float(token_in[i]));
        local_max = fmaxf(local_max, val);
    }
    
    shared_max[threadIdx.x] = local_max;
    __syncthreads();
    
    // Reduce within block
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            shared_max[threadIdx.x] = fmaxf(shared_max[threadIdx.x], 
                                             shared_max[threadIdx.x + stride]);
        }
        __syncthreads();
    }
    
    float absmax = shared_max[0];
    float scale = (absmax > 0.0f) ? (absmax / 127.0f) : 1.0f;
    float inv_scale = 1.0f / scale;
    
    // Store scale
    if (threadIdx.x == 0) {
        scales[token_idx] = scale;
    }
    
    // Step 2: Quantize all elements
    for (int i = threadIdx.x; i < hidden_dim; i += blockDim.x) {
        float val = __half2float(token_in[i]);
        int32_t quantized = __float2int_rn(val * inv_scale);
        // Clamp to [-127, 127]
        quantized = max(-127, min(127, quantized));
        token_out[i] = static_cast<int8_t>(quantized);
    }
}


/**
 * Dequantize INT8 tokens back to FP16
 * 
 * output[i] = input[i] * scale
 * 
 * @param input     [num_tokens, hidden_dim] in INT8
 * @param scales    [num_tokens] in FP32
 * @param output    [num_tokens, hidden_dim] in FP16
 * @param num_tokens   Number of tokens
 * @param hidden_dim   Hidden dimension
 */
__global__ void dequantize_int8_to_fp16_kernel(
    const int8_t* __restrict__ input,
    const float* __restrict__ scales,
    half* __restrict__ output,
    int num_tokens,
    int hidden_dim
) {
    // One block per token
    int token_idx = blockIdx.x;
    if (token_idx >= num_tokens) return;
    
    const int8_t* token_in = input + token_idx * hidden_dim;
    half* token_out = output + token_idx * hidden_dim;
    float scale = scales[token_idx];
    
    // Dequantize all elements
    for (int i = threadIdx.x; i < hidden_dim; i += blockDim.x) {
        float val = static_cast<float>(token_in[i]) * scale;
        token_out[i] = __float2half(val);
    }
}


// Wrapper functions callable from C++
inline void quantize_fp16_to_int8(
    const half* input,
    int8_t* output,
    float* scales,
    int num_tokens,
    int hidden_dim,
    cudaStream_t stream
) {
    if (num_tokens == 0) return;
    dim3 grid(num_tokens);
    dim3 block(256);
    quantize_fp16_to_int8_kernel<<<grid, block, 0, stream>>>(
        input, output, scales, num_tokens, hidden_dim
    );
}

inline void dequantize_int8_to_fp16(
    const int8_t* input,
    const float* scales,
    half* output,
    int num_tokens,
    int hidden_dim,
    cudaStream_t stream
) {
    if (num_tokens == 0) return;
    dim3 grid(num_tokens);
    dim3 block(256);
    dequantize_int8_to_fp16_kernel<<<grid, block, 0, stream>>>(
        input, scales, output, num_tokens, hidden_dim
    );
}

} // namespace distributed
} // namespace light_moe
