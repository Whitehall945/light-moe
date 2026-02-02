# Light-MoE 多卡分布式实现方案

> 目标：基于 10 张 2080 Ti (SM75) 实现高性能分布式 MoE 推理  
> 核心技术：手写 NCCL 通信算子 + CuTe/CUTLASS 计算算子 + 通信计算重叠

---

## 一、整体架构

### 1.1 并行策略

```
┌─────────────────────────────────────────────────────────────────────┐
│                        Expert Parallelism (EP)                       │
│  每张卡负责 1-2 个专家，Token 通过 All-to-All 分发到目标专家卡      │
└─────────────────────────────────────────────────────────────────────┘
                                    │
    ┌───────────────────────────────┼───────────────────────────────┐
    ▼                               ▼                               ▼
┌─────────┐                   ┌─────────┐                     ┌─────────┐
│  GPU 0  │                   │  GPU 1  │        ...          │  GPU 9  │
│Expert 0 │                   │Expert 1 │                     │Expert 7 │
│         │                   │         │                     │(+backup)│
└─────────┘                   └─────────┘                     └─────────┘
```

**配置（8 卡场景）：**
- 8 个专家分布在 GPU 0-7，每卡 1 个专家
- 固定路由 (Static Routing) + 均匀切分
- 使用 NCCL All-to-All 进行 Token 分发

> [!NOTE]
> **简化策略**：放弃动态负载均衡，先用最简单的固定 1:1 映射跑通全流程。

### 1.2 通信拓扑

```
2080 Ti 环境（无 NVLink）：
- GPU 间通过 PCIe 3.0/4.0 互联
- 单向带宽约 12-16 GB/s (PCIe 3.0 x16)
- All-to-All 是 MoE 的主要通信瓶颈
```

---

## 二、核心算子设计

### 2.1 手写 NCCL 通信算子

#### 2.1.1 `all_to_all_tokens.cu` - Token 分发

```cpp
// 功能：将 Token 按专家分配发送到对应 GPU
// 输入：
//   - local_tokens [local_count, hidden_dim]
//   - expert_assignments [local_count]  // 每个 token 要去的专家 ID
// 输出：
//   - recv_tokens [recv_count, hidden_dim]  // 从其他 GPU 接收的 token
//   - recv_offsets [num_gpus]  // 每个 GPU 发来的 token 偏移

void all_to_all_tokens_cuda(
    const half* local_tokens,
    const int32_t* expert_assignments,
    half* recv_tokens,
    int32_t* send_counts,    // [num_gpus] 发给每个 GPU 的 token 数
    int32_t* recv_counts,    // [num_gpus] 从每个 GPU 收到的 token 数
    int local_count,
    int hidden_dim,
    int num_gpus,
    int local_rank,
    ncclComm_t comm,
    cudaStream_t stream
);
```

**实现要点：**
1. **计数阶段**：统计发给每个 GPU 的 token 数
2. **AlltoAll 元信息**：交换 send_counts/recv_counts
3. **打包阶段**：按目标 GPU 重排 token
4. **AlltoAllv 传输**：使用 `ncclGroupStart/End` 实现变长 AlltoAll

#### 2.1.2 `fused_a2a_gemm.cu` - 融合通信与计算

```cpp
// 核心创新：通信与计算重叠
// 在接收到部分 token 后立即开始 GEMM 计算

void fused_all_to_all_gemm_cuda(
    // 通信参数
    const half* send_tokens,
    half* recv_tokens,
    const int32_t* send_counts,
    const int32_t* recv_counts,
    // 计算参数
    const half* expert_weights,     // 本地专家权重
    half* output,
    // 配置
    int hidden_dim,
    int intermediate_dim,
    int num_gpus,
    int local_expert_id,
    ncclComm_t comm,
    cudaStream_t comm_stream,
    cudaStream_t comp_stream
);
```

**双流重叠策略：**
```
时间轴 ──────────────────────────────────────────────────────────────►
Stream 0 (通信): [Recv Batch 0][Recv Batch 1][Recv Batch 2][Recv Batch 3]
                      │              │              │              │
Stream 1 (计算):      └─[GEMM 0]─────└─[GEMM 1]─────└─[GEMM 2]─────└─[GEMM 3]

通过 CUDA Event 同步：当 Batch N 接收完成后触发 GEMM N
```

### 2.2 量化通信算子

#### 2.2.1 `quantized_a2a.cu` - INT8 量化 AlltoAll

```cpp
// 将 FP16 token 量化为 INT8 传输，减少 50% 通信量
// 量化方案：Per-token symmetric quantization

struct QuantizedToken {
    int8_t data[HIDDEN_DIM];
    float scale;  // 每个 token 一个 scale
};

void quantized_all_to_all_cuda(
    const half* local_tokens,        // [N, hidden_dim] FP16
    int8_t* send_buffer,             // [N, hidden_dim] INT8 (量化后)
    float* send_scales,              // [N] scales
    int8_t* recv_buffer,             // 接收缓冲区
    float* recv_scales,
    half* recv_tokens,               // [M, hidden_dim] FP16 (反量化后)
    ...
);
```

**量化 Kernel (`quantize_tokens_kernel`)：**
```cpp
__global__ void quantize_tokens_kernel(
    const half* __restrict__ input,    // [N, D]
    int8_t* __restrict__ output,       // [N, D]
    float* __restrict__ scales,        // [N]
    int N, int D
) {
    int token_idx = blockIdx.x;
    if (token_idx >= N) return;
    
    // Step 1: 找最大绝对值 (warp reduction)
    float max_val = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float val = fabsf(__half2float(input[token_idx * D + d]));
        max_val = fmaxf(max_val, val);
    }
    max_val = warp_reduce_max(max_val);
    
    // Step 2: 计算 scale
    float scale = max_val / 127.0f;
    if (threadIdx.x == 0) scales[token_idx] = scale;
    __syncthreads();
    
    // Step 3: 量化
    float inv_scale = (scale > 0) ? (127.0f / max_val) : 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float val = __half2float(input[token_idx * D + d]);
        int8_t qval = __float2int_rn(val * inv_scale);
        qval = max(-127, min(127, qval));  // clamp
        output[token_idx * D + d] = qval;
    }
}
```

### 2.3 计算-通信融合算子

#### 2.3.1 `overlapped_moe_layer.cu` - 完整 MoE 层

```cpp
// 完整的通信-计算重叠 MoE 层
// 核心：使用 Double Buffering + Stream 重叠

class OverlappedMoELayer {
public:
    void forward(
        const half* input,           // [batch, seq, hidden]
        half* output,
        int batch_size,
        int seq_len,
        cudaStream_t stream
    );

private:
    // 双缓冲区
    half* send_buffer_[2];
    half* recv_buffer_[2];
    
    // 通信/计算流
    cudaStream_t comm_stream_;
    cudaStream_t comp_stream_;
    
    // NCCL
    ncclComm_t nccl_comm_;
    
    // 权重 (本地专家)
    half* gate_up_weights_;  // [2*intermediate, hidden]
    half* down_weights_;     // [hidden, intermediate]
};
```

**前向传播 Pipeline：**

```
时间步    │ 通信流 (Stream 0)        │ 计算流 (Stream 1)
──────────┼──────────────────────────┼────────────────────────────
   0      │ Router (local)           │ -
   1      │ A2A Send/Recv Batch0     │ -
   2      │ A2A Send/Recv Batch1     │ GEMM Batch0 (gate_up)
   3      │ A2A Send/Recv Batch2     │ GEMM Batch1 (gate_up)
   4      │ A2A Return Batch0        │ GEMM Batch2 (gate_up) + SwiGLU
   5      │ A2A Return Batch1        │ GEMM Batch0 (down) + Return
   6      │ A2A Return Batch2        │ GEMM Batch1 (down) + Return
   7      │ Unpermute                │ GEMM Batch2 (down)
```

---

## 三、项目文件结构

### 3.1 新增文件

```
light-moe/
├── csrc/
│   ├── distributed/                    # [NEW] 分布式通信
│   │   ├── nccl_utils.h               # NCCL 工具函数
│   │   ├── nccl_utils.cu              # NCCL 初始化/销毁
│   │   ├── all_to_all.h               # AlltoAll 接口
│   │   ├── all_to_all.cu              # 基础 AlltoAll 实现
│   │   ├── quantized_a2a.h            # 量化 AlltoAll 接口
│   │   ├── quantized_a2a.cu           # INT8 量化 AlltoAll
│   │   └── overlapped_a2a_gemm.cu     # 通信-计算重叠
│   │
│   ├── kernels/
│   │   ├── quantize.h                 # [NEW] 量化算子接口
│   │   ├── quantize.cu                # [NEW] FP16<->INT8 量化
│   │   ├── fused_gate_topk.cu         # (已有)
│   │   ├── grouped_gemm.cu            # (已有)
│   │   └── permute.cu                 # (已有, 已优化)
│   │
│   └── bindings/
│       ├── bindings.cpp               # (扩展) 添加分布式算子绑定
│       └── dist_bindings.cpp          # [NEW] 分布式专用绑定
│
├── light_moe/
│   ├── distributed/                    # [NEW] Python 分布式接口
│   │   ├── __init__.py
│   │   ├── expert_parallel.py         # EP 并行组管理
│   │   ├── comm_utils.py              # 通信工具函数
│   │   └── overlapped_moe.py          # 重叠 MoE 层
│   │
│   ├── layers/
│   │   ├── moe_layer.py               # (已有) 单卡版本
│   │   └── distributed_moe_layer.py   # [NEW] 分布式版本
│   │
│   └── quantization/                   # [NEW] 量化模块
│       ├── __init__.py
│       ├── int8_quantize.py           # INT8 量化接口
│       └── fp8_quantize.py            # FP8 量化 (SM89+)
│
├── tests/
│   ├── test_moe_layer.py              # (已有)
│   ├── test_distributed_moe.py        # [NEW] 分布式测试
│   ├── test_all_to_all.py             # [NEW] AlltoAll 正确性
│   └── test_quantized_comm.py         # [NEW] 量化通信测试
│
├── benchmarks/
│   ├── bench_moe_layer.py             # (已有)
│   ├── bench_distributed_moe.py       # [NEW] 分布式性能
│   ├── bench_a2a_overlap.py           # [NEW] 通信重叠效果
│   └── bench_quantized_comm.py        # [NEW] 量化通信带宽
│
├── scripts/
│   ├── run_distributed.sh             # [NEW] 多卡启动脚本
│   └── profile_distributed.sh         # [NEW] Nsight 性能分析
│
└── 多卡方案.md                         # 本文档
```

### 3.2 CMake 配置更新

```cmake
# csrc/CMakeLists.txt 新增
find_package(MPI REQUIRED)
find_package(NCCL REQUIRED)

add_library(light_moe_dist SHARED
    distributed/nccl_utils.cu
    distributed/all_to_all.cu
    distributed/quantized_a2a.cu
    distributed/overlapped_a2a_gemm.cu
    kernels/quantize.cu
)

target_link_libraries(light_moe_dist
    ${NCCL_LIBRARIES}
    ${CUDA_LIBRARIES}
    cutlass
)
```

---

## 四、关键算法实现细节

### 4.1 AlltoAll 通信优化

#### 4.1.1 基于 NCCL 的 AlltoAllv

```cpp
void all_to_allv_cuda(
    const void* send_buf,
    const int* send_counts,
    const int* send_displs,
    void* recv_buf,
    const int* recv_counts,
    const int* recv_displs,
    ncclDataType_t dtype,
    ncclComm_t comm,
    cudaStream_t stream
) {
    int world_size;
    ncclCommCount(comm, &world_size);
    int rank;
    ncclCommUserRank(comm, &rank);
    
    // 使用 NCCL Group API 实现 AlltoAllv
    ncclGroupStart();
    for (int i = 0; i < world_size; i++) {
        if (send_counts[i] > 0) {
            ncclSend(
                (char*)send_buf + send_displs[i],
                send_counts[i],
                dtype,
                i,
                comm,
                stream
            );
        }
        if (recv_counts[i] > 0) {
            ncclRecv(
                (char*)recv_buf + recv_displs[i],
                recv_counts[i],
                dtype,
                i,
                comm,
                stream
            );
        }
    }
    ncclGroupEnd();
}
```

#### 4.1.2 Token 打包/解包 Kernel

```cpp
// 按目标 GPU 重排 token
__global__ void pack_tokens_by_dest_kernel(
    const half* __restrict__ input,           // [N, D]
    const int32_t* __restrict__ dest_gpu,     // [N] 目标 GPU
    const int32_t* __restrict__ write_pos,    // [N] 写入位置
    half* __restrict__ output,                // [total, D] 打包后
    int N, int D
) {
    int token_idx = blockIdx.x;
    if (token_idx >= N) return;
    
    int pos = write_pos[token_idx];
    
    // 向量化拷贝
    for (int d = threadIdx.x * 8; d < D; d += blockDim.x * 8) {
        float4 val = *reinterpret_cast<const float4*>(&input[token_idx * D + d]);
        *reinterpret_cast<float4*>(&output[pos * D + d]) = val;
    }
}
```

### 4.2 通信-计算重叠

#### 4.2.1 Double Buffering 实现

```cpp
void overlapped_expert_compute(
    // 输入
    const half* input,
    int num_tokens,
    // 权重
    const half* gate_up_weights,
    const half* down_weights,
    // 输出
    half* output,
    // 通信
    ncclComm_t comm,
    // 流
    cudaStream_t comm_stream,
    cudaStream_t comp_stream
) {
    // 可配置的 micro-batch 数量（在 benchmark 时尝试 2, 4, 8 找 sweet spot）
    // 切太细：NCCL kernel launch 开销大
    // 切太粗：重叠时间窗口不够
    const int num_batches = config.num_micro_batches;  // 默认 4
    int batch_size = (num_tokens + num_batches - 1) / num_batches;
    
    // 双缓冲区
    half* recv_buf[2];
    half* comp_buf[2];
    cudaMalloc(&recv_buf[0], batch_size * hidden_dim * sizeof(half));
    cudaMalloc(&recv_buf[1], batch_size * hidden_dim * sizeof(half));
    
    // Events 用于同步
    cudaEvent_t recv_done[NUM_BATCHES];
    cudaEvent_t comp_done[NUM_BATCHES];
    
    for (int b = 0; b < NUM_BATCHES; b++) {
        int buf_idx = b % 2;
        
        // 通信流：接收 batch b
        ncclRecv(recv_buf[buf_idx], batch_size * hidden_dim, 
                 ncclHalf, src_rank, comm, comm_stream);
        cudaEventRecord(recv_done[b], comm_stream);
        
        // 计算流：等待 batch b 接收完成，然后计算
        cudaStreamWaitEvent(comp_stream, recv_done[b]);
        
        // Gate+Up GEMM
        grouped_gemm_kernel<<<...>>>(
            recv_buf[buf_idx], gate_up_weights, 
            intermediate_buf, batch_size, ...
        );
        
        // SwiGLU
        swiglu_kernel<<<...>>>(intermediate_buf, ...);
        
        // Down GEMM
        grouped_gemm_kernel<<<...>>>(
            intermediate_buf, down_weights,
            output + b * batch_size * hidden_dim, ...
        );
        
        cudaEventRecord(comp_done[b], comp_stream);
    }
}
```

### 4.3 量化感知通信

#### 4.3.1 端到端量化 AlltoAll

```cpp
// 完整的量化通信流程
void quantized_all_to_all_forward(
    const half* input,           // [N, D] FP16
    half* output,                // [M, D] FP16
    const int* expert_ids,       // [N]
    QuantComm* q_comm,           // 量化通信上下文
    cudaStream_t stream
) {
    // Step 1: 量化 (FP16 -> INT8)
    quantize_tokens_kernel<<<grid, block, 0, stream>>>(
        input, q_comm->send_int8, q_comm->send_scales, N, D
    );
    
    // Step 2: AlltoAllv (INT8 + scales)
    all_to_allv_cuda(
        q_comm->send_int8, send_counts, send_displs,
        q_comm->recv_int8, recv_counts, recv_displs,
        ncclInt8, comm, stream
    );
    all_to_allv_cuda(
        q_comm->send_scales, send_counts_s, send_displs_s,
        q_comm->recv_scales, recv_counts_s, recv_displs_s,
        ncclFloat, comm, stream
    );
    
    // Step 3: 反量化 (INT8 -> FP16)
    dequantize_tokens_kernel<<<grid, block, 0, stream>>>(
        q_comm->recv_int8, q_comm->recv_scales, output, M, D
    );
}
```

---

## 五、测试方案

### 5.1 正确性测试

#### 5.1.1 AlltoAll 正确性 (`test_all_to_all.py`)

```python
def test_all_to_all_correctness():
    """验证 AlltoAll 结果与 torch.distributed.all_to_all 一致"""
    world_size = 8
    
    # 初始化
    init_process_group(backend='nccl')
    rank = get_rank()
    
    # 测试数据
    local_tokens = torch.randn(128, 4096, device='cuda', dtype=torch.float16)
    expert_ids = torch.randint(0, world_size, (128,), device='cuda')
    
    # 自定义 AlltoAll
    custom_result = custom_all_to_all(local_tokens, expert_ids)
    
    # PyTorch 参考实现
    ref_result = torch_all_to_all_reference(local_tokens, expert_ids)
    
    # 对比
    assert torch.allclose(custom_result, ref_result, rtol=1e-3, atol=1e-3)
    print(f"[Rank {rank}] AlltoAll correctness: PASSED")
```

#### 5.1.2 量化精度测试 (`test_quantized_comm.py`)

```python
def test_quantized_comm_accuracy():
    """验证 INT8 量化通信的精度损失可接受"""
    # FP16 直接传输
    fp16_result = all_to_all_fp16(tokens)
    
    # INT8 量化传输
    int8_result = all_to_all_int8(tokens)
    
    # 计算相对误差
    rel_error = (fp16_result - int8_result).abs() / fp16_result.abs().mean()
    
    # 允许 1% 误差
    assert rel_error.mean() < 0.01
    print(f"Quantization relative error: {rel_error.mean():.4f}")
```

#### 5.1.3 端到端 MoE 测试 (`test_distributed_moe.py`)

```python
def test_distributed_moe_correctness():
    """对比分布式 MoE 与单卡全专家 MoE 的输出"""
    # 单卡参考（所有专家在一张卡上）
    single_gpu_moe = SingleGPUMoELayer(
        hidden_dim=4096, intermediate_dim=11008,
        num_experts=8, top_k=2
    ).cuda()
    ref_output = single_gpu_moe(input_tokens)
    
    # 分布式版本（专家分布在 8 张卡上）
    dist_moe = DistributedMoELayer(
        hidden_dim=4096, intermediate_dim=11008,
        num_experts=8, top_k=2, expert_parallel_group=ep_group
    ).cuda()
    dist_output = dist_moe(input_tokens)
    
    # 对比
    max_diff = (ref_output - dist_output).abs().max()
    assert max_diff < 1e-2, f"Max diff: {max_diff}"
```

### 5.2 性能测试

#### 5.2.1 通信重叠效率 (`bench_a2a_overlap.py`)

```python
def benchmark_overlap_efficiency():
    """测量通信-计算重叠的效率"""
    
    # 无重叠版本
    t_no_overlap = benchmark_fn(lambda: sequential_moe_forward(...))
    
    # 有重叠版本
    t_overlap = benchmark_fn(lambda: overlapped_moe_forward(...))
    
    # 理论最优（max(通信, 计算)）
    t_comm_only = benchmark_fn(lambda: all_to_all_only(...))
    t_comp_only = benchmark_fn(lambda: expert_compute_only(...))
    t_theoretical = max(t_comm_only, t_comp_only)
    
    print(f"Sequential:  {t_no_overlap:.2f} ms")
    print(f"Overlapped:  {t_overlap:.2f} ms")
    print(f"Theoretical: {t_theoretical:.2f} ms")
    print(f"Overlap efficiency: {t_theoretical / t_overlap * 100:.1f}%")
```

#### 5.2.2 量化通信带宽 (`bench_quantized_comm.py`)

```python
def benchmark_quantized_vs_fp16():
    """对比 FP16 和 INT8 通信的带宽"""
    sizes = [1024, 4096, 16384, 65536]  # token 数
    
    for size in sizes:
        tokens = torch.randn(size, 4096, device='cuda', dtype=torch.float16)
        
        # FP16 通信
        t_fp16 = benchmark_all_to_all(tokens, dtype='fp16')
        
        # INT8 通信
        t_int8 = benchmark_all_to_all(tokens, dtype='int8')
        
        bandwidth_fp16 = (size * 4096 * 2) / t_fp16 / 1e9  # GB/s
        bandwidth_int8 = (size * 4096 * 1) / t_int8 / 1e9  # GB/s
        
        print(f"Tokens: {size:>6} | FP16: {bandwidth_fp16:.2f} GB/s | "
              f"INT8: {bandwidth_int8:.2f} GB/s | Speedup: {t_fp16/t_int8:.2f}x")
```

### 5.3 多卡启动脚本

```bash
#!/bin/bash
# scripts/run_distributed.sh

NUM_GPUS=8
MASTER_ADDR=localhost
MASTER_PORT=29500

torchrun \
    --nproc_per_node=$NUM_GPUS \
    --master_addr=$MASTER_ADDR \
    --master_port=$MASTER_PORT \
    benchmarks/bench_distributed_moe.py \
    --hidden_dim 4096 \
    --intermediate_dim 11008 \
    --num_experts 8 \
    --top_k 2 \
    --batch_size 256 \
    --seq_len 128
```

---

## 六、预期性能目标

### 6.1 通信优化目标

| 优化项 | 基线 (PyTorch) | 目标 | 预期提升 |
|-------|---------------|------|---------|
| **AlltoAll 带宽** | ~10 GB/s | ~14 GB/s | 1.4x |
| **量化通信** | 8 bytes/elem | 4 bytes/elem | 2x 带宽节省 |
| **通信重叠率** | 0% | 70-80% | 隐藏大部分延迟 |

### 6.2 端到端吞吐量目标

| Token 数 | 单卡 (ms) | 8卡无优化 (ms) | 8卡优化后 (ms) | 加速比 |
|---------|----------|---------------|---------------|--------|
| 4096 | 48 | 80 | 55 | 1.45x |
| 8192 | 89 | 140 | 95 | 1.47x |
| 16384 | 175 | 260 | 175 | 1.49x |
| 32768 | 350 | 500 | 340 | 1.47x |

### 6.3 关键指标

```
通信重叠效率 = max(T_comm, T_comp) / T_total >= 75%
量化精度损失 = |Y_fp16 - Y_int8| / |Y_fp16| <= 1%
GPU 利用率 (SM Occupancy) >= 80%
```

---

## 七、实施路线图

### Phase 1: 基础通信 + 延迟基准测试 (1-2 周)
- [ ] `nccl_utils.cu` - NCCL 初始化/销毁
- [ ] `all_to_all.cu` - 基础 AlltoAllv (带 GroupStart/End 防死锁)
- [ ] `bench_raw_bandwidth.py` - **PCIe 延迟/带宽基准测试**
- [ ] `test_all_to_all.py` - 正确性验证

### Phase 2: 通信-计算重叠 (2 周) ⬆️ 优先级提升
- [ ] `overlapped_a2a_gemm.cu` - 双缓冲重叠
- [ ] `distributed_moe_layer.py` - Python 封装
- [ ] `bench_a2a_overlap.py` - 性能验证 (测试 num_batches=2,4,8)

### Phase 3: 量化优化 (1 周) ⬇️ 后置
- [ ] `quantize.cu` - INT8 量化/反量化 kernel (Per-token symmetric)
- [ ] `quantized_a2a.cu` - 量化 AlltoAll
- [ ] `test_quantized_comm.py` - 精度验证 (若精度崩塌改用 block-wise)

### Phase 4: 集成测试 (1 周)
- [ ] 端到端正确性验证
- [ ] 大规模性能测试
- [ ] Nsight 性能分析与优化

---

## 八、风险与备选方案

| 风险 | 影响 | 缓解措施 |
|-----|-----|---------|
| PCIe 带宽瓶颈 | 通信延迟高 | 激进量化 (INT4) + 更多重叠 |
| NCCL API 限制 | 无法灵活控制 | 使用 CUDA IPC / GDRCopy |
| 量化精度损失 | 模型准确率下降 | Per-channel 量化 / Mixed precision |
| 负载不均衡 | GPU 空闲等待 | 动态负载迁移 / Work stealing |

---

*文档版本: 1.0*  
*创建时间: 2026-02-02*  
*Light-MoE 分布式推理方案*
