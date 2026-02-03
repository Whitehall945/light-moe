# LightMoE: High-Performance Distributed MoE Inference Engine

基于 CuTe/CUTLASS 的高性能分布式 MoE 推理引擎，针对 Turing 架构 (SM75) 优化。

## Features

- 🚀 **Fused Gate + TopK**: 融合 GEMM + Softmax + TopK 为单个 CuTe kernel
- ⚡ **Grouped GEMM + SwiGLU**: CUTLASS GroupedGEMM 内核，融合激活函数
- 🔗 **Native NCCL AlltoAll**: 手写 CUDA 封装的高效 AlltoAll 通信
- 📦 **INT8 Quantized Communication**: 通信量化减少 50% 带宽
- 🔄 **Communication-Compute Overlap**: 流水线隐藏通信延迟
- 🎯 **Turing Optimized**: 针对 RTX 2080 Ti (SM75) 优化

## Performance

| 配置 | vs PyTorch | vs FP16 Serial |
|------|------------|----------------|
| INT8 Overlap (标准) | **1.05x** | 1.34x |
| INT8 Overlap (重负载) | 0.65-0.96x | **1.17-1.31x** |

详细结果见 [BENCHMARK.md](BENCHMARK.md)

## Installation

```bash
# 创建 conda 环境
conda create -n light-moe python=3.10
conda activate light-moe

# 安装依赖
pip install torch ninja

# 安装 LightMoE
pip install -e .
```

## Quick Start

### 单卡 MoE 层

```python
import torch
from light_moe.layers import LightMoELayer

layer = LightMoELayer(
    hidden_dim=2048,
    intermediate_dim=5504,
    num_experts=8,
    top_k=2
).cuda()

x = torch.randn(32, 64, 2048, device='cuda', dtype=torch.float16)
y = layer(x)
```

### 分布式 MoE 层

```python
import torch.distributed as dist
from light_moe.layers import DistributedMoELayer

# 需要先初始化分布式环境
dist.init_process_group(backend='nccl')

layer = DistributedMoELayer(
    hidden_dim=2048,
    intermediate_dim=5504,
    num_experts=8,  # 每 GPU 1 expert
    top_k=2,
    use_quantized_comm=True  # 启用 INT8 通信
).cuda()
```

## Running Tests

```bash
# 功能测试
python -m pytest tests/

# 单个测试
python tests/test_fused_gate_topk.py
python tests/test_moe_layer.py
python tests/test_permute.py
torchrun --nproc_per_node=8 tests/test_distributed_moe.py
```

## Running Benchmarks

```bash
# 分布式 MoE benchmark (标准负载)
torchrun --nproc_per_node=8 benchmarks/bench_distributed_moe.py

# 重负载场景 (compute-heavy)
torchrun --nproc_per_node=8 benchmarks/bench_distributed_moe_heavy.py

# 单卡 kernel benchmarks
python benchmarks/bench_fused_gate_topk.py
python benchmarks/bench_grouped_gemm.py
python benchmarks/bench_moe_layer.py
```

## Project Structure

```
light-moe/
├── light_moe/              # Python package
│   ├── ops/                # Operator interfaces
│   ├── layers/             # High-level modules (MoE layers)
│   └── distributed/        # Distributed communication utilities
├── csrc/                   # CUDA/C++ source
│   ├── kernels/            # CUDA kernels (fused_gate_topk, grouped_gemm, permute)
│   ├── distributed/        # Native NCCL AlltoAll (dist_ops.cu)
│   └── bindings/           # pybind11 bindings
├── tests/                  # Functional tests
├── benchmarks/             # Performance benchmarks
└── BENCHMARK.md            # Detailed benchmark results
```

## Custom CUDA Kernels

| Kernel | File | Description |
|--------|------|-------------|
| Fused Gate+TopK | `fused_gate_topk.cu` | CuTe GEMM + Softmax + TopK |
| Grouped GEMM | `grouped_gemm.cu` | CUTLASS GroupedGEMM + SwiGLU |
| Token Permute | `permute.cu` | Index-based token permutation |
| Native AlltoAll | `dist_ops.cu` | NCCL AlltoAll with routing & INT8 quantization |

## Requirements

- PyTorch >= 2.0
- CUDA >= 11.8
- NVIDIA GPU (Turing SM75 or newer)
- 8 GPUs for distributed benchmarks

## License

MIT License
