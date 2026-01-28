# Light-MoE: High-Performance Pipeline Parallel MoE Inference Engine

基于 CuTe/CUTLASS 的高性能 MoE 推理引擎。

## Features

- 🚀 **Fused Gate + TopK Operator**: 融合 Gate GEMM、Softmax、TopK 为单个 kernel
- 📊 **Token Permutation**: 高效的 token 重排算子
- ⚡ **Turing Optimized**: 针对 RTX 2080 Ti (SM75) 优化

## Installation

```bash
conda activate light-moe
pip install -e .
```

## Quick Start

```python
import torch
from light_moe.ops import fused_gate_topk

# Example: Fused Gate + TopK
hidden_states = torch.randn(32, 128, 4096, device='cuda', dtype=torch.float16)
gate_weight = torch.randn(8, 4096, device='cuda', dtype=torch.float16)

topk_weights, topk_indices = fused_gate_topk(hidden_states, gate_weight, top_k=2)
```

## Project Structure

```
light-moe/
├── light_moe/           # Python package
│   ├── ops/             # Operator interfaces
│   └── layers/          # High-level modules
├── csrc/                # CUDA/C++ source
│   ├── kernels/         # CUDA kernels
│   └── bindings/        # pybind11 bindings
├── tests/               # Unit tests
└── benchmarks/          # Performance benchmarks
```

## License

MIT License
