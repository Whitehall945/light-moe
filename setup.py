"""
Setup script using PyTorch's cpp_extension for CUDA compilation.
Uses system CUDA toolkit for complete header support.
"""

import os
import subprocess
from setuptools import setup, find_packages
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

# System CUDA path
CUDA_HOME = os.environ.get("CUDA_HOME", "/usr/local/cuda")

# Get CUTLASS include path (download if needed)
CUTLASS_URL = "https://github.com/NVIDIA/cutlass/archive/refs/tags/v3.5.1.tar.gz"
CUTLASS_DIR = os.path.join(os.path.dirname(__file__), "third_party", "cutlass")

def get_cutlass_include():
    """Get CUTLASS include directory, downloading if necessary."""
    include_dir = os.path.join(CUTLASS_DIR, "cutlass-3.5.1", "include")
    tools_dir = os.path.join(CUTLASS_DIR, "cutlass-3.5.1", "tools", "util", "include")
    
    if not os.path.exists(include_dir):
        import urllib.request
        import tarfile
        
        os.makedirs(CUTLASS_DIR, exist_ok=True)
        tar_path = os.path.join(CUTLASS_DIR, "cutlass.tar.gz")
        
        print(f"Downloading CUTLASS from {CUTLASS_URL}...")
        urllib.request.urlretrieve(CUTLASS_URL, tar_path)
        
        print("Extracting CUTLASS...")
        with tarfile.open(tar_path, "r:gz") as tar:
            tar.extractall(CUTLASS_DIR)
        
        os.remove(tar_path)
    
    return [include_dir, tools_dir]


# Source files
sources = [
    "csrc/kernels/fused_gate_topk.cu",
    "csrc/kernels/permute.cu",
    "csrc/kernels/grouped_gemm.cu",
    "csrc/distributed/dist_ops.cu",
    "csrc/bindings/bindings.cpp",
]

# Get NCCL paths from PyTorch's nvidia-nccl package
def get_nccl_paths():
    """Get NCCL include and library paths from PyTorch's nvidia-nccl."""
    try:
        import nvidia.nccl
        # nvidia.nccl is a namespace package, use __path__ instead of __file__
        nccl_path = list(nvidia.nccl.__path__)[0]
        include_path = os.path.join(nccl_path, "include")
        lib_path = os.path.join(nccl_path, "lib")
        return include_path, lib_path
    except (ImportError, AttributeError, IndexError):
        # Fallback to system NCCL
        return os.path.join(CUDA_HOME, "include"), os.path.join(CUDA_HOME, "lib64")

NCCL_INCLUDE, NCCL_LIB = get_nccl_paths()
print(f"NCCL include: {NCCL_INCLUDE}")
print(f"NCCL lib: {NCCL_LIB}")

# Include directories - use system CUDA + PyTorch NCCL
include_dirs = [
    os.path.join(os.path.dirname(__file__), "csrc", "include"),
    os.path.join(os.path.dirname(__file__), "csrc", "distributed"),
    os.path.join(CUDA_HOME, "include"),
    NCCL_INCLUDE,  # NCCL headers from PyTorch
] + get_cutlass_include()

print(f"CUDA_HOME: {CUDA_HOME}")
print(f"Include directories: {include_dirs}")

# CUDA flags for Turing architecture
cuda_flags = [
    "-O3",
    "--expt-relaxed-constexpr",
    "-gencode=arch=compute_75,code=sm_75",  # Turing (RTX 2080 Ti)
    "-std=c++17",
    f"-I{CUDA_HOME}/include",
]

setup(
    name="light-moe",
    version="0.1.0",
    packages=find_packages(),
    ext_modules=[
        CUDAExtension(
            name="light_moe._C",
            sources=sources,
            include_dirs=include_dirs,
            extra_compile_args={
                "cxx": ["-O3", "-std=c++17", f"-I{CUDA_HOME}/include"],
                "nvcc": cuda_flags,
            },
            library_dirs=[os.path.join(CUDA_HOME, "lib64"), NCCL_LIB],
            libraries=["nccl"],  # Link NCCL for distributed ops
        ),
    ],
    cmdclass={"build_ext": BuildExtension},
    python_requires=">=3.10",
    install_requires=["torch>=2.0", "numpy"],
)
