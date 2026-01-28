"""
Benchmarking Utilities

Tools for measuring kernel performance and comparing implementations.
"""

from typing import Callable, Dict, List, Optional
import torch
import time


def benchmark_op(
    fn: Callable,
    *args,
    warmup: int = 10,
    runs: int = 100,
    **kwargs,
) -> Dict[str, float]:
    """
    Benchmark a CUDA operation.
    
    Args:
        fn: Function to benchmark
        *args: Arguments to pass to fn
        warmup: Number of warmup iterations
        runs: Number of timed iterations
        **kwargs: Keyword arguments to pass to fn
        
    Returns:
        Dict with timing statistics (mean, std, min, max in milliseconds)
    """
    # Warmup
    for _ in range(warmup):
        fn(*args, **kwargs)
    
    torch.cuda.synchronize()
    
    # Timed runs
    times = []
    for _ in range(runs):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        
        start.record()
        fn(*args, **kwargs)
        end.record()
        
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    
    times = torch.tensor(times)
    
    return {
        "mean_ms": times.mean().item(),
        "std_ms": times.std().item(),
        "min_ms": times.min().item(),
        "max_ms": times.max().item(),
    }


def print_benchmark_results(
    results: Dict[str, Dict[str, float]],
    title: str = "Benchmark Results",
):
    """
    Pretty print benchmark results.
    
    Args:
        results: Dict mapping implementation name to timing stats
        title: Title for the benchmark table
    """
    print(f"\n{'=' * 60}")
    print(f"{title:^60}")
    print(f"{'=' * 60}")
    print(f"{'Implementation':<20} {'Mean (ms)':<12} {'Std (ms)':<12} {'Speedup':<12}")
    print(f"{'-' * 60}")
    
    # Find baseline (first entry)
    baseline_mean = None
    for name, stats in results.items():
        if baseline_mean is None:
            baseline_mean = stats["mean_ms"]
            speedup = 1.0
        else:
            speedup = baseline_mean / stats["mean_ms"]
        
        print(f"{name:<20} {stats['mean_ms']:<12.4f} {stats['std_ms']:<12.4f} {speedup:<12.2f}x")
    
    print(f"{'=' * 60}\n")


def roofline_analysis(
    op_bytes: int,
    op_flops: int,
    time_ms: float,
    device: str = "RTX 2080 Ti",
) -> Dict[str, float]:
    """
    Perform roofline model analysis.
    
    Args:
        op_bytes: Total bytes read/written
        op_flops: Total floating point operations
        time_ms: Execution time in milliseconds
        device: GPU device name for peak performance lookup
        
    Returns:
        Dict with arithmetic intensity, achieved bandwidth/FLOPS, and efficiency
    """
    # RTX 2080 Ti specs
    PEAK_BANDWIDTH_GB = 616  # GB/s
    PEAK_FP16_TFLOPS = 107.6  # TFLOPS (with Tensor Cores)
    PEAK_FP32_TFLOPS = 13.45  # TFLOPS
    
    time_s = time_ms / 1000.0
    
    # Arithmetic intensity (FLOPs per byte)
    ai = op_flops / op_bytes if op_bytes > 0 else 0
    
    # Achieved performance
    achieved_bandwidth = op_bytes / time_s / 1e9  # GB/s
    achieved_flops = op_flops / time_s / 1e12  # TFLOPS
    
    # Efficiency
    bandwidth_efficiency = achieved_bandwidth / PEAK_BANDWIDTH_GB * 100
    compute_efficiency = achieved_flops / PEAK_FP32_TFLOPS * 100
    
    # Determine if memory or compute bound
    roofline_flops = min(PEAK_FP32_TFLOPS, PEAK_BANDWIDTH_GB * ai / 1000)
    is_memory_bound = ai < PEAK_FP32_TFLOPS / PEAK_BANDWIDTH_GB * 1000
    
    return {
        "arithmetic_intensity": ai,
        "achieved_bandwidth_gb": achieved_bandwidth,
        "achieved_flops_tflops": achieved_flops,
        "bandwidth_efficiency_%": bandwidth_efficiency,
        "compute_efficiency_%": compute_efficiency,
        "is_memory_bound": is_memory_bound,
    }
