"""
End-to-end tests for LightMoELayer

Verifies that LightMoELayer produces the same output as the reference implementation
within acceptable numerical tolerance.
"""

import torch
import torch.nn.functional as F
import pytest
from light_moe.layers import LightMoELayer, MoELayerReference


def copy_weights(src: MoELayerReference, dst: LightMoELayer):
    """Copy weights from reference to optimized layer"""
    with torch.no_grad():
        dst.gate_weight.copy_(src.gate_weight)
        dst.gate_proj.copy_(src.gate_proj)
        dst.up_proj.copy_(src.up_proj)
        dst.down_proj.copy_(src.down_proj)
        dst._gate_up_packed = None  # Force recompute


def test_moe_layer_basic():
    """Basic functionality test"""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    
    torch.manual_seed(42)
    
    # Small config for quick test
    batch_size = 2
    seq_len = 16
    hidden_dim = 256
    intermediate_dim = 512
    num_experts = 4
    top_k = 2
    
    # Create layers
    ref_layer = MoELayerReference(
        hidden_dim, intermediate_dim, num_experts, top_k
    ).cuda()
    
    opt_layer = LightMoELayer(
        hidden_dim, intermediate_dim, num_experts, top_k
    ).cuda()
    
    # Copy weights
    copy_weights(ref_layer, opt_layer)
    
    # Input
    x = torch.randn(batch_size, seq_len, hidden_dim, device='cuda', dtype=torch.float16)
    
    # Forward
    with torch.no_grad():
        out_ref = ref_layer(x)
        out_opt = opt_layer(x)
    
    # Check
    max_diff = (out_ref - out_opt).abs().max().item()
    print(f"Max diff: {max_diff:.6f}")
    
    # FP16 tolerance
    assert max_diff < 1e-2, f"Output mismatch: max diff = {max_diff}"
    print("✓ Basic test passed!")


@pytest.mark.parametrize("batch_size", [1, 4])
@pytest.mark.parametrize("seq_len", [32, 64])
@pytest.mark.parametrize("hidden_dim", [512, 1024])
@pytest.mark.parametrize("num_experts", [4, 8])
@pytest.mark.parametrize("top_k", [1, 2])
def test_moe_layer_correctness(batch_size, seq_len, hidden_dim, num_experts, top_k):
    """Parameterized correctness test"""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    
    torch.manual_seed(42)
    
    intermediate_dim = hidden_dim * 2
    
    # Create layers
    ref_layer = MoELayerReference(
        hidden_dim, intermediate_dim, num_experts, top_k
    ).cuda()
    
    opt_layer = LightMoELayer(
        hidden_dim, intermediate_dim, num_experts, top_k
    ).cuda()
    
    copy_weights(ref_layer, opt_layer)
    
    # Input
    x = torch.randn(batch_size, seq_len, hidden_dim, device='cuda', dtype=torch.float16)
    
    # Forward
    with torch.no_grad():
        out_ref = ref_layer(x)
        out_opt = opt_layer(x)
    
    # Check
    max_diff = (out_ref - out_opt).abs().max().item()
    
    # FP16 has limited precision, use relaxed tolerance
    # 1e-2 is reasonable for accumulated FP16 operations
    assert max_diff < 1e-2, \
        f"Output mismatch for config ({batch_size}, {seq_len}, {hidden_dim}, {num_experts}, {top_k}): max diff = {max_diff}"


def test_moe_layer_2d_input():
    """Test with 2D input [num_tokens, hidden_dim]"""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    
    torch.manual_seed(42)
    
    num_tokens = 64
    hidden_dim = 512
    intermediate_dim = 1024
    num_experts = 4
    top_k = 2
    
    ref_layer = MoELayerReference(
        hidden_dim, intermediate_dim, num_experts, top_k
    ).cuda()
    
    opt_layer = LightMoELayer(
        hidden_dim, intermediate_dim, num_experts, top_k
    ).cuda()
    
    copy_weights(ref_layer, opt_layer)
    
    # 2D input
    x = torch.randn(num_tokens, hidden_dim, device='cuda', dtype=torch.float16)
    
    with torch.no_grad():
        out_ref = ref_layer(x)
        out_opt = opt_layer(x)
    
    max_diff = (out_ref - out_opt).abs().max().item()
    assert max_diff < 1e-2, f"2D input test failed: max diff = {max_diff}"
    print("✓ 2D input test passed!")


def test_moe_layer_dtype_preservation():
    """Test that output dtype matches input dtype"""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    
    torch.manual_seed(42)
    
    hidden_dim = 256
    intermediate_dim = 512
    num_experts = 4
    top_k = 2
    
    layer = LightMoELayer(hidden_dim, intermediate_dim, num_experts, top_k).cuda()
    
    # Test fp16
    x_fp16 = torch.randn(2, 16, hidden_dim, device='cuda', dtype=torch.float16)
    out_fp16 = layer(x_fp16)
    assert out_fp16.dtype == torch.float16, "FP16 dtype not preserved"
    
    # Test fp32
    x_fp32 = torch.randn(2, 16, hidden_dim, device='cuda', dtype=torch.float32)
    out_fp32 = layer(x_fp32)
    assert out_fp32.dtype == torch.float32, "FP32 dtype not preserved"
    
    print("✓ Dtype preservation test passed!")


if __name__ == "__main__":
    print("=" * 60)
    print("LightMoELayer End-to-End Tests")
    print("=" * 60)
    
    test_moe_layer_basic()
    test_moe_layer_2d_input()
    test_moe_layer_dtype_preservation()
    
    # Run a few parameterized tests
    for num_experts in [4, 8]:
        for top_k in [1, 2]:
            test_moe_layer_correctness(2, 32, 512, num_experts, top_k)
            print(f"✓ Correctness test passed: experts={num_experts}, top_k={top_k}")
    
    print("=" * 60)
    print("ALL TESTS PASSED!")
    print("=" * 60)
