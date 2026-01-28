"""
Unit tests for Fused Gate + TopK operator

Tests both the PyTorch reference implementation and CUDA kernel (if available).
"""

import pytest
import torch
import torch.nn.functional as F

from light_moe.ops.fused_gate_topk import fused_gate_topk_torch, fused_gate_topk


class TestFusedGateTopKTorch:
    """Test PyTorch reference implementation"""
    
    @pytest.fixture
    def setup_tensors(self):
        """Create test tensors"""
        torch.manual_seed(42)
        
        num_tokens = 32
        hidden_dim = 256
        num_experts = 8
        top_k = 2
        
        hidden_states = torch.randn(num_tokens, hidden_dim, dtype=torch.float16)
        gate_weight = torch.randn(num_experts, hidden_dim, dtype=torch.float16)
        
        return hidden_states, gate_weight, top_k
    
    def test_output_shapes(self, setup_tensors):
        """Test output tensor shapes"""
        hidden_states, gate_weight, top_k = setup_tensors
        num_tokens = hidden_states.size(0)
        
        topk_weights, topk_indices = fused_gate_topk_torch(
            hidden_states, gate_weight, top_k
        )
        
        assert topk_weights.shape == (num_tokens, top_k)
        assert topk_indices.shape == (num_tokens, top_k)
    
    def test_output_dtypes(self, setup_tensors):
        """Test output tensor dtypes"""
        hidden_states, gate_weight, top_k = setup_tensors
        
        topk_weights, topk_indices = fused_gate_topk_torch(
            hidden_states, gate_weight, top_k
        )
        
        assert topk_weights.dtype == torch.float32
        assert topk_indices.dtype == torch.int32
    
    def test_weights_normalized(self, setup_tensors):
        """Test that topk weights sum to 1"""
        hidden_states, gate_weight, top_k = setup_tensors
        
        topk_weights, _ = fused_gate_topk_torch(
            hidden_states, gate_weight, top_k
        )
        
        weight_sums = topk_weights.sum(dim=-1)
        assert torch.allclose(weight_sums, torch.ones_like(weight_sums), atol=1e-5)
    
    def test_weights_positive(self, setup_tensors):
        """Test that all weights are positive"""
        hidden_states, gate_weight, top_k = setup_tensors
        
        topk_weights, _ = fused_gate_topk_torch(
            hidden_states, gate_weight, top_k
        )
        
        assert (topk_weights >= 0).all()
    
    def test_indices_valid_range(self, setup_tensors):
        """Test that expert indices are in valid range"""
        hidden_states, gate_weight, top_k = setup_tensors
        num_experts = gate_weight.size(0)
        
        _, topk_indices = fused_gate_topk_torch(
            hidden_states, gate_weight, top_k
        )
        
        assert (topk_indices >= 0).all()
        assert (topk_indices < num_experts).all()
    
    def test_indices_unique_per_token(self, setup_tensors):
        """Test that each token selects unique experts"""
        hidden_states, gate_weight, top_k = setup_tensors
        
        _, topk_indices = fused_gate_topk_torch(
            hidden_states, gate_weight, top_k
        )
        
        # Check that indices are unique within each row
        for i in range(topk_indices.size(0)):
            unique_count = len(topk_indices[i].unique())
            assert unique_count == top_k
    
    def test_3d_input(self):
        """Test with 3D input (batch, seq_len, hidden_dim)"""
        torch.manual_seed(42)
        
        batch = 4
        seq_len = 16
        hidden_dim = 256
        num_experts = 8
        top_k = 2
        
        hidden_states = torch.randn(batch, seq_len, hidden_dim, dtype=torch.float16)
        gate_weight = torch.randn(num_experts, hidden_dim, dtype=torch.float16)
        
        topk_weights, topk_indices = fused_gate_topk_torch(
            hidden_states, gate_weight, top_k
        )
        
        assert topk_weights.shape == (batch * seq_len, top_k)
        assert topk_indices.shape == (batch * seq_len, top_k)
    
    def test_correctness_against_manual(self):
        """Test against manual step-by-step computation"""
        torch.manual_seed(42)
        
        num_tokens = 4
        hidden_dim = 8
        num_experts = 4
        top_k = 2
        
        hidden_states = torch.randn(num_tokens, hidden_dim, dtype=torch.float32)
        gate_weight = torch.randn(num_experts, hidden_dim, dtype=torch.float32)
        
        # Manual computation
        gate_logits = hidden_states @ gate_weight.T
        gate_probs = F.softmax(gate_logits, dim=-1)
        expected_weights, expected_indices = torch.topk(gate_probs, k=top_k, dim=-1)
        expected_weights = expected_weights / expected_weights.sum(dim=-1, keepdim=True)
        
        # Our implementation
        topk_weights, topk_indices = fused_gate_topk_torch(
            hidden_states.half(), gate_weight.half(), top_k
        )
        
        # Compare (with tolerance for fp16)
        assert torch.allclose(topk_weights, expected_weights.float(), atol=1e-3, rtol=1e-2)
        assert (topk_indices == expected_indices).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
class TestFusedGateTopKCUDA:
    """Test CUDA implementation against PyTorch reference"""
    
    @pytest.fixture
    def setup_cuda_tensors(self):
        """Create test tensors on CUDA"""
        torch.manual_seed(42)
        
        num_tokens = 64
        hidden_dim = 512
        num_experts = 8
        top_k = 2
        
        hidden_states = torch.randn(
            num_tokens, hidden_dim, dtype=torch.float16, device='cuda'
        )
        gate_weight = torch.randn(
            num_experts, hidden_dim, dtype=torch.float16, device='cuda'
        )
        
        return hidden_states, gate_weight, top_k
    
    def test_cuda_vs_torch(self, setup_cuda_tensors):
        """Compare CUDA kernel output with PyTorch reference"""
        hidden_states, gate_weight, top_k = setup_cuda_tensors
        
        # PyTorch reference
        torch_weights, torch_indices = fused_gate_topk_torch(
            hidden_states, gate_weight, top_k
        )
        
        # CUDA kernel (or fallback)
        cuda_weights, cuda_indices = fused_gate_topk(
            hidden_states, gate_weight, top_k
        )
        
        # Move to same device for comparison
        torch_weights = torch_weights.to(cuda_weights.device)
        torch_indices = torch_indices.to(cuda_indices.device)
        
        # Compare weights (allowing some tolerance due to different computation order)
        assert torch.allclose(cuda_weights, torch_weights, atol=1e-2, rtol=1e-2)
        
        # Compare indices
        assert (cuda_indices == torch_indices).all()
    
    def test_cuda_output_on_cuda(self, setup_cuda_tensors):
        """Test that output tensors are on CUDA"""
        hidden_states, gate_weight, top_k = setup_cuda_tensors
        
        topk_weights, topk_indices = fused_gate_topk(
            hidden_states, gate_weight, top_k
        )
        
        assert topk_weights.is_cuda
        assert topk_indices.is_cuda


@pytest.mark.parametrize("num_tokens", [1, 32, 128, 512])
@pytest.mark.parametrize("hidden_dim", [256, 512, 1024])
@pytest.mark.parametrize("num_experts", [4, 8, 16])
@pytest.mark.parametrize("top_k", [1, 2, 4])
def test_various_configurations(num_tokens, hidden_dim, num_experts, top_k):
    """Test various model configurations"""
    if top_k > num_experts:
        pytest.skip("top_k > num_experts")
    
    torch.manual_seed(42)
    
    hidden_states = torch.randn(num_tokens, hidden_dim, dtype=torch.float16)
    gate_weight = torch.randn(num_experts, hidden_dim, dtype=torch.float16)
    
    topk_weights, topk_indices = fused_gate_topk_torch(
        hidden_states, gate_weight, top_k
    )
    
    assert topk_weights.shape == (num_tokens, top_k)
    assert topk_indices.shape == (num_tokens, top_k)
    assert torch.allclose(topk_weights.sum(dim=-1), torch.ones(num_tokens), atol=1e-5)
