"""
Unit tests for Token Permute/Unpermute operators
"""

import pytest
import torch

from light_moe.ops.permute import (
    permute_tokens_torch,
    unpermute_tokens_torch,
    permute_tokens,
    unpermute_tokens,
)


class TestPermuteTokensTorch:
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
        expert_indices = torch.randint(0, num_experts, (num_tokens, top_k), dtype=torch.int32)
        
        return hidden_states, expert_indices, num_experts
    
    def test_permute_output_shapes(self, setup_tensors):
        """Test permuted tensor shapes"""
        hidden_states, expert_indices, num_experts = setup_tensors
        num_tokens = hidden_states.size(0)
        hidden_dim = hidden_states.size(1)
        top_k = expert_indices.size(1)
        
        permuted, sorted_indices, expert_offsets = permute_tokens_torch(
            hidden_states, expert_indices, num_experts
        )
        
        assert permuted.shape == (num_tokens * top_k, hidden_dim)
        assert sorted_indices.shape == (num_tokens * top_k,)
        assert expert_offsets.shape == (num_experts + 1,)
    
    def test_expert_offsets_valid(self, setup_tensors):
        """Test that expert offsets are valid cumsum"""
        hidden_states, expert_indices, num_experts = setup_tensors
        num_tokens = hidden_states.size(0)
        top_k = expert_indices.size(1)
        
        _, _, expert_offsets = permute_tokens_torch(
            hidden_states, expert_indices, num_experts
        )
        
        # First offset should be 0
        assert expert_offsets[0] == 0
        
        # Last offset should be total tokens
        assert expert_offsets[-1] == num_tokens * top_k
        
        # Offsets should be non-decreasing
        for i in range(num_experts):
            assert expert_offsets[i + 1] >= expert_offsets[i]
    
    def test_permute_unpermute_roundtrip(self, setup_tensors):
        """Test that permute -> unpermute recovers original (weighted)"""
        hidden_states, expert_indices, num_experts = setup_tensors
        num_tokens = hidden_states.size(0)
        top_k = expert_indices.size(1)
        
        # Create uniform weights for round-trip test
        topk_weights = torch.ones(num_tokens, top_k, dtype=torch.float32) / top_k
        
        # Permute
        permuted, sorted_indices, _ = permute_tokens_torch(
            hidden_states, expert_indices, num_experts
        )
        
        # Unpermute
        recovered = unpermute_tokens_torch(
            permuted, sorted_indices, topk_weights, num_tokens
        )
        
        # Should recover original (with uniform weights, it's just the mean of top_k copies)
        assert recovered.shape == hidden_states.shape
        assert torch.allclose(recovered.float(), hidden_states.float(), atol=1e-3, rtol=1e-2)
    
    def test_expert_grouping(self, setup_tensors):
        """Test that tokens are properly grouped by expert"""
        hidden_states, expert_indices, num_experts = setup_tensors
        
        _, sorted_indices, expert_offsets = permute_tokens_torch(
            hidden_states, expert_indices, num_experts
        )
        
        # Flatten expert indices
        flat_experts = expert_indices.view(-1)
        
        # For each expert, check that all tokens in its range have that expert
        for e in range(num_experts):
            start = expert_offsets[e].item()
            end = expert_offsets[e + 1].item()
            
            for pos in range(start, end):
                orig_idx = sorted_indices[pos].item()
                assert flat_experts[orig_idx] == e


class TestUnpermuteTokensTorch:
    """Test unpermute operation"""
    
    def test_weighted_sum(self):
        """Test that unpermute correctly applies weighted sum"""
        torch.manual_seed(42)
        
        num_tokens = 4
        hidden_dim = 8
        top_k = 2
        num_experts = 4
        
        hidden_states = torch.randn(num_tokens, hidden_dim, dtype=torch.float16)
        expert_indices = torch.randint(0, num_experts, (num_tokens, top_k), dtype=torch.int32)
        topk_weights = torch.rand(num_tokens, top_k, dtype=torch.float32)
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
        
        # Permute
        permuted, sorted_indices, _ = permute_tokens_torch(
            hidden_states, expert_indices, num_experts
        )
        
        # Simulate expert processing (identity for test)
        expert_output = permuted
        
        # Unpermute with weights
        output = unpermute_tokens_torch(
            expert_output, sorted_indices, topk_weights, num_tokens
        )
        
        # Manual computation for verification
        expected = torch.zeros_like(hidden_states).float()
        for t in range(num_tokens):
            for k in range(top_k):
                expected[t] += hidden_states[t].float() * topk_weights[t, k]
        
        assert torch.allclose(output.float(), expected.float(), atol=1e-3, rtol=1e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
class TestPermuteCUDA:
    """Test CUDA implementation"""
    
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
        expert_indices = torch.randint(
            0, num_experts, (num_tokens, top_k), dtype=torch.int32, device='cuda'
        )
        topk_weights = torch.rand(
            num_tokens, top_k, dtype=torch.float32, device='cuda'
        )
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
        
        return hidden_states, expert_indices, topk_weights, num_experts
    
    def test_cuda_permute(self, setup_cuda_tensors):
        """Test CUDA permute output on CUDA device"""
        hidden_states, expert_indices, _, num_experts = setup_cuda_tensors
        
        permuted, sorted_indices, expert_offsets = permute_tokens(
            hidden_states, expert_indices, num_experts
        )
        
        assert permuted.is_cuda
        assert sorted_indices.is_cuda
        assert expert_offsets.is_cuda
    
    def test_cuda_vs_torch_permute(self, setup_cuda_tensors):
        """Compare CUDA permute with PyTorch reference"""
        hidden_states, expert_indices, _, num_experts = setup_cuda_tensors
        
        # PyTorch reference
        torch_permuted, torch_sorted, torch_offsets = permute_tokens_torch(
            hidden_states.cpu(), expert_indices.cpu(), num_experts
        )
        
        # CUDA (or fallback)
        cuda_permuted, cuda_sorted, cuda_offsets = permute_tokens(
            hidden_states, expert_indices, num_experts
        )
        
        # Compare offsets (should be exact)
        assert torch.equal(cuda_offsets.cpu(), torch_offsets)
        
        # Permuted tensors may have different ordering within each expert group
        # But the set of tokens for each expert should be the same
        for e in range(num_experts):
            t_start, t_end = torch_offsets[e].item(), torch_offsets[e + 1].item()
            c_start, c_end = cuda_offsets[e].cpu().item(), cuda_offsets[e + 1].cpu().item()
            
            # Same number of tokens per expert
            assert t_end - t_start == c_end - c_start


@pytest.mark.parametrize("num_tokens", [8, 32, 128])
@pytest.mark.parametrize("hidden_dim", [256, 512])
@pytest.mark.parametrize("num_experts", [4, 8])
@pytest.mark.parametrize("top_k", [1, 2])
def test_various_configurations(num_tokens, hidden_dim, num_experts, top_k):
    """Test various model configurations"""
    torch.manual_seed(42)
    
    hidden_states = torch.randn(num_tokens, hidden_dim, dtype=torch.float16)
    expert_indices = torch.randint(0, num_experts, (num_tokens, top_k), dtype=torch.int32)
    topk_weights = torch.rand(num_tokens, top_k, dtype=torch.float32)
    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    
    # Permute
    permuted, sorted_indices, expert_offsets = permute_tokens_torch(
        hidden_states, expert_indices, num_experts
    )
    
    assert permuted.shape == (num_tokens * top_k, hidden_dim)
    
    # Unpermute
    output = unpermute_tokens_torch(
        permuted, sorted_indices, topk_weights, num_tokens
    )
    
    assert output.shape == hidden_states.shape
