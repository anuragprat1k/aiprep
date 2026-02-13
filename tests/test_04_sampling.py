"""
Tests for Exercise 04: Sampling Strategies

Tests verify sampling functions produce valid outputs with expected properties.
All tests run on CPU only with seeded randomness for reproducibility.
"""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import sys

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from tests.conftest import _import_exercise

_mod = _import_exercise("04_sampling")
temperature_scale = _mod.temperature_scale
top_k_filtering = _mod.top_k_filtering
top_p_filtering = _mod.top_p_filtering
sample = _mod.sample
greedy_decode = _mod.greedy_decode


# ============================================================================
# Simple model for testing greedy decode
# ============================================================================


class DeterministicLM(nn.Module):
    """A simple model that always predicts the next token as input_id + 1."""

    def __init__(self, vocab_size=50):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding = nn.Embedding(vocab_size, 32)
        self.linear = nn.Linear(32, vocab_size)

    def forward(self, input_ids):
        x = self.embedding(input_ids)
        return self.linear(x)


class FixedNextTokenLM(nn.Module):
    """A model that always assigns high probability to a fixed token."""

    def __init__(self, vocab_size=50, target_token=7):
        super().__init__()
        self.vocab_size = vocab_size
        self.target_token = target_token

    def forward(self, input_ids):
        batch_size, seq_len = input_ids.shape
        logits = torch.full((batch_size, seq_len, self.vocab_size), -10.0)
        logits[:, :, self.target_token] = 10.0
        return logits


# ============================================================================
# Temperature Tests
# ============================================================================


class TestTemperatureScale:
    """Tests for temperature scaling."""

    def test_identity_at_one(self, tolerance):
        """Temperature 1.0 should not change logits."""
        logits = torch.randn(5, 100)
        result = temperature_scale(logits, 1.0)
        assert torch.allclose(result, logits, **tolerance)

    def test_division(self, tolerance):
        """Temperature should divide logits: [2,4,6]/2 = [1,2,3]."""
        logits = torch.tensor([2.0, 4.0, 6.0])
        result = temperature_scale(logits, 2.0)
        expected = torch.tensor([1.0, 2.0, 3.0])
        assert torch.allclose(result, expected, **tolerance)

    def test_low_temperature_sharpens(self):
        """Low temperature should make distribution more peaked."""
        logits = torch.tensor([1.0, 2.0, 3.0])
        sharp = F.softmax(temperature_scale(logits, 0.1), dim=-1)
        flat = F.softmax(temperature_scale(logits, 10.0), dim=-1)

        # Sharp distribution should have higher max prob
        assert sharp.max() > flat.max()

    def test_high_temperature_flattens(self):
        """High temperature should make distribution approximately uniform."""
        logits = torch.tensor([1.0, 2.0, 3.0])
        result = F.softmax(temperature_scale(logits, 100.0), dim=-1)
        uniform = torch.ones(3) / 3
        assert torch.allclose(result, uniform, atol=0.01)

    def test_invalid_temperature_zero(self):
        """Should raise ValueError for temperature == 0."""
        logits = torch.randn(5)
        with pytest.raises(ValueError):
            temperature_scale(logits, 0.0)

    def test_invalid_temperature_negative(self):
        """Should raise ValueError for negative temperature."""
        logits = torch.randn(5)
        with pytest.raises(ValueError):
            temperature_scale(logits, -1.0)

    def test_batch_input(self, tolerance):
        """Should work with batched input (2D tensor)."""
        logits = torch.randn(4, 100)
        result = temperature_scale(logits, 0.5)
        expected = logits / 0.5
        assert torch.allclose(result, expected, **tolerance)


# ============================================================================
# Top-K Filtering Tests
# ============================================================================


class TestTopKFiltering:
    """Tests for top-k filtering."""

    def test_keeps_top_k(self):
        """Only top-k logits should remain finite; rest should be -inf."""
        logits = torch.tensor([1.0, 5.0, 3.0, 2.0, 4.0])
        result = top_k_filtering(logits, k=3)
        # Top 3 values: 5, 4, 3 at indices 1, 4, 2
        assert result[1] == 5.0  # kept
        assert result[4] == 4.0  # kept
        assert result[2] == 3.0  # kept
        assert result[0] == float("-inf")  # filtered
        assert result[3] == float("-inf")  # filtered

    def test_k_zero_no_filtering(self, tolerance):
        """k=0 should not filter anything."""
        logits = torch.randn(10)
        result = top_k_filtering(logits, k=0)
        assert torch.allclose(result, logits, **tolerance)

    def test_k_greater_than_vocab(self, tolerance):
        """k >= vocab_size should not filter anything."""
        logits = torch.randn(10)
        result = top_k_filtering(logits, k=100)
        assert torch.allclose(result, logits, **tolerance)

    def test_k_one(self):
        """k=1 should keep only the maximum logit."""
        logits = torch.tensor([1.0, 5.0, 3.0, 2.0, 4.0])
        result = top_k_filtering(logits, k=1)
        assert result[1] == 5.0
        assert (result[result != 5.0] == float("-inf")).all()

    def test_batch_dim_exact_count(self):
        """Each row of batched input should have exactly k non-inf values."""
        logits = torch.randn(4, 100)
        result = top_k_filtering(logits, k=10)
        for i in range(4):
            non_inf = (result[i] != float("-inf")).sum()
            assert non_inf == 10, f"Row {i}: expected 10 non-inf, got {non_inf}"

    def test_softmax_after_filtering(self):
        """After top-k + softmax, non-top-k tokens should have zero probability."""
        logits = torch.randn(1, 50)
        filtered = top_k_filtering(logits, k=5)
        probs = F.softmax(filtered, dim=-1)
        # Should have exactly 5 non-zero probabilities
        non_zero = (probs > 1e-8).sum(dim=-1)
        assert non_zero.item() == 5

    def test_values_preserved(self):
        """Top-k should not modify the values of kept logits."""
        logits = torch.tensor([1.0, 5.0, 3.0, 2.0, 4.0])
        result = top_k_filtering(logits, k=2)
        assert result[1] == 5.0  # exact value preserved
        assert result[4] == 4.0  # exact value preserved


# ============================================================================
# Top-P Filtering Tests
# ============================================================================


class TestTopPFiltering:
    """Tests for top-p (nucleus) filtering."""

    def test_p_one_no_filtering(self, tolerance):
        """p=1.0 should not filter anything."""
        logits = torch.randn(10)
        result = top_p_filtering(logits, p=1.0)
        assert torch.allclose(result, logits, **tolerance)

    def test_dominant_token(self):
        """When one token dominates, top-p should keep mostly that token."""
        # Token 0 has >99% probability
        logits = torch.tensor([10.0, 0.0, 0.0, 0.0, 0.0])
        result = top_p_filtering(logits, p=0.9)
        probs_after = F.softmax(result, dim=-1)
        assert probs_after[0] > 0.99

    def test_nucleus_cumulative_probability(self):
        """Kept tokens should cover at least p of the probability mass."""
        logits = torch.randn(100)
        p = 0.9
        result = top_p_filtering(logits, p=p)
        probs = F.softmax(result, dim=-1)
        total_prob = probs[probs > 1e-8].sum()
        assert total_prob >= p - 0.01  # small tolerance

    def test_reduces_candidates(self):
        """Top-p=0.5 should filter out some tokens from a large vocab."""
        torch.manual_seed(42)
        logits = torch.randn(1000)
        result = top_p_filtering(logits, p=0.5)
        num_kept = (result != float("-inf")).sum()
        assert num_kept < 1000, "Top-p 0.5 should filter out some tokens"
        assert num_kept > 0, "Top-p 0.5 should keep at least one token"

    def test_batch_dim(self):
        """Should work with batched input and preserve shape."""
        logits = torch.randn(4, 50)
        result = top_p_filtering(logits, p=0.9)
        assert result.shape == logits.shape
        # Each row should have at least one non-inf value
        for i in range(4):
            assert (result[i] != float("-inf")).any()

    def test_always_keeps_top_token(self):
        """Top-p should always keep at least the highest-probability token."""
        logits = torch.randn(20)
        result = top_p_filtering(logits, p=0.01)
        # Even with very small p, the top token should remain
        top_idx = logits.argmax()
        assert result[top_idx] != float("-inf")


# ============================================================================
# Sample Tests
# ============================================================================


class TestSample:
    """Tests for the full sampling pipeline."""

    def test_output_shape(self):
        """Output should have shape (batch_size,)."""
        logits = torch.randn(4, 100)
        result = sample(logits)
        assert result.shape == (4,)

    def test_valid_token_ids(self):
        """Sampled tokens should be valid indices in [0, vocab_size)."""
        vocab_size = 100
        logits = torch.randn(4, vocab_size)
        result = sample(logits)
        assert (result >= 0).all()
        assert (result < vocab_size).all()

    def test_low_temp_more_deterministic(self):
        """Very low temperature should almost always pick the argmax token."""
        logits = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0]])
        logits = logits.expand(100, -1)

        low_temp_samples = []
        for _ in range(50):
            s = sample(logits, temperature=0.01)
            low_temp_samples.append(s[0].item())

        # With very low temperature, should almost always pick token 4
        most_common = max(set(low_temp_samples), key=low_temp_samples.count)
        assert most_common == 4

    def test_top_k_restricts_tokens(self):
        """With top_k=1, should always pick the argmax."""
        logits = torch.tensor([[1.0, 5.0, 3.0, 2.0, 4.0]])
        result = sample(logits, top_k=1)
        assert result.item() == 1  # index of max value

    def test_full_pipeline(self):
        """Test the full pipeline: temp + top_k + top_p produces valid output."""
        logits = torch.randn(2, 50)
        result = sample(logits, temperature=0.8, top_k=10, top_p=0.9)
        assert result.shape == (2,)
        assert (result >= 0).all()
        assert (result < 50).all()


# ============================================================================
# Greedy Decode Tests
# ============================================================================


class TestGreedyDecode:
    """Tests for autoregressive greedy decoding."""

    def test_output_length(self):
        """Output should have length prompt_len + max_new_tokens."""
        model = FixedNextTokenLM(vocab_size=50, target_token=7)
        input_ids = torch.tensor([[1, 2, 3]])
        max_new = 5
        result = greedy_decode(model, input_ids, max_new_tokens=max_new)
        assert result.shape == (1, 3 + max_new)

    def test_prompt_preserved(self):
        """The original prompt should be preserved in the output."""
        model = FixedNextTokenLM(vocab_size=50, target_token=7)
        input_ids = torch.tensor([[1, 2, 3]])
        result = greedy_decode(model, input_ids, max_new_tokens=5)
        assert torch.equal(result[:, :3], input_ids)

    def test_fixed_token_model(self):
        """With FixedNextTokenLM, all generated tokens should be the target."""
        target = 7
        model = FixedNextTokenLM(vocab_size=50, target_token=target)
        input_ids = torch.tensor([[1, 2, 3]])
        result = greedy_decode(model, input_ids, max_new_tokens=10)
        generated = result[:, 3:]
        assert (generated == target).all()

    def test_deterministic(self):
        """Greedy decode should produce the same output every time."""
        model = FixedNextTokenLM(vocab_size=50, target_token=7)
        input_ids = torch.tensor([[1, 2, 3]])
        result1 = greedy_decode(model, input_ids, max_new_tokens=5)
        result2 = greedy_decode(model, input_ids, max_new_tokens=5)
        assert torch.equal(result1, result2)

    def test_eos_early_stopping(self):
        """Should stop early when EOS token is generated."""
        eos_id = 7
        model = FixedNextTokenLM(vocab_size=50, target_token=eos_id)
        input_ids = torch.tensor([[1, 2, 3]])
        result = greedy_decode(
            model, input_ids, max_new_tokens=100, eos_token_id=eos_id
        )
        # Should stop after generating one EOS token (not generate 100 tokens)
        assert result.shape[1] <= 3 + 5, (
            f"Expected early stopping but got {result.shape[1]} tokens"
        )

    def test_batch_decoding(self):
        """Should work with batched input (multiple sequences)."""
        model = FixedNextTokenLM(vocab_size=50, target_token=7)
        input_ids = torch.tensor([[1, 2, 3], [4, 5, 6]])
        result = greedy_decode(model, input_ids, max_new_tokens=5)
        assert result.shape[0] == 2
        assert result.shape[1] == 8  # 3 prompt + 5 generated

    def test_no_grad_context(self):
        """Greedy decode should not accumulate gradients."""
        model = FixedNextTokenLM(vocab_size=50, target_token=7)
        input_ids = torch.tensor([[1, 2, 3]])
        result = greedy_decode(model, input_ids, max_new_tokens=5)
        assert not result.requires_grad

    def test_does_not_mutate_input(self):
        """Greedy decode should not modify the input_ids tensor."""
        model = FixedNextTokenLM(vocab_size=50, target_token=7)
        input_ids = torch.tensor([[1, 2, 3]])
        input_ids_clone = input_ids.clone()
        greedy_decode(model, input_ids, max_new_tokens=5)
        assert torch.equal(input_ids, input_ids_clone)
