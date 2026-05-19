"""
Tests for NumPy Exercise 04: Sampling Strategies

Self-contained: verifies properties + a pure-NumPy reference. No torch.

Randomness uses the GLOBAL numpy RNG controlled by the autouse
`np.random.seed(42)` fixture in tests_np/conftest.py. Distributional checks
verify support / membership / ordering properties rather than exact float
frequencies, and use ample sample counts so they are deterministic-pass
under the seed (non-flaky).

The torch `test_no_grad_context` test has no NumPy analogue (no autograd);
it is replaced by an output-validity property check.
"""

import os
import sys

import numpy as np
import pytest

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from exercises.np_nn import Linear, Module, softmax
from tests_np.conftest import _import_exercise_np

_mod = _import_exercise_np("04_sampling")
temperature_scale = _mod.temperature_scale
top_k_filtering = _mod.top_k_filtering
top_p_filtering = _mod.top_p_filtering
sample = _mod.sample
greedy_decode = _mod.greedy_decode


# ============================================================================
# Simple models for testing greedy decode
# ============================================================================


class DeterministicLM(Module):
    """A simple model with embedding + linear (output is input-derived)."""

    def __init__(self, vocab_size=50):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding = np.random.randn(vocab_size, 32)
        self.linear = Linear(32, vocab_size)

    def forward(self, input_ids):
        x = self.embedding[input_ids]
        return self.linear(x)


class FixedNextTokenLM(Module):
    """A model that always assigns high probability to a fixed token."""

    def __init__(self, vocab_size=50, target_token=7):
        super().__init__()
        self.vocab_size = vocab_size
        self.target_token = target_token

    def forward(self, input_ids):
        batch_size, seq_len = input_ids.shape
        logits = np.full((batch_size, seq_len, self.vocab_size), -10.0)
        logits[:, :, self.target_token] = 10.0
        return logits


# ============================================================================
# Temperature Tests
# ============================================================================


class TestTemperatureScale:
    """Tests for temperature scaling."""

    def test_identity_at_one(self, tolerance):
        """Temperature 1.0 should not change logits."""
        logits = np.random.randn(5, 100)
        result = temperature_scale(logits, 1.0)
        assert np.allclose(result, logits, **tolerance)

    def test_division(self, tolerance):
        """Temperature should divide logits: [2,4,6]/2 = [1,2,3]."""
        logits = np.array([2.0, 4.0, 6.0])
        result = temperature_scale(logits, 2.0)
        expected = np.array([1.0, 2.0, 3.0])
        assert np.allclose(result, expected, **tolerance)

    def test_low_temperature_sharpens(self):
        """Low temperature should make distribution more peaked."""
        logits = np.array([1.0, 2.0, 3.0])
        sharp = softmax(temperature_scale(logits, 0.1), axis=-1)
        flat = softmax(temperature_scale(logits, 10.0), axis=-1)
        assert sharp.max() > flat.max()

    def test_high_temperature_flattens(self):
        """High temperature should make distribution approximately uniform."""
        logits = np.array([1.0, 2.0, 3.0])
        result = softmax(temperature_scale(logits, 100.0), axis=-1)
        uniform = np.ones(3) / 3
        assert np.allclose(result, uniform, atol=0.01)

    def test_invalid_temperature_zero(self):
        """Should raise ValueError for temperature == 0."""
        logits = np.random.randn(5)
        with pytest.raises(ValueError):
            temperature_scale(logits, 0.0)

    def test_invalid_temperature_negative(self):
        """Should raise ValueError for negative temperature."""
        logits = np.random.randn(5)
        with pytest.raises(ValueError):
            temperature_scale(logits, -1.0)

    def test_batch_input(self, tolerance):
        """Should work with batched input (2D array)."""
        logits = np.random.randn(4, 100)
        result = temperature_scale(logits, 0.5)
        expected = logits / 0.5
        assert np.allclose(result, expected, **tolerance)


# ============================================================================
# Top-K Filtering Tests
# ============================================================================


class TestTopKFiltering:
    """Tests for top-k filtering."""

    def test_keeps_top_k(self):
        """Only top-k logits should remain finite; rest should be -inf."""
        logits = np.array([1.0, 5.0, 3.0, 2.0, 4.0])
        result = top_k_filtering(logits, k=3)
        # Top 3 values: 5, 4, 3 at indices 1, 4, 2
        assert result[1] == 5.0  # kept
        assert result[4] == 4.0  # kept
        assert result[2] == 3.0  # kept
        assert result[0] == -np.inf  # filtered
        assert result[3] == -np.inf  # filtered

    def test_k_zero_no_filtering(self, tolerance):
        """k=0 should not filter anything."""
        logits = np.random.randn(10)
        result = top_k_filtering(logits, k=0)
        assert np.allclose(result, logits, **tolerance)

    def test_k_greater_than_vocab(self, tolerance):
        """k >= vocab_size should not filter anything."""
        logits = np.random.randn(10)
        result = top_k_filtering(logits, k=100)
        assert np.allclose(result, logits, **tolerance)

    def test_k_one(self):
        """k=1 should keep only the maximum logit."""
        logits = np.array([1.0, 5.0, 3.0, 2.0, 4.0])
        result = top_k_filtering(logits, k=1)
        assert result[1] == 5.0
        assert (result[result != 5.0] == -np.inf).all()

    def test_batch_dim_exact_count(self):
        """Each row of batched input should have exactly k non-inf values."""
        logits = np.random.randn(4, 100)
        result = top_k_filtering(logits, k=10)
        for i in range(4):
            non_inf = np.isfinite(result[i]).sum()
            assert non_inf == 10, f"Row {i}: expected 10 non-inf, got {non_inf}"

    def test_softmax_after_filtering(self):
        """After top-k + softmax, non-top-k tokens should have zero prob."""
        logits = np.random.randn(1, 50)
        filtered = top_k_filtering(logits, k=5)
        probs = softmax(filtered, axis=-1)
        non_zero = (probs > 1e-8).sum(axis=-1)
        assert int(non_zero.item()) == 5

    def test_values_preserved(self):
        """Top-k should not modify the values of kept logits."""
        logits = np.array([1.0, 5.0, 3.0, 2.0, 4.0])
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
        logits = np.random.randn(10)
        result = top_p_filtering(logits, p=1.0)
        assert np.allclose(result, logits, **tolerance)

    def test_dominant_token(self):
        """When one token dominates, top-p should keep mostly that token."""
        logits = np.array([10.0, 0.0, 0.0, 0.0, 0.0])
        result = top_p_filtering(logits, p=0.9)
        probs_after = softmax(result, axis=-1)
        assert probs_after[0] > 0.99

    def test_nucleus_cumulative_probability(self):
        """Kept tokens should cover at least p of the probability mass."""
        logits = np.random.randn(100)
        p = 0.9
        result = top_p_filtering(logits, p=p)
        probs = softmax(result, axis=-1)
        total_prob = probs[probs > 1e-8].sum()
        assert total_prob >= p - 0.01  # small tolerance

    def test_reduces_candidates(self):
        """Top-p=0.5 should filter out some tokens from a large vocab."""
        logits = np.random.randn(1000)
        result = top_p_filtering(logits, p=0.5)
        num_kept = np.isfinite(result).sum()
        assert num_kept < 1000, "Top-p 0.5 should filter out some tokens"
        assert num_kept > 0, "Top-p 0.5 should keep at least one token"

    def test_batch_dim(self):
        """Should work with batched input and preserve shape."""
        logits = np.random.randn(4, 50)
        result = top_p_filtering(logits, p=0.9)
        assert result.shape == logits.shape
        for i in range(4):
            assert np.isfinite(result[i]).any()

    def test_always_keeps_top_token(self):
        """Top-p should always keep at least the highest-prob token."""
        logits = np.random.randn(20)
        result = top_p_filtering(logits, p=0.01)
        top_idx = logits.argmax()
        assert result[top_idx] != -np.inf


# ============================================================================
# Sample Tests
# ============================================================================


class TestSample:
    """Tests for the full sampling pipeline."""

    def test_output_shape(self):
        """Output should have shape (batch_size,)."""
        logits = np.random.randn(4, 100)
        result = sample(logits)
        assert result.shape == (4,)

    def test_valid_token_ids(self):
        """Sampled tokens should be valid indices in [0, vocab_size)."""
        vocab_size = 100
        logits = np.random.randn(4, vocab_size)
        result = sample(logits)
        assert (result >= 0).all()
        assert (result < vocab_size).all()

    def test_low_temp_more_deterministic(self):
        """Very low temperature should almost always pick the argmax token."""
        base = np.array([[1.0, 2.0, 3.0, 4.0, 5.0]])
        logits = np.broadcast_to(base, (100, 5))

        low_temp_samples = []
        for _ in range(50):
            s = sample(logits, temperature=0.01)
            low_temp_samples.append(int(s[0]))

        most_common = max(set(low_temp_samples), key=low_temp_samples.count)
        assert most_common == 4

    def test_top_k_restricts_tokens(self):
        """With top_k=1, should always pick the argmax."""
        logits = np.array([[1.0, 5.0, 3.0, 2.0, 4.0]])
        result = sample(logits, top_k=1)
        assert int(result.item()) == 1  # index of max value

    def test_full_pipeline(self):
        """Full pipeline: temp + top_k + top_p produces valid output."""
        logits = np.random.randn(2, 50)
        result = sample(logits, temperature=0.8, top_k=10, top_p=0.9)
        assert result.shape == (2,)
        assert (result >= 0).all()
        assert (result < 50).all()

    def test_top_p_restricts_support(self):
        """Sampling under tight top-p must only select tokens in the nucleus."""
        logits = np.array([[5.0, 4.0, 0.0, -5.0, -10.0]])
        logits = np.broadcast_to(logits, (200, 5))
        seen = set()
        for _ in range(200):
            seen.add(int(sample(logits, top_p=0.9)[0]))
        # Tokens 0 and 1 dominate the >0.9 mass; very low-prob tails excluded.
        assert seen.issubset({0, 1})

    def test_temperature_shifts_distribution(self):
        """Higher temperature should spread sampling mass more than low temp."""
        base = np.array([[0.0, 1.0, 2.0, 3.0, 8.0]])
        logits = np.broadcast_to(base, (300, 5))

        low = [int(sample(logits, temperature=0.1)[0]) for _ in range(300)]
        high = [int(sample(logits, temperature=5.0)[0]) for _ in range(300)]
        # Low temp concentrates on the argmax; high temp explores more tokens.
        assert len(set(high)) > len(set(low))


# ============================================================================
# Greedy Decode Tests
# ============================================================================


class TestGreedyDecode:
    """Tests for autoregressive greedy decoding."""

    def test_output_length(self):
        """Output should have length prompt_len + max_new_tokens."""
        model = FixedNextTokenLM(vocab_size=50, target_token=7)
        input_ids = np.array([[1, 2, 3]])
        max_new = 5
        result = greedy_decode(model, input_ids, max_new_tokens=max_new)
        assert result.shape == (1, 3 + max_new)

    def test_prompt_preserved(self):
        """The original prompt should be preserved in the output."""
        model = FixedNextTokenLM(vocab_size=50, target_token=7)
        input_ids = np.array([[1, 2, 3]])
        result = greedy_decode(model, input_ids, max_new_tokens=5)
        assert np.array_equal(result[:, :3], input_ids)

    def test_fixed_token_model(self):
        """With FixedNextTokenLM, all generated tokens should be the target."""
        target = 7
        model = FixedNextTokenLM(vocab_size=50, target_token=target)
        input_ids = np.array([[1, 2, 3]])
        result = greedy_decode(model, input_ids, max_new_tokens=10)
        generated = result[:, 3:]
        assert (generated == target).all()

    def test_deterministic(self):
        """Greedy decode should produce the same output every time."""
        model = FixedNextTokenLM(vocab_size=50, target_token=7)
        input_ids = np.array([[1, 2, 3]])
        result1 = greedy_decode(model, input_ids, max_new_tokens=5)
        result2 = greedy_decode(model, input_ids, max_new_tokens=5)
        assert np.array_equal(result1, result2)

    def test_eos_early_stopping(self):
        """Should stop early when EOS token is generated."""
        eos_id = 7
        model = FixedNextTokenLM(vocab_size=50, target_token=eos_id)
        input_ids = np.array([[1, 2, 3]])
        result = greedy_decode(
            model, input_ids, max_new_tokens=100, eos_token_id=eos_id
        )
        assert result.shape[1] <= 3 + 5, (
            f"Expected early stopping but got {result.shape[1]} tokens"
        )

    def test_batch_decoding(self):
        """Should work with batched input (multiple sequences)."""
        model = FixedNextTokenLM(vocab_size=50, target_token=7)
        input_ids = np.array([[1, 2, 3], [4, 5, 6]])
        result = greedy_decode(model, input_ids, max_new_tokens=5)
        assert result.shape[0] == 2
        assert result.shape[1] == 8  # 3 prompt + 5 generated

    def test_output_valid_indices(self):
        """Replaces torch's no-grad test (no autograd in NumPy track):

        a correct greedy decode must emit valid integer token ids and the
        right shape — the observable property the original test guarded.
        """
        model = FixedNextTokenLM(vocab_size=50, target_token=7)
        input_ids = np.array([[1, 2, 3]])
        result = greedy_decode(model, input_ids, max_new_tokens=5)
        assert np.issubdtype(result.dtype, np.integer)
        assert (result >= 0).all()
        assert (result < 50).all()

    def test_does_not_mutate_input(self):
        """Greedy decode should not modify the input_ids array."""
        model = FixedNextTokenLM(vocab_size=50, target_token=7)
        input_ids = np.array([[1, 2, 3]])
        input_ids_clone = input_ids.copy()
        greedy_decode(model, input_ids, max_new_tokens=5)
        assert np.array_equal(input_ids, input_ids_clone)
