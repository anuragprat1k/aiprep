"""
Tests for Exercise 13: Memory Estimation
"""

import pytest
import os
import sys

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from tests.conftest import _import_exercise

_mod = _import_exercise("13_memory_estimation")
count_parameters = _mod.count_parameters
estimate_training_memory_bytes = _mod.estimate_training_memory_bytes
estimate_activation_memory_bytes = _mod.estimate_activation_memory_bytes
will_it_fit = _mod.will_it_fit


class TestCountParameters:
    """Tests for count_parameters."""

    def test_small_model(self):
        """Count params for a small model."""
        result = count_parameters(
            vocab_size=1000, d_model=64, num_layers=2,
            d_ff=256, num_heads=4,
        )
        assert isinstance(result, dict)
        assert "total" in result
        assert result["total"] > 0

    def test_embedding_size(self):
        """Embedding should be vocab_size * d_model."""
        result = count_parameters(
            vocab_size=32000, d_model=512, num_layers=1,
            d_ff=2048, num_heads=8,
        )
        assert result["embedding"] == 32000 * 512

    def test_attention_per_layer(self):
        """Attention should have 4 * (d_model^2 + d_model) params."""
        d_model = 512
        result = count_parameters(
            vocab_size=1000, d_model=d_model, num_layers=1,
            d_ff=2048, num_heads=8,
        )
        expected_attn = 4 * (d_model * d_model + d_model)
        assert result["attention_per_layer"] == expected_attn

    def test_ffn_per_layer(self):
        """FFN should have (d_model*d_ff + d_ff) + (d_ff*d_model + d_model) params."""
        d_model, d_ff = 512, 2048
        result = count_parameters(
            vocab_size=1000, d_model=d_model, num_layers=1,
            d_ff=d_ff, num_heads=8,
        )
        expected_ffn = (d_model * d_ff + d_ff) + (d_ff * d_model + d_model)
        assert result["ffn_per_layer"] == expected_ffn

    def test_tie_embeddings(self):
        """Tied embeddings should zero out output_head."""
        result_tied = count_parameters(
            vocab_size=32000, d_model=512, num_layers=1,
            d_ff=2048, num_heads=8, tie_embeddings=True,
        )
        result_untied = count_parameters(
            vocab_size=32000, d_model=512, num_layers=1,
            d_ff=2048, num_heads=8, tie_embeddings=False,
        )
        assert result_tied["output_head"] == 0
        assert result_untied["output_head"] == 32000 * 512
        assert result_tied["total"] < result_untied["total"]

    def test_total_is_sum(self):
        """Total should equal sum of all components."""
        result = count_parameters(
            vocab_size=10000, d_model=256, num_layers=4,
            d_ff=1024, num_heads=4,
        )
        expected_total = (
            result["embedding"]
            + 4 * (result["attention_per_layer"] + result["ffn_per_layer"] + result["layernorm_per_layer"])
            + result["final_layernorm"]
            + result["output_head"]
        )
        assert result["total"] == expected_total

    def test_layernorm_per_layer(self):
        """Each layer has 2 LNs, each with weight + bias of d_model."""
        d_model = 256
        result = count_parameters(
            vocab_size=1000, d_model=d_model, num_layers=1,
            d_ff=1024, num_heads=4,
        )
        assert result["layernorm_per_layer"] == 2 * 2 * d_model


class TestEstimateTrainingMemoryBytes:
    """Tests for estimate_training_memory_bytes."""

    def test_fp32_adam(self):
        """FP32 Adam: params + grads + 2*params(optimizer)."""
        total_params = 1_000_000
        result = estimate_training_memory_bytes(total_params, bytes_per_param=4, optimizer="adam")
        assert result["params_bytes"] == 4_000_000
        assert result["gradients_bytes"] == 4_000_000
        assert result["optimizer_bytes"] == 8_000_000  # 2 * params * 4
        assert result["master_weights_bytes"] == 0
        assert result["total_bytes"] == 16_000_000

    def test_fp32_sgd(self):
        """FP32 SGD: no optimizer states."""
        total_params = 1_000_000
        result = estimate_training_memory_bytes(total_params, bytes_per_param=4, optimizer="sgd")
        assert result["optimizer_bytes"] == 0
        assert result["total_bytes"] == 8_000_000  # params + grads only

    def test_mixed_precision_adam(self):
        """Mixed precision Adam: fp16 params/grads + fp32 optimizer + master weights."""
        total_params = 1_000_000
        result = estimate_training_memory_bytes(
            total_params, bytes_per_param=2, optimizer="adam", mixed_precision=True
        )
        assert result["params_bytes"] == 2_000_000
        assert result["gradients_bytes"] == 2_000_000
        assert result["optimizer_bytes"] == 8_000_000
        assert result["master_weights_bytes"] == 4_000_000
        assert result["total_bytes"] == 16_000_000

    def test_total_gb_conversion(self):
        """total_gb should be total_bytes / 1024^3."""
        total_params = 1_000_000
        result = estimate_training_memory_bytes(total_params)
        assert abs(result["total_gb"] - result["total_bytes"] / (1024**3)) < 1e-10

    def test_no_master_weights_without_mixed_precision(self):
        """No master weights when not using mixed precision."""
        result = estimate_training_memory_bytes(1_000_000, bytes_per_param=2, optimizer="adam", mixed_precision=False)
        assert result["master_weights_bytes"] == 0


class TestEstimateActivationMemoryBytes:
    """Tests for estimate_activation_memory_bytes."""

    def test_basic_shape(self):
        """Should return per_layer_bytes, total_bytes, total_gb."""
        result = estimate_activation_memory_bytes(
            batch_size=1, seq_len=128, d_model=64,
            num_layers=2, d_ff=256, num_heads=4,
        )
        assert "per_layer_bytes" in result
        assert "total_bytes" in result
        assert "total_gb" in result

    def test_scales_with_layers(self):
        """Total should scale linearly with num_layers."""
        result_2 = estimate_activation_memory_bytes(
            batch_size=1, seq_len=128, d_model=64,
            num_layers=2, d_ff=256, num_heads=4,
        )
        result_4 = estimate_activation_memory_bytes(
            batch_size=1, seq_len=128, d_model=64,
            num_layers=4, d_ff=256, num_heads=4,
        )
        assert result_4["total_bytes"] == 2 * result_2["total_bytes"]

    def test_scales_with_batch_size(self):
        """Activations should scale linearly with batch size."""
        result_1 = estimate_activation_memory_bytes(
            batch_size=1, seq_len=128, d_model=64,
            num_layers=2, d_ff=256, num_heads=4,
        )
        result_2 = estimate_activation_memory_bytes(
            batch_size=2, seq_len=128, d_model=64,
            num_layers=2, d_ff=256, num_heads=4,
        )
        assert result_2["per_layer_bytes"] == 2 * result_1["per_layer_bytes"]

    def test_attention_scores_quadratic_in_seqlen(self):
        """Attention scores component is O(seq_len^2), so total should grow super-linearly."""
        result_128 = estimate_activation_memory_bytes(
            batch_size=1, seq_len=128, d_model=64,
            num_layers=1, d_ff=256, num_heads=4,
        )
        result_256 = estimate_activation_memory_bytes(
            batch_size=1, seq_len=256, d_model=64,
            num_layers=1, d_ff=256, num_heads=4,
        )
        # Should grow more than 2x due to quadratic attention scores
        assert result_256["per_layer_bytes"] > 2 * result_128["per_layer_bytes"]

    def test_total_gb(self):
        """total_gb should be total_bytes / 1024^3."""
        result = estimate_activation_memory_bytes(
            batch_size=4, seq_len=512, d_model=256,
            num_layers=6, d_ff=1024, num_heads=8,
        )
        assert abs(result["total_gb"] - result["total_bytes"] / (1024**3)) < 1e-10


class TestWillItFit:
    """Tests for will_it_fit."""

    def test_small_model_fits(self):
        """A tiny model should fit on a large GPU."""
        result = will_it_fit(
            vocab_size=1000, d_model=64, num_layers=2, d_ff=256,
            num_heads=4, batch_size=1, seq_len=128, gpu_memory_gb=80.0,
        )
        assert result["fits"] is True
        assert result["utilization"] < 1.0

    def test_huge_model_doesnt_fit(self):
        """A very large model should not fit on a small GPU."""
        result = will_it_fit(
            vocab_size=100000, d_model=8192, num_layers=80, d_ff=32768,
            num_heads=64, batch_size=32, seq_len=4096, gpu_memory_gb=24.0,
        )
        assert result["fits"] is False
        assert result["utilization"] > 1.0

    def test_returns_all_keys(self):
        """Should return all expected keys."""
        result = will_it_fit(
            vocab_size=1000, d_model=64, num_layers=2, d_ff=256,
            num_heads=4, batch_size=1, seq_len=128, gpu_memory_gb=80.0,
        )
        expected_keys = {
            "total_params", "param_memory_gb", "activation_memory_gb",
            "total_memory_gb", "gpu_memory_gb", "fits", "utilization",
        }
        assert expected_keys == set(result.keys())

    def test_total_is_sum(self):
        """total_memory_gb should be param + activation memory."""
        result = will_it_fit(
            vocab_size=10000, d_model=256, num_layers=4, d_ff=1024,
            num_heads=4, batch_size=4, seq_len=512, gpu_memory_gb=40.0,
        )
        assert abs(result["total_memory_gb"] - (result["param_memory_gb"] + result["activation_memory_gb"])) < 1e-10

    def test_utilization_ratio(self):
        """utilization should be total_memory_gb / gpu_memory_gb."""
        result = will_it_fit(
            vocab_size=1000, d_model=64, num_layers=2, d_ff=256,
            num_heads=4, batch_size=1, seq_len=128, gpu_memory_gb=80.0,
        )
        assert abs(result["utilization"] - result["total_memory_gb"] / result["gpu_memory_gb"]) < 1e-10
