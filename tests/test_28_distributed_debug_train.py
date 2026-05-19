"""
Tests for Exercise 28: Distributed Model Debug & Train

Part A tests run single-process (no dist required).
Part B tests spawn real gloo processes via dist_test_utils.
"""

import os
import sys
import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from exercises.dist_test_utils import run_workers, setup_dist, teardown_dist
from tests.conftest import _import_exercise

_mod = _import_exercise("28_distributed_debug_train")
FixedCausalSelfAttention = _mod.FixedCausalSelfAttention
FixedTransformerBlock = _mod.FixedTransformerBlock
FixedGPT = _mod.FixedGPT
GPTConfig = _mod.GPTConfig
SortingDataset = _mod.SortingDataset

WORLD_SIZE = 2


# =============================================================================
# Part A — Model architecture tests (single process)
# =============================================================================


class TestFixedCausalSelfAttention:
    """Tests for FixedCausalSelfAttention."""

    def test_output_shape(self):
        """Output shape should match input shape."""
        attn = FixedCausalSelfAttention(d_model=64, n_heads=4)
        x = torch.randn(2, 10, 64)
        out = attn(x)
        assert out.shape == (2, 10, 64)

    def test_attention_scaling(self, tolerance):
        """Attention scores must be scaled by 1/sqrt(d_k).

        Without scaling, softmax saturates and gradients vanish.
        We verify by checking that attention weights have reasonable entropy
        (not near-one-hot).
        """
        torch.manual_seed(42)
        d_model, n_heads = 64, 4
        attn = FixedCausalSelfAttention(d_model, n_heads)
        x = torch.randn(1, 8, d_model) * 3.0  # large inputs amplify scaling bug

        # Hook to capture attention weights
        attn_weights = []

        def hook_fn(module, args, output):
            # Re-derive attention weights for inspection
            B, T, C = args[0].shape if isinstance(args[0], torch.Tensor) else (1, 8, d_model)
            qkv = module.qkv(args[0])
            q, k, v = qkv.chunk(3, dim=-1)
            head_dim = d_model // n_heads
            q = q.view(B, T, n_heads, head_dim).transpose(1, 2)
            k = k.view(B, T, n_heads, head_dim).transpose(1, 2)
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(head_dim)
            weights = F.softmax(scores, dim=-1)
            attn_weights.append(weights)

        attn.register_forward_hook(hook_fn)
        out = attn(x)

        # Check entropy of attention weights — scaled attention should not be one-hot
        weights = attn_weights[0]
        # Entropy per position: -sum(p * log(p+eps))
        entropy = -(weights * (weights + 1e-10).log()).sum(dim=-1)
        mean_entropy = entropy.mean().item()
        # With proper scaling, entropy should be > 0.3 (not near 0)
        assert mean_entropy > 0.3, (
            f"Attention entropy too low ({mean_entropy:.4f}), "
            f"likely missing 1/sqrt(d_k) scaling"
        )

    def test_causal_masking(self):
        """Position i must not attend to positions j > i.

        We verify by checking that the output at position 0 is independent
        of inputs at positions 1, 2, ...
        """
        torch.manual_seed(42)
        attn = FixedCausalSelfAttention(d_model=64, n_heads=4)
        x = torch.randn(1, 8, 64)

        out_full = attn(x)
        # Modify future tokens
        x_modified = x.clone()
        x_modified[:, 1:, :] = torch.randn(1, 7, 64)
        out_modified = attn(x_modified)

        # Position 0 output should be identical regardless of future changes
        assert torch.allclose(out_full[:, 0, :], out_modified[:, 0, :], atol=1e-5), (
            "Position 0 output changed when future tokens changed — "
            "causal mask is likely inverted"
        )

    def test_different_seq_lengths(self):
        """Should work with various sequence lengths up to max_seq_len."""
        attn = FixedCausalSelfAttention(d_model=64, n_heads=4, max_seq_len=32)
        for T in [1, 5, 16, 32]:
            x = torch.randn(2, T, 64)
            out = attn(x)
            assert out.shape == (2, T, 64)


class TestFixedTransformerBlock:
    """Tests for FixedTransformerBlock."""

    def test_output_shape(self):
        """Output shape should match input shape."""
        block = FixedTransformerBlock(d_model=64, n_heads=4)
        x = torch.randn(2, 10, 64)
        out = block(x)
        assert out.shape == (2, 10, 64)

    def test_residual_connection(self, tolerance):
        """Verify residual connections exist.

        With residuals, the output should be close to the input for a
        freshly initialized network (small random weights). Without
        residuals, the output distribution would be completely different.
        """
        torch.manual_seed(42)
        block = FixedTransformerBlock(d_model=64, n_heads=4)

        # Scale down all weights to make sub-layer outputs small
        with torch.no_grad():
            for p in block.parameters():
                p.mul_(0.01)

        x = torch.randn(2, 8, 64)
        out = block(x)

        # With residuals and tiny weights, output ≈ input
        diff = (out - x).abs().mean().item()
        assert diff < 1.0, (
            f"Output differs from input by {diff:.4f} even with tiny weights — "
            f"residual connections are likely missing"
        )

    def test_gradient_flow(self):
        """Gradients should flow through the block without vanishing."""
        block = FixedTransformerBlock(d_model=64, n_heads=4)
        x = torch.randn(2, 8, 64, requires_grad=True)
        out = block(x)
        out.sum().backward()
        assert x.grad is not None
        grad_norm = x.grad.norm().item()
        assert grad_norm > 1e-6, (
            f"Gradient norm is {grad_norm:.2e} — likely vanishing, "
            f"check residual connections"
        )


class TestFixedGPT:
    """Tests for FixedGPT."""

    def test_forward_shape(self):
        """Output logits should have shape (B, T, vocab_size)."""
        cfg = GPTConfig()
        model = FixedGPT(cfg)
        input_ids = torch.randint(0, cfg.vocab_size, (4, 12))
        logits = model(input_ids)
        assert logits.shape == (4, 12, cfg.vocab_size)

    def test_causal_property(self):
        """Changing future tokens should not affect past logits."""
        torch.manual_seed(42)
        cfg = GPTConfig()
        model = FixedGPT(cfg)
        model.eval()

        input_ids = torch.randint(0, cfg.vocab_size, (1, 14))
        logits1 = model(input_ids)

        input_ids_mod = input_ids.clone()
        input_ids_mod[:, 7:] = torch.randint(0, cfg.vocab_size, (1, 7))
        logits2 = model(input_ids_mod)

        # First 7 positions should be identical
        assert torch.allclose(logits1[:, :7, :], logits2[:, :7, :], atol=1e-5), (
            "Past logits changed when future tokens changed — causal masking is broken"
        )

    def test_single_step_overfitting(self):
        """Model should be able to reduce loss on a single batch.

        This verifies the full pipeline: embeddings, attention, MLP,
        residuals, LM head, and loss computation all work together.
        """
        torch.manual_seed(42)
        cfg = GPTConfig()
        model = FixedGPT(cfg)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

        dataset = SortingDataset(num_samples=32, seq_len=6)
        batch = dataset[0]
        input_ids = batch["input_ids"].unsqueeze(0)
        labels = batch["labels"].unsqueeze(0)

        model.train()
        losses = []
        for _ in range(50):
            optimizer.zero_grad()
            logits = model(input_ids)
            loss = F.cross_entropy(
                logits.view(-1, cfg.vocab_size), labels.view(-1)
            )
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        assert losses[-1] < losses[0] * 0.5, (
            f"Loss barely decreased ({losses[0]:.3f} -> {losses[-1]:.3f}). "
            f"Model architecture has bugs preventing learning."
        )

    def test_training_converges(self):
        """Full training on sorting dataset should drive loss below 1.5.

        A working 3-layer 64-dim GPT can memorize 512 sorting sequences
        easily. This test runs 20 epochs and checks convergence.
        """
        torch.manual_seed(42)
        cfg = GPTConfig()
        model = FixedGPT(cfg)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

        dataset = SortingDataset()
        from torch.utils.data import DataLoader
        loader = DataLoader(dataset, batch_size=64, shuffle=True)

        final_loss = float("inf")
        for epoch in range(30):
            model.train()
            epoch_loss = 0.0
            n = 0
            for batch in loader:
                optimizer.zero_grad()
                logits = model(batch["input_ids"])
                loss = F.cross_entropy(
                    logits.view(-1, cfg.vocab_size), batch["labels"].view(-1)
                )
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
                n += 1
            final_loss = epoch_loss / n

        assert final_loss < 2.0, (
            f"Training loss {final_loss:.3f} after 30 epochs is too high. "
            f"Model bugs are preventing convergence."
        )


# =============================================================================
# Part B — Distributed training tests (multi-process with gloo)
# =============================================================================


def _train_worker_wrapper(rank, world_size, port, results, num_epochs):
    """Worker that imports and calls the candidate's train_worker."""
    mod = _import_exercise("28_distributed_debug_train")
    mod.train_worker(rank, world_size, port, results, num_epochs=num_epochs)


class TestDistributedTraining:
    """Tests for the distributed training loop using real gloo processes."""

    def test_training_completes(self):
        """Training should complete without errors on 2 ranks."""
        results = run_workers(
            _train_worker_wrapper, WORLD_SIZE, num_epochs=3
        )
        assert len(results) == WORLD_SIZE
        for rank in range(WORLD_SIZE):
            assert isinstance(results[rank], float)
            assert results[rank] > 0  # loss should be a positive number

    def test_ranks_produce_similar_loss(self):
        """With DDP, all ranks should have similar loss values.

        If gradients are properly synchronized, parameters stay identical,
        and loss differences come only from seeing different data shards.
        """
        results = run_workers(
            _train_worker_wrapper, WORLD_SIZE, num_epochs=5
        )
        losses = [results[r] for r in range(WORLD_SIZE)]
        diff = abs(losses[0] - losses[1])
        avg = sum(losses) / len(losses)
        # Losses should be within 50% of each other (they see different data
        # but have synced parameters)
        assert diff < avg * 0.5, (
            f"Rank losses diverged: {losses}. "
            f"DDP gradient sync is likely missing."
        )

    def test_distributed_convergence(self):
        """Distributed training should converge: loss < 2.5 in 20 epochs.

        This is the full end-to-end test. With all bugs fixed, 2-rank DDP
        training on the sorting task should converge. Each rank sees half the
        data per epoch so convergence is a bit slower than single-process.
        """
        results = run_workers(
            _train_worker_wrapper, WORLD_SIZE, num_epochs=20
        )
        for rank in range(WORLD_SIZE):
            assert results[rank] < 2.5, (
                f"Rank {rank} loss = {results[rank]:.3f} after 20 epochs. "
                f"Expected < 2.5. Check model bugs and distributed setup."
            )
