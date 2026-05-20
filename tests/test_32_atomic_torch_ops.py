"""
Tests for Exercise 32: Atomic Torch Op Flash Cards
"""

import os
import sys
import pytest
import torch
import torch.nn.functional as F

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from tests.conftest import _import_exercise

_mod = _import_exercise("32_atomic_torch_ops")


# ============================================================================
# RESHAPE
# ============================================================================

class TestReshape:
    def test_add_dim(self):
        x = torch.randn(2, 3)
        assert _mod.add_dim(x, 0).shape == (1, 2, 3)
        assert _mod.add_dim(x, 1).shape == (2, 1, 3)
        assert _mod.add_dim(x, -1).shape == (2, 3, 1)

    def test_drop_singleton_dim(self):
        x = torch.randn(2, 1, 3)
        assert _mod.drop_singleton_dim(x, 1).shape == (2, 3)

    def test_merge_last_two_dims(self, tolerance):
        x = torch.randn(2, 4, 5, 6)
        out = _mod.merge_last_two_dims(x)
        assert out.shape == (2, 4, 30)
        # values preserved in row-major order
        assert torch.allclose(out, x.reshape(2, 4, 30), **tolerance)

    def test_split_last_dim(self):
        x = torch.randn(2, 5, 12)
        assert _mod.split_last_dim(x, 4).shape == (2, 5, 4, 3)

    def test_reshape_for_attention(self, tolerance):
        x = torch.randn(2, 5, 12)
        out = _mod.reshape_for_attention(x, num_heads=4)
        assert out.shape == (2, 4, 5, 3)
        # first head, first batch, first seq element must match x[0, 0, :3]
        assert torch.allclose(out[0, 0, 0], x[0, 0, :3], **tolerance)

    def test_reshape_from_attention_inverse(self, tolerance):
        x = torch.randn(2, 5, 12)
        forward = _mod.reshape_for_attention(x, num_heads=4)
        back = _mod.reshape_from_attention(forward)
        assert back.shape == (2, 5, 12)
        assert torch.allclose(back, x, **tolerance)


# ============================================================================
# BROADCASTING
# ============================================================================

class TestBroadcasting:
    def test_outer_product(self, tolerance):
        a = torch.tensor([1.0, 2.0, 3.0])
        b = torch.tensor([10.0, 20.0])
        out = _mod.outer_product(a, b)
        assert out.shape == (3, 2)
        assert torch.allclose(out, torch.outer(a, b), **tolerance)

    def test_pairwise_equal(self):
        a = torch.tensor([0, 1, 1, 2])
        b = torch.tensor([1, 2, 0])
        out = _mod.pairwise_equal(a, b)
        assert out.shape == (4, 3)
        expected = torch.tensor([
            [False, False, True],
            [True, False, False],
            [True, False, False],
            [False, True, False],
        ])
        assert torch.equal(out, expected)


# ============================================================================
# REPEAT vs REPEAT_INTERLEAVE
# ============================================================================

class TestRepeat:
    def test_repeat_kv_heads_interleaves(self):
        # Distinct heads so we can check the ordering
        kv = torch.zeros(1, 2, 1, 1)
        kv[0, 0] = 10.0
        kv[0, 1] = 20.0
        out = _mod.repeat_kv_heads(kv, n_rep=3)
        assert out.shape == (1, 6, 1, 1)
        # adjacent heads must come from the same input head: [10,10,10,20,20,20]
        assert out[0, :, 0, 0].tolist() == [10.0, 10.0, 10.0, 20.0, 20.0, 20.0]

    def test_repeat_kv_heads_matches_expand_reshape(self, tolerance):
        kv = torch.randn(2, 4, 8, 16)
        out = _mod.repeat_kv_heads(kv, n_rep=3)
        # reference via expand+reshape
        B, Hkv, S, D = kv.shape
        ref = kv.unsqueeze(2).expand(B, Hkv, 3, S, D).reshape(B, Hkv * 3, S, D)
        assert torch.allclose(out, ref, **tolerance)

    def test_tile_along_batch(self):
        x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        out = _mod.tile_along_batch(x, 3)
        assert out.shape == (6, 2)
        # whole block repeats: [r0, r1, r0, r1, r0, r1]
        expected = torch.tensor([
            [1.0, 2.0], [3.0, 4.0],
            [1.0, 2.0], [3.0, 4.0],
            [1.0, 2.0], [3.0, 4.0],
        ])
        assert torch.equal(out, expected)

    def test_expand_mask_to_batch_is_view(self):
        mask = torch.tril(torch.ones(4, 4, dtype=torch.bool))
        out = _mod.expand_mask_to_batch(mask, 8)
        assert out.shape == (8, 4, 4)
        # expand returns a view: storage should be shared (no copy)
        assert out.untyped_storage().data_ptr() == mask.untyped_storage().data_ptr()


# ============================================================================
# MASKING
# ============================================================================

class TestMasking:
    def test_causal_mask(self):
        m = _mod.causal_mask(4)
        assert m.dtype == torch.bool
        expected = torch.tensor([
            [True,  False, False, False],
            [True,  True,  False, False],
            [True,  True,  True,  False],
            [True,  True,  True,  True],
        ])
        assert torch.equal(m, expected)

    def test_apply_causal_mask_softmax(self, tolerance):
        scores = torch.randn(2, 4, 4)
        masked = _mod.apply_causal_mask(scores)
        # upper-triangular entries must be -inf
        upper = torch.triu(torch.ones(4, 4, dtype=torch.bool), diagonal=1)
        assert torch.isinf(masked[:, upper]).all() and (masked[:, upper] < 0).all()
        # softmax should still sum to 1 per row
        probs = F.softmax(masked, dim=-1)
        assert torch.allclose(probs.sum(dim=-1), torch.ones(2, 4), **tolerance)
        # row 0 should attend only to col 0 (prob 1.0 at position 0)
        assert torch.allclose(probs[:, 0, 0], torch.ones(2), **tolerance)


# ============================================================================
# GATHER / SCATTER / INDEX
# ============================================================================

class TestGatherScatter:
    def test_gather_target_logits(self, tolerance):
        logits = torch.randn(4, 10)
        targets = torch.tensor([3, 0, 7, 2])
        out = _mod.gather_target_logits(logits, targets)
        assert out.shape == (4,)
        # verify against direct indexing
        expected = torch.stack([logits[i, t] for i, t in enumerate(targets.tolist())])
        assert torch.allclose(out, expected, **tolerance)

    def test_scatter_add_at_indices(self, tolerance):
        indices = torch.tensor([0, 2, 0, 1, 2, 2])
        values = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        out = _mod.scatter_add_at_indices(4, indices, values)
        # index 0: 1+3=4, index 1: 4, index 2: 2+5+6=13, index 3: 0
        expected = torch.tensor([4.0, 4.0, 13.0, 0.0])
        assert torch.allclose(out, expected, **tolerance)

    def test_one_hot(self, tolerance):
        idx = torch.tensor([0, 2, 1, 2])
        out = _mod.one_hot(idx, num_classes=3)
        assert out.shape == (4, 3)
        assert out.dtype.is_floating_point
        expected = torch.tensor([
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ])
        assert torch.allclose(out, expected, **tolerance)

    def test_nonzero_positions(self):
        mask = torch.tensor([False, True, False, True, True, False])
        out = _mod.nonzero_positions(mask)
        assert out.dim() == 1
        assert out.tolist() == [1, 3, 4]


# ============================================================================
# TOP-K / SORTING / CUMSUM
# ============================================================================

class TestTopK:
    def test_top_k_indices(self):
        x = torch.tensor([[0.1, 0.5, 0.3, 0.9, 0.2]])
        out = _mod.top_k_indices(x, k=2)
        assert out.shape == (1, 2)
        # the two largest values are at positions 3 (0.9) and 1 (0.5)
        assert set(out[0].tolist()) == {3, 1}

    def test_top_p_mask_keeps_nucleus(self):
        # probs sorted: [0.5, 0.3, 0.15, 0.05]. p=0.7 -> keep first two
        # because 0.5 < 0.7 and 0.5+0.3=0.8 crosses but is still kept
        probs = torch.tensor([0.5, 0.05, 0.3, 0.15])  # unsorted
        keep = _mod.top_p_mask(probs, p=0.7)
        # keep should mark positions 0 and 2 (probs 0.5 and 0.3)
        assert keep.dtype == torch.bool
        assert keep.tolist() == [True, False, True, False]

    def test_top_p_mask_p_close_to_one_keeps_all(self):
        probs = torch.tensor([[0.4, 0.3, 0.2, 0.1]])
        keep = _mod.top_p_mask(probs, p=0.999)
        assert keep.all()


# ============================================================================
# ARANGE / RoPE
# ============================================================================

class TestArange:
    def test_position_ids(self):
        out = _mod.position_ids(5)
        assert out.dtype == torch.long
        assert out.tolist() == [0, 1, 2, 3, 4]

    def test_rope_angles_shape(self):
        out = _mod.rope_angles(seq_len=8, d_head=16)
        assert out.shape == (8, 8)

    def test_rope_angles_values(self, tolerance):
        # angles[pos, i] = pos / base^(2i/d_head); position 0 must be all zero
        out = _mod.rope_angles(seq_len=4, d_head=8, base=10000.0)
        assert torch.allclose(out[0], torch.zeros(4), **tolerance)
        # angle at position 1, dim 0 (i=0) must be 1 / 10000^0 = 1
        assert torch.allclose(out[1, 0], torch.tensor(1.0), **tolerance)
        # angle at position 2, dim 0 must be 2
        assert torch.allclose(out[2, 0], torch.tensor(2.0), **tolerance)


# ============================================================================
# DTYPE CASTING
# ============================================================================

class TestCasting:
    def test_bool_to_float_mask(self):
        mask = torch.tensor([[True, False, True], [False, False, True]])
        out = _mod.bool_to_float_mask(mask)
        assert out.dtype.is_floating_point
        # True -> 0.0, False -> -inf
        assert out[0, 0].item() == 0.0
        assert out[0, 2].item() == 0.0
        assert torch.isinf(out[0, 1]) and out[0, 1].item() < 0
        assert torch.isinf(out[1, 0]) and out[1, 0].item() < 0


# ============================================================================
# NUMERICAL STABILITY
# ============================================================================

class TestStability:
    def test_stable_logsumexp_matches_torch(self, tolerance):
        x = torch.randn(3, 5)
        out = _mod.stable_logsumexp(x, dim=-1)
        assert torch.allclose(out, torch.logsumexp(x, dim=-1), **tolerance)

    def test_stable_logsumexp_no_overflow(self, tolerance):
        x = torch.tensor([1000.0, 1001.0, 1002.0])
        out = _mod.stable_logsumexp(x, dim=-1)
        assert torch.isfinite(out)
        assert torch.allclose(out, torch.logsumexp(x, dim=-1), **tolerance)

    def test_safe_log(self, tolerance):
        out = _mod.safe_log(torch.tensor([0.0, 1.0, 0.5]))
        assert torch.isfinite(out).all()
        assert torch.allclose(out[1], torch.tensor(0.0), **tolerance)


# ============================================================================
# CAT vs STACK
# ============================================================================

class TestCatStack:
    def test_stack_along_new_dim(self):
        tensors = [torch.zeros(3), torch.ones(3), torch.ones(3) * 2]
        out = _mod.stack_along_new_dim(tensors, dim=0)
        assert out.shape == (3, 3)
        assert out[1].tolist() == [1.0, 1.0, 1.0]

    def test_stack_along_last_dim(self):
        tensors = [torch.zeros(3), torch.ones(3)]
        out = _mod.stack_along_new_dim(tensors, dim=-1)
        assert out.shape == (3, 2)

    def test_concat_along_existing_dim(self):
        tensors = [torch.randn(2, 5), torch.randn(2, 7), torch.randn(2, 3)]
        out = _mod.concat_along_existing_dim(tensors, dim=1)
        assert out.shape == (2, 15)
