"""
Tests for NumPy Exercise 32: Atomic NumPy Op Flash Cards
"""

import os
import sys

import numpy as np
import pytest

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from tests_np.conftest import _import_exercise_np

_mod = _import_exercise_np("32_atomic_torch_ops")


# ============================================================================
# RESHAPE
# ============================================================================

class TestReshape:
    def test_add_dim(self):
        x = np.random.randn(2, 3)
        assert _mod.add_dim(x, 0).shape == (1, 2, 3)
        assert _mod.add_dim(x, 1).shape == (2, 1, 3)
        assert _mod.add_dim(x, -1).shape == (2, 3, 1)

    def test_drop_singleton_dim(self):
        x = np.random.randn(2, 1, 3)
        assert _mod.drop_singleton_dim(x, 1).shape == (2, 3)

    def test_merge_last_two_dims(self, tolerance):
        x = np.random.randn(2, 4, 5, 6)
        out = _mod.merge_last_two_dims(x)
        assert out.shape == (2, 4, 30)
        assert np.allclose(out, x.reshape(2, 4, 30), **tolerance)

    def test_split_last_dim(self):
        x = np.random.randn(2, 5, 12)
        assert _mod.split_last_dim(x, 4).shape == (2, 5, 4, 3)

    def test_reshape_for_attention(self, tolerance):
        x = np.random.randn(2, 5, 12)
        out = _mod.reshape_for_attention(x, num_heads=4)
        assert out.shape == (2, 4, 5, 3)
        # First head, first batch, first seq element must match x[0, 0, :3]
        assert np.allclose(out[0, 0, 0], x[0, 0, :3], **tolerance)

    def test_reshape_from_attention_inverse(self, tolerance):
        x = np.random.randn(2, 5, 12)
        forward = _mod.reshape_for_attention(x, num_heads=4)
        back = _mod.reshape_from_attention(forward)
        assert back.shape == (2, 5, 12)
        assert np.allclose(back, x, **tolerance)


# ============================================================================
# BROADCASTING
# ============================================================================

class TestBroadcasting:
    def test_outer_product(self, tolerance):
        a = np.array([1.0, 2.0, 3.0])
        b = np.array([10.0, 20.0])
        out = _mod.outer_product(a, b)
        assert out.shape == (3, 2)
        assert np.allclose(out, np.outer(a, b), **tolerance)

    def test_pairwise_equal(self):
        a = np.array([0, 1, 1, 2])
        b = np.array([1, 2, 0])
        out = _mod.pairwise_equal(a, b)
        assert out.shape == (4, 3)
        expected = np.array([
            [False, False, True],
            [True, False, False],
            [True, False, False],
            [False, True, False],
        ])
        assert np.array_equal(out, expected)


# ============================================================================
# REPEAT vs TILE
# ============================================================================

class TestRepeat:
    def test_repeat_kv_heads_interleaves(self):
        kv = np.zeros((1, 2, 1, 1))
        kv[0, 0] = 10.0
        kv[0, 1] = 20.0
        out = _mod.repeat_kv_heads(kv, n_rep=3)
        assert out.shape == (1, 6, 1, 1)
        # [h0, h0, h0, h1, h1, h1] — adjacent heads share an input
        assert out[0, :, 0, 0].tolist() == [10.0, 10.0, 10.0, 20.0, 20.0, 20.0]

    def test_repeat_kv_heads_against_expand_reshape(self, tolerance):
        kv = np.random.randn(2, 4, 8, 16)
        out = _mod.repeat_kv_heads(kv, n_rep=3)
        # Reference: insert axis, broadcast, reshape
        B, Hkv, S, D = kv.shape
        ref = np.broadcast_to(kv[:, :, None], (B, Hkv, 3, S, D)).reshape(B, Hkv * 3, S, D)
        assert np.allclose(out, ref, **tolerance)

    def test_tile_along_batch(self):
        x = np.array([[1.0, 2.0], [3.0, 4.0]])
        out = _mod.tile_along_batch(x, 3)
        assert out.shape == (6, 2)
        expected = np.array([
            [1.0, 2.0], [3.0, 4.0],
            [1.0, 2.0], [3.0, 4.0],
            [1.0, 2.0], [3.0, 4.0],
        ])
        assert np.array_equal(out, expected)

    def test_expand_mask_to_batch_is_view(self):
        mask = np.tril(np.ones((4, 4), dtype=bool))
        out = _mod.expand_mask_to_batch(mask, 8)
        assert out.shape == (8, 4, 4)
        # broadcast_to returns a view: stride on the broadcast axis must be 0
        assert out.strides[0] == 0
        # And the base array should ultimately be the same buffer as mask
        base = out
        while base.base is not None:
            base = base.base
        assert base.ctypes.data == mask.ctypes.data


# ============================================================================
# MASKING
# ============================================================================

class TestMasking:
    def test_causal_mask(self):
        m = _mod.causal_mask(4)
        assert m.dtype == bool
        expected = np.array([
            [True,  False, False, False],
            [True,  True,  False, False],
            [True,  True,  True,  False],
            [True,  True,  True,  True],
        ])
        assert np.array_equal(m, expected)

    def test_apply_causal_mask(self, tolerance):
        scores = np.random.randn(2, 4, 4)
        masked = _mod.apply_causal_mask(scores)
        upper = np.triu(np.ones((4, 4), dtype=bool), k=1)
        # Strictly upper entries must be -inf
        assert np.all(np.isneginf(masked[:, upper]))
        # Softmax should still sum to 1 along the last axis
        x_max = np.max(masked, axis=-1, keepdims=True)
        e = np.exp(masked - x_max)
        probs = e / np.sum(e, axis=-1, keepdims=True)
        assert np.allclose(probs.sum(axis=-1), np.ones((2, 4)), **tolerance)
        # First row attends only to position 0
        assert np.allclose(probs[:, 0, 0], np.ones(2), **tolerance)


# ============================================================================
# GATHER / SCATTER / INDEX
# ============================================================================

class TestGatherScatter:
    def test_gather_target_logits(self, tolerance):
        logits = np.random.randn(4, 10)
        targets = np.array([3, 0, 7, 2])
        out = _mod.gather_target_logits(logits, targets)
        assert out.shape == (4,)
        expected = np.array([logits[i, t] for i, t in enumerate(targets.tolist())])
        assert np.allclose(out, expected, **tolerance)

    def test_scatter_add_at_indices(self, tolerance):
        indices = np.array([0, 2, 0, 1, 2, 2])
        values = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        out = _mod.scatter_add_at_indices(4, indices, values)
        # 0: 1+3=4, 1: 4, 2: 2+5+6=13, 3: 0
        expected = np.array([4.0, 4.0, 13.0, 0.0])
        assert np.allclose(out, expected, **tolerance)

    def test_one_hot(self, tolerance):
        idx = np.array([0, 2, 1, 2])
        out = _mod.one_hot(idx, num_classes=3)
        assert out.shape == (4, 3)
        assert np.issubdtype(out.dtype, np.floating)
        expected = np.array([
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ])
        assert np.allclose(out, expected, **tolerance)

    def test_nonzero_positions(self):
        mask = np.array([False, True, False, True, True, False])
        out = _mod.nonzero_positions(mask)
        assert out.ndim == 1
        assert out.tolist() == [1, 3, 4]


# ============================================================================
# TOP-K / SORTING / CUMSUM
# ============================================================================

class TestTopK:
    def test_top_k_indices(self):
        x = np.array([[0.1, 0.5, 0.3, 0.9, 0.2]])
        out = _mod.top_k_indices(x, k=2)
        assert out.shape == (1, 2)
        # The two largest are at positions 3 (0.9) and 1 (0.5)
        assert set(out[0].tolist()) == {3, 1}

    def test_top_p_mask_keeps_nucleus(self):
        # probs sorted desc: [0.5, 0.3, 0.15, 0.05]. p=0.7 -> keep first two
        probs = np.array([0.5, 0.05, 0.3, 0.15])  # unsorted
        keep = _mod.top_p_mask(probs, p=0.7)
        assert keep.dtype == bool
        assert keep.tolist() == [True, False, True, False]

    def test_top_p_mask_p_close_to_one_keeps_all(self):
        probs = np.array([[0.4, 0.3, 0.2, 0.1]])
        keep = _mod.top_p_mask(probs, p=0.999)
        assert keep.all()


# ============================================================================
# ARANGE / RoPE
# ============================================================================

class TestArange:
    def test_position_ids(self):
        out = _mod.position_ids(5)
        assert np.issubdtype(out.dtype, np.integer)
        assert out.tolist() == [0, 1, 2, 3, 4]

    def test_rope_angles_shape(self):
        out = _mod.rope_angles(seq_len=8, d_head=16)
        assert out.shape == (8, 8)

    def test_rope_angles_values(self, tolerance):
        out = _mod.rope_angles(seq_len=4, d_head=8, base=10000.0)
        # Position 0 -> all zeros
        assert np.allclose(out[0], np.zeros(4), **tolerance)
        # Position 1, dim 0 (i=0) -> 1 / 10000^0 = 1
        assert np.allclose(out[1, 0], 1.0, **tolerance)
        # Position 2, dim 0 -> 2
        assert np.allclose(out[2, 0], 2.0, **tolerance)


# ============================================================================
# DTYPE CASTING
# ============================================================================

class TestCasting:
    def test_bool_to_float_mask(self):
        mask = np.array([[True, False, True], [False, False, True]])
        out = _mod.bool_to_float_mask(mask)
        assert np.issubdtype(out.dtype, np.floating)
        assert out[0, 0] == 0.0
        assert out[0, 2] == 0.0
        assert np.isneginf(out[0, 1])
        assert np.isneginf(out[1, 0])


# ============================================================================
# NUMERICAL STABILITY
# ============================================================================

def _ref_logsumexp(x, axis):
    m = np.max(x, axis=axis, keepdims=True)
    out = m + np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True))
    return np.squeeze(out, axis=axis)


class TestStability:
    def test_stable_logsumexp_matches_reference(self, tolerance):
        x = np.random.randn(3, 5)
        out = _mod.stable_logsumexp(x, dim=-1)
        assert np.allclose(out, _ref_logsumexp(x, axis=-1), **tolerance)

    def test_stable_logsumexp_no_overflow(self, tolerance):
        x = np.array([1000.0, 1001.0, 1002.0])
        out = _mod.stable_logsumexp(x, dim=-1)
        assert np.isfinite(out)
        assert np.allclose(out, _ref_logsumexp(x, axis=-1), **tolerance)

    def test_safe_log(self, tolerance):
        out = _mod.safe_log(np.array([0.0, 1.0, 0.5]))
        assert np.all(np.isfinite(out))
        assert np.allclose(out[1], 0.0, **tolerance)


# ============================================================================
# CAT vs STACK
# ============================================================================

class TestCatStack:
    def test_stack_along_new_dim(self):
        arrays = [np.zeros(3), np.ones(3), np.ones(3) * 2]
        out = _mod.stack_along_new_dim(arrays, dim=0)
        assert out.shape == (3, 3)
        assert out[1].tolist() == [1.0, 1.0, 1.0]

    def test_stack_along_last_dim(self):
        arrays = [np.zeros(3), np.ones(3)]
        out = _mod.stack_along_new_dim(arrays, dim=-1)
        assert out.shape == (3, 2)

    def test_concat_along_existing_dim(self):
        arrays = [np.random.randn(2, 5), np.random.randn(2, 7), np.random.randn(2, 3)]
        out = _mod.concat_along_existing_dim(arrays, dim=1)
        assert out.shape == (2, 15)
