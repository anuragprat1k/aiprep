"""
Tests for Exercise 11: Reinforcement Learning for LLMs

Tests verify implementations of GAE, PPO clip loss, reward model loss,
DPO loss, and GRPO advantages against hand-computed expected values.
"""

import pytest
import math
import torch
import torch.nn.functional as F
import os
import sys

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from tests.conftest import _import_exercise

_mod = _import_exercise("11_rl")
compute_gae = _mod.compute_gae
ppo_clip_loss = _mod.ppo_clip_loss
reward_model_loss = _mod.reward_model_loss
dpo_loss = _mod.dpo_loss
grpo_advantages = _mod.grpo_advantages


# ============================================================================
# GAE Tests
# ============================================================================


class TestComputeGAE:
    """Tests for Generalized Advantage Estimation."""

    def test_single_step(self, tolerance):
        """GAE with a single timestep should equal the TD error."""
        rewards = torch.tensor([1.0])
        values = torch.tensor([0.5])
        next_value = torch.tensor(0.8)
        gamma = 0.99
        lam = 0.95

        result = compute_gae(rewards, values, next_value, gamma, lam)

        # delta = r + gamma * V(s') - V(s) = 1.0 + 0.99 * 0.8 - 0.5 = 1.292
        expected = torch.tensor([1.0 + 0.99 * 0.8 - 0.5])
        assert torch.allclose(result, expected, **tolerance)

    def test_two_steps_manual(self, tolerance):
        """Hand-computed GAE for two timesteps."""
        rewards = torch.tensor([1.0, 2.0])
        values = torch.tensor([0.5, 0.8])
        next_value = torch.tensor(0.0)
        gamma = 1.0
        lam = 0.95

        result = compute_gae(rewards, values, next_value, gamma, lam)

        # delta_1 = 2.0 + 1.0 * 0.0 - 0.8 = 1.2
        # delta_0 = 1.0 + 1.0 * 0.8 - 0.5 = 1.3
        # A_1 = delta_1 = 1.2
        # A_0 = delta_0 + gamma * lam * A_1 = 1.3 + 1.0 * 0.95 * 1.2 = 2.44
        expected = torch.tensor([2.44, 1.2])
        assert torch.allclose(result, expected, **tolerance)

    def test_output_shape(self):
        """Output shape should match the number of timesteps."""
        T = 10
        rewards = torch.randn(T)
        values = torch.randn(T)
        next_value = torch.tensor(0.0)

        result = compute_gae(rewards, values, next_value)
        assert result.shape == (T,)

    def test_lambda_zero_is_td(self, tolerance):
        """With lam=0, GAE should reduce to one-step TD advantages."""
        rewards = torch.tensor([1.0, 2.0, 3.0])
        values = torch.tensor([0.5, 0.8, 1.0])
        next_value = torch.tensor(0.0)
        gamma = 0.99

        result = compute_gae(rewards, values, next_value, gamma=gamma, lam=0.0)

        # Each advantage should be just the TD error (no future terms)
        deltas = torch.tensor([
            1.0 + 0.99 * 0.8 - 0.5,   # delta_0
            2.0 + 0.99 * 1.0 - 0.8,    # delta_1
            3.0 + 0.99 * 0.0 - 1.0,    # delta_2
        ])
        assert torch.allclose(result, deltas, **tolerance)

    def test_lambda_one_gamma_one_is_monte_carlo(self, tolerance):
        """With lam=1 and gamma=1, GAE should equal MC returns minus values."""
        rewards = torch.tensor([1.0, 2.0, 3.0])
        values = torch.tensor([0.5, 0.8, 1.0])
        next_value = torch.tensor(0.0)

        result = compute_gae(rewards, values, next_value, gamma=1.0, lam=1.0)

        # With gamma=1, lam=1: A_t = (sum of future rewards) - V(s_t)
        # Return_0 = 1 + 2 + 3 = 6, A_0 = 6 - 0.5 = 5.5
        # Return_1 = 2 + 3 = 5, A_1 = 5 - 0.8 = 4.2
        # Return_2 = 3, A_2 = 3 - 1.0 = 2.0
        expected = torch.tensor([5.5, 4.2, 2.0])
        assert torch.allclose(result, expected, **tolerance)

    def test_zero_rewards(self, tolerance):
        """With zero rewards, advantages should be based on value differences."""
        rewards = torch.zeros(3)
        values = torch.tensor([1.0, 2.0, 3.0])
        next_value = torch.tensor(0.0)
        gamma = 1.0
        lam = 0.95

        result = compute_gae(rewards, values, next_value, gamma, lam)

        # delta_2 = 0 + 0 - 3 = -3
        # delta_1 = 0 + 3 - 2 = 1
        # delta_0 = 0 + 2 - 1 = 1
        # A_2 = -3
        # A_1 = 1 + 0.95 * (-3) = -1.85
        # A_0 = 1 + 0.95 * (-1.85) = -0.7575
        expected = torch.tensor([-0.7575, -1.85, -3.0])
        assert torch.allclose(result, expected, **tolerance)


# ============================================================================
# PPO Clip Loss Tests
# ============================================================================


class TestPPOClipLoss:
    """Tests for the PPO clipped surrogate objective."""

    def test_no_clip_when_ratio_near_one(self, tolerance):
        """When old and new policies are the same, ratio=1 and no clipping occurs."""
        log_probs = torch.tensor([-1.0, -2.0, -0.5])
        old_log_probs = torch.tensor([-1.0, -2.0, -0.5])
        advantages = torch.tensor([1.0, -1.0, 0.5])

        loss = ppo_clip_loss(log_probs, old_log_probs, advantages)

        # ratio = 1.0 everywhere, so loss = -mean(1.0 * advantages) = -mean(adv)
        expected = -advantages.mean()
        assert torch.allclose(loss, expected, **tolerance)

    def test_clips_positive_advantage(self, tolerance):
        """When advantage > 0, ratio should be clipped above at 1+eps."""
        # Policy became much more likely for this action
        log_probs = torch.tensor([0.0])       # log(1.0) -> prob = 1
        old_log_probs = torch.tensor([-2.0])   # prob ~ 0.135
        advantages = torch.tensor([1.0])
        eps = 0.2

        loss = ppo_clip_loss(log_probs, old_log_probs, advantages, clip_epsilon=eps)

        # ratio = exp(0 - (-2)) = e^2 ~ 7.39
        # clipped_ratio = 1.2
        # surr1 = 7.39 * 1.0, surr2 = 1.2 * 1.0
        # min(surr1, surr2) = 1.2 (clipped)
        # loss = -1.2
        ratio = torch.exp(log_probs - old_log_probs)
        expected = -torch.tensor(1.0 + eps)  # clipped
        assert torch.allclose(loss, expected, **tolerance)

    def test_clips_negative_advantage(self, tolerance):
        """When advantage < 0, ratio should be clipped below at 1-eps."""
        # Policy became much less likely for this action
        log_probs = torch.tensor([-3.0])
        old_log_probs = torch.tensor([-1.0])
        advantages = torch.tensor([-1.0])
        eps = 0.2

        loss = ppo_clip_loss(log_probs, old_log_probs, advantages, clip_epsilon=eps)

        # ratio = exp(-3 - (-1)) = exp(-2) ~ 0.135
        # clipped_ratio = 0.8
        # surr1 = 0.135 * (-1) = -0.135, surr2 = 0.8 * (-1) = -0.8
        # min(surr1, surr2) = -0.8 (clipped)
        # loss = -(-0.8) = 0.8
        expected = torch.tensor(1.0 - eps)  # = 0.8
        assert torch.allclose(loss, expected, **tolerance)

    def test_no_clip_within_range(self, tolerance):
        """When the ratio is within [1-eps, 1+eps], no clipping should occur."""
        old_log_probs = torch.tensor([-1.0])
        # Small change: ratio ~ exp(0.1) ~ 1.105 (within [0.8, 1.2])
        log_probs = old_log_probs + 0.1
        advantages = torch.tensor([2.0])
        eps = 0.2

        loss = ppo_clip_loss(log_probs, old_log_probs, advantages, clip_epsilon=eps)

        ratio = torch.exp(torch.tensor(0.1))
        expected = -(ratio * 2.0)
        assert torch.allclose(loss, expected, **tolerance)

    def test_returns_scalar(self):
        """Loss should be a scalar tensor."""
        log_probs = torch.tensor([-1.0, -2.0])
        old_log_probs = torch.tensor([-1.0, -2.0])
        advantages = torch.tensor([1.0, -1.0])

        loss = ppo_clip_loss(log_probs, old_log_probs, advantages)
        assert loss.dim() == 0

    def test_gradient_flows(self):
        """Gradients should flow through log_probs."""
        log_probs = torch.tensor([-1.0, -2.0], requires_grad=True)
        old_log_probs = torch.tensor([-1.0, -2.0])
        advantages = torch.tensor([1.0, -1.0])

        loss = ppo_clip_loss(log_probs, old_log_probs, advantages)
        loss.backward()

        assert log_probs.grad is not None


# ============================================================================
# Reward Model Loss Tests
# ============================================================================


class TestRewardModelLoss:
    """Tests for the Bradley-Terry reward model loss."""

    def test_perfect_ranking(self, tolerance):
        """When chosen >> rejected, loss should be near 0."""
        chosen = torch.tensor([10.0, 10.0])
        rejected = torch.tensor([-10.0, -10.0])

        loss = reward_model_loss(chosen, rejected)
        assert loss.item() < 1e-4

    def test_inverted_ranking(self):
        """When chosen << rejected, loss should be large."""
        chosen = torch.tensor([-10.0])
        rejected = torch.tensor([10.0])

        loss = reward_model_loss(chosen, rejected)
        assert loss.item() > 10.0

    def test_equal_rewards(self, tolerance):
        """When chosen == rejected, loss should be log(2)."""
        chosen = torch.tensor([1.0, 2.0, 3.0])
        rejected = torch.tensor([1.0, 2.0, 3.0])

        loss = reward_model_loss(chosen, rejected)
        expected = torch.tensor(math.log(2))
        assert torch.allclose(loss, expected, **tolerance)

    def test_manual_computation(self, tolerance):
        """Verify against manual computation."""
        chosen = torch.tensor([2.0])
        rejected = torch.tensor([1.0])

        loss = reward_model_loss(chosen, rejected)

        # -log(sigmoid(2-1)) = -log(sigmoid(1)) = -log(1/(1+e^-1))
        # = log(1 + e^-1) ~ 0.3133
        expected = -F.logsigmoid(torch.tensor(1.0))
        assert torch.allclose(loss, expected, **tolerance)

    def test_returns_scalar(self):
        """Loss should be a scalar tensor."""
        loss = reward_model_loss(torch.tensor([1.0, 2.0]), torch.tensor([0.0, 0.5]))
        assert loss.dim() == 0

    def test_gradient_flows(self):
        """Gradients should flow through both inputs."""
        chosen = torch.tensor([2.0], requires_grad=True)
        rejected = torch.tensor([1.0], requires_grad=True)

        loss = reward_model_loss(chosen, rejected)
        loss.backward()

        assert chosen.grad is not None
        assert rejected.grad is not None


# ============================================================================
# DPO Loss Tests
# ============================================================================


class TestDPOLoss:
    """Tests for Direct Preference Optimization loss."""

    def test_strong_preference_low_loss(self, tolerance):
        """When policy strongly prefers chosen over ref, loss should be low."""
        # Policy assigns much higher prob to chosen than ref does
        policy_chosen = torch.tensor([-0.5])
        policy_rejected = torch.tensor([-3.0])
        ref_chosen = torch.tensor([-2.0])
        ref_rejected = torch.tensor([-2.0])
        beta = 0.1

        loss = dpo_loss(policy_chosen, policy_rejected, ref_chosen, ref_rejected, beta)

        # chosen_logratio = -0.5 - (-2.0) = 1.5
        # rejected_logratio = -3.0 - (-2.0) = -1.0
        # logits = 0.1 * (1.5 - (-1.0)) = 0.1 * 2.5 = 0.25
        # loss = -log(sigmoid(0.25))
        expected = -F.logsigmoid(torch.tensor(0.25))
        assert torch.allclose(loss, expected, **tolerance)

    def test_same_as_reference(self, tolerance):
        """When policy equals reference, loss should be log(2) (random coin flip)."""
        logps = torch.tensor([-1.0, -2.0])
        ref_logps = torch.tensor([-1.0, -2.0])

        loss = dpo_loss(logps, logps, ref_logps, ref_logps, beta=0.1)

        # All logratios are 0, so logits = 0, loss = -log(sigmoid(0)) = log(2)
        expected = torch.tensor(math.log(2))
        assert torch.allclose(loss, expected, **tolerance)

    def test_beta_scaling(self, tolerance):
        """Higher beta should amplify the preference signal."""
        policy_chosen = torch.tensor([-1.0])
        policy_rejected = torch.tensor([-2.0])
        ref_chosen = torch.tensor([-1.5])
        ref_rejected = torch.tensor([-1.5])

        loss_low_beta = dpo_loss(
            policy_chosen, policy_rejected, ref_chosen, ref_rejected, beta=0.01
        )
        loss_high_beta = dpo_loss(
            policy_chosen, policy_rejected, ref_chosen, ref_rejected, beta=1.0
        )

        # Higher beta -> larger logits -> lower loss (when preference is correct)
        assert loss_high_beta < loss_low_beta

    def test_returns_scalar(self):
        """Loss should be a scalar tensor."""
        t = torch.tensor([-1.0, -2.0])
        loss = dpo_loss(t, t, t, t)
        assert loss.dim() == 0

    def test_gradient_flows_to_policy(self):
        """Gradients should flow through policy log-probs, not reference."""
        policy_chosen = torch.tensor([-1.0], requires_grad=True)
        policy_rejected = torch.tensor([-2.0], requires_grad=True)
        ref_chosen = torch.tensor([-1.5])
        ref_rejected = torch.tensor([-1.5])

        loss = dpo_loss(policy_chosen, policy_rejected, ref_chosen, ref_rejected)
        loss.backward()

        assert policy_chosen.grad is not None
        assert policy_rejected.grad is not None

    def test_wrong_preference_high_loss(self):
        """When policy prefers rejected over chosen, loss should be high."""
        policy_chosen = torch.tensor([-5.0])   # low prob for chosen
        policy_rejected = torch.tensor([-0.1])  # high prob for rejected
        ref_chosen = torch.tensor([-2.0])
        ref_rejected = torch.tensor([-2.0])

        loss = dpo_loss(policy_chosen, policy_rejected, ref_chosen, ref_rejected, beta=1.0)

        # logits = 1.0 * ((-5 - (-2)) - (-0.1 - (-2))) = 1.0 * (-3 - 1.9) = -4.9
        # loss = -log(sigmoid(-4.9)) which is large
        assert loss.item() > 2.0


# ============================================================================
# GRPO Advantages Tests
# ============================================================================


class TestGRPOAdvantages:
    """Tests for GRPO group-relative advantage computation."""

    def test_zero_mean(self, tolerance):
        """Each row of advantages should have zero mean."""
        rewards = torch.tensor([
            [1.0, 2.0, 3.0, 4.0],
            [10.0, 20.0, 30.0, 40.0],
        ])
        result = grpo_advantages(rewards)
        row_means = result.mean(dim=-1)
        assert torch.allclose(row_means, torch.zeros(2), atol=1e-5)

    def test_unit_std(self, tolerance):
        """Each row of advantages should have unit standard deviation."""
        rewards = torch.tensor([
            [1.0, 2.0, 3.0, 4.0, 5.0],
            [10.0, 20.0, 30.0, 40.0, 50.0],
        ])
        result = grpo_advantages(rewards)
        row_stds = result.std(dim=-1)
        assert torch.allclose(row_stds, torch.ones(2), atol=1e-2)

    def test_output_shape(self):
        """Output shape should match input shape."""
        rewards = torch.randn(4, 8)
        result = grpo_advantages(rewards)
        assert result.shape == (4, 8)

    def test_ranking_preserved(self):
        """Higher rewards should map to higher advantages."""
        rewards = torch.tensor([[1.0, 5.0, 3.0, 2.0, 4.0]])
        result = grpo_advantages(rewards)

        # The ranking should be preserved
        sorted_rewards, reward_order = rewards[0].sort()
        sorted_adv, adv_order = result[0].sort()
        assert torch.equal(reward_order, adv_order)

    def test_constant_rewards_gives_zeros(self):
        """When all rewards are equal, advantages should be zero."""
        rewards = torch.tensor([[5.0, 5.0, 5.0, 5.0]])
        result = grpo_advantages(rewards)
        assert torch.allclose(result, torch.zeros_like(result))

    def test_manual_computation(self, tolerance):
        """Verify against hand computation."""
        rewards = torch.tensor([[1.0, 3.0, 5.0]])
        result = grpo_advantages(rewards)

        mean = 3.0
        std = rewards[0].std()
        expected = (rewards - mean) / std
        assert torch.allclose(result, expected, **tolerance)

    def test_independent_rows(self, tolerance):
        """Each row should be normalized independently."""
        rewards = torch.tensor([
            [0.0, 10.0],
            [100.0, 110.0],
        ])
        result = grpo_advantages(rewards)

        # Both rows have the same spread (10.0), so after normalization
        # the advantages should be identical
        assert torch.allclose(result[0], result[1], **tolerance)
