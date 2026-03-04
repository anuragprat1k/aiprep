"""
Exercise 11: Reinforcement Learning for LLMs
=============================================

Implement core RL algorithms used in LLM post-training (RLHF, DPO, GRPO).
These are the building blocks that turn a pretrained model into an aligned assistant.

Understanding these deeply is essential because:
- RLHF (PPO) is still the dominant alignment method
- DPO is the main offline alternative
- GRPO powers DeepSeek-R1's reasoning capabilities
- Reward modeling is the foundation of all preference-based methods

Do NOT use any RL libraries. Build everything from torch operations.

Dependencies: torch
"""

import torch


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    next_value: torch.Tensor,
    gamma: float = 1.0,
    lam: float = 0.95,
) -> torch.Tensor:
    """Compute Generalized Advantage Estimation (GAE).

    GAE provides a bias-variance tradeoff for advantage estimation.
    It computes a weighted average of n-step advantage estimates:

        delta_t = r_t + gamma * V(s_{t+1}) - V(s_t)        (TD error)
        A_t = sum_{l=0}^{T-t-1} (gamma * lam)^l * delta_{t+l}

    With lam=0 you get the one-step TD advantage (low variance, high bias).
    With lam=1 you get the Monte Carlo advantage (high variance, low bias).

    Implementation hint: work backwards from the last timestep.
        A_{T-1} = delta_{T-1}
        A_t = delta_t + gamma * lam * A_{t+1}

    Args:
        rewards: Tensor of shape (T,) — reward at each timestep.
        values: Tensor of shape (T,) — value estimate V(s_t) at each timestep.
        next_value: Scalar tensor — value estimate V(s_T) for the state after
                    the last timestep (bootstrap value). For end-of-episode, use 0.
        gamma: Discount factor. Use 1.0 for RLHF (no discounting within a generation).
        lam: GAE lambda parameter for bias-variance tradeoff.

    Returns:
        Tensor of shape (T,) — advantage estimate for each timestep.
    """
    if rewards is None:
        return None
    
    T = rewards.shape[0]
    adv = torch.zeros_like(rewards)

    # last timestep
    adv[-1] = rewards[-1] + gamma * next_value - values[-1]

    for i in range(T-2, -1, -1):
        delta = rewards[i] + gamma * values[i+1] - values[i]
        adv[i] = delta + gamma * lam * adv[i+1]
    return adv


def ppo_clip_loss(
    log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    clip_epsilon: float = 0.2,
) -> torch.Tensor:
    """Compute the PPO clipped surrogate objective.

    The clipped objective prevents the policy from changing too much
    in a single update, which stabilizes training:

        r_t = exp(log_pi(a_t|s_t) - log_pi_old(a_t|s_t))     (importance ratio)
        L = min(r_t * A_t, clip(r_t, 1-eps, 1+eps) * A_t)

    When A > 0 (good action): r is clipped above at 1+eps, preventing
    the new policy from becoming too much more likely to take this action.

    When A < 0 (bad action): r is clipped below at 1-eps, preventing
    the new policy from becoming too much less likely to take this action.

    The loss is the NEGATIVE of L (because we minimize in PyTorch).

    Args:
        log_probs: Log probabilities under the current policy. Shape: (B,)
        old_log_probs: Log probabilities under the old policy. Shape: (B,)
                       These should be detached (no gradient).
        advantages: Advantage estimates. Shape: (B,)
                    These should be detached (no gradient).
        clip_epsilon: Clipping parameter (typically 0.1 to 0.3).

    Returns:
        Scalar tensor — the mean PPO clipped loss (negated for minimization).
    """
    ratio = (log_probs - old_log_probs).exp()
    L = torch.min(ratio * advantages, torch.clamp(ratio, min=1-clip_epsilon, max=1+clip_epsilon) * advantages)
    return -L.mean()


def reward_model_loss(
    rewards_chosen: torch.Tensor,
    rewards_rejected: torch.Tensor,
) -> torch.Tensor:
    """Compute the Bradley-Terry reward model loss.

    The reward model is trained on pairs of (chosen, rejected) responses.
    The loss encourages the model to assign higher reward to the chosen response:

        L = -log(sigmoid(r_chosen - r_rejected))

    This is equivalent to binary cross-entropy where the "label" is always
    that the chosen response is better.

    Args:
        rewards_chosen: Scalar rewards for preferred responses. Shape: (B,)
        rewards_rejected: Scalar rewards for rejected responses. Shape: (B,)

    Returns:
        Scalar tensor — mean loss over the batch.
    """
    return -(rewards_chosen - rewards_rejected).sigmoid().log().mean()


def dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    beta: float = 0.1,
) -> torch.Tensor:
    """Compute the Direct Preference Optimization (DPO) loss.

    DPO bypasses reward modeling by directly optimizing the policy on
    preference data. It uses the closed-form relationship between the
    optimal policy and the reward function:

        r(x, y) = beta * log(pi(y|x) / pi_ref(y|x)) + const

    Substituting into the Bradley-Terry model gives:

        L = -log(sigmoid(beta * (log(pi(y_w|x)/pi_ref(y_w|x))
                                - log(pi(y_l|x)/pi_ref(y_l|x)))))

    The key insight: the implicit reward for a response is
    beta * (log_pi - log_pi_ref), and we want the chosen response
    to have higher implicit reward than the rejected one.

    Args:
        policy_chosen_logps: Log-prob of chosen response under current policy. Shape: (B,)
        policy_rejected_logps: Log-prob of rejected response under current policy. Shape: (B,)
        ref_chosen_logps: Log-prob of chosen response under reference policy. Shape: (B,)
                          Should be detached.
        ref_rejected_logps: Log-prob of rejected response under reference policy. Shape: (B,)
                            Should be detached.
        beta: Temperature parameter controlling deviation from reference policy.

    Returns:
        Scalar tensor — mean DPO loss over the batch.
    """
    implicit_reward_chosen = policy_chosen_logps - ref_chosen_logps
    implicit_reward_rejected = policy_rejected_logps - ref_rejected_logps
    return - ((implicit_reward_chosen - implicit_reward_rejected) * beta).sigmoid().log().mean()


def grpo_advantages(
    rewards: torch.Tensor,
) -> torch.Tensor:
    """Compute Group Relative Policy Optimization (GRPO) advantages.

    GRPO (used in DeepSeek-R1) eliminates the critic by computing advantages
    relative to other samples for the same prompt. For each prompt, sample K
    completions, score them, and normalize:

        A_i = (r_i - mean(r)) / std(r)

    This is a simple but effective baseline: a response is "good" if it's
    better than the average response for the same prompt.

    The input is a 2D tensor where each row contains K reward scores
    for K completions of a single prompt.

    Args:
        rewards: Tensor of shape (B, K) — rewards for K completions
                 of each of B prompts.

    Returns:
        Tensor of shape (B, K) — normalized advantages.
        Each row should have zero mean and unit standard deviation.
        If a row has zero std (all rewards equal), return zeros for that row.
    """
    std = rewards.std(dim=-1, keepdim=True).clamp(min=1e-8)
    # std = torch.where(std == 0, torch.ones_like(std), std)
    return (rewards - rewards.mean(dim=-1, keepdim=True)) / std
