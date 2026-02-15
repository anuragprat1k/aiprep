"""
Solution 11: Reinforcement Learning for LLMs
"""

import torch


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    next_value: torch.Tensor,
    gamma: float = 1.0,
    lam: float = 0.95,
) -> torch.Tensor:
    """Compute Generalized Advantage Estimation (GAE)."""
    T = len(rewards)
    advantages = torch.zeros(T)
    last_gae = 0.0

    for t in reversed(range(T)):
        if t == T - 1:
            next_val = next_value
        else:
            next_val = values[t + 1]

        delta = rewards[t] + gamma * next_val - values[t]
        last_gae = delta + gamma * lam * last_gae
        advantages[t] = last_gae

    return advantages


def ppo_clip_loss(
    log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    clip_epsilon: float = 0.2,
) -> torch.Tensor:
    """Compute the PPO clipped surrogate objective."""
    # Importance ratio
    ratio = torch.exp(log_probs - old_log_probs)

    # Clipped ratio
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_epsilon, 1.0 + clip_epsilon)

    # Surrogate objectives
    surr1 = ratio * advantages
    surr2 = clipped_ratio * advantages

    # PPO loss: negative because we minimize
    loss = -torch.min(surr1, surr2).mean()
    return loss


def reward_model_loss(
    rewards_chosen: torch.Tensor,
    rewards_rejected: torch.Tensor,
) -> torch.Tensor:
    """Compute the Bradley-Terry reward model loss."""
    return -torch.nn.functional.logsigmoid(rewards_chosen - rewards_rejected).mean()


def dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    beta: float = 0.1,
) -> torch.Tensor:
    """Compute the Direct Preference Optimization (DPO) loss."""
    chosen_logratios = policy_chosen_logps - ref_chosen_logps
    rejected_logratios = policy_rejected_logps - ref_rejected_logps

    logits = beta * (chosen_logratios - rejected_logratios)
    loss = -torch.nn.functional.logsigmoid(logits).mean()
    return loss


def grpo_advantages(
    rewards: torch.Tensor,
) -> torch.Tensor:
    """Compute GRPO advantages via group normalization."""
    mean = rewards.mean(dim=-1, keepdim=True)
    std = rewards.std(dim=-1, keepdim=True)

    # Avoid division by zero for constant rewards
    advantages = torch.where(
        std > 0,
        (rewards - mean) / std,
        torch.zeros_like(rewards),
    )
    return advantages
