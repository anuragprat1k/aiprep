"""
Solution 04: Sampling Strategies
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


def temperature_scale(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Scale logits by temperature."""
    if temperature <= 0:
        raise ValueError("Temperature must be positive")
    return logits / temperature


def top_k_filtering(logits: torch.Tensor, k: int) -> torch.Tensor:
    """Apply top-k filtering to logits."""
    if k <= 0:
        return logits

    vocab_size = logits.size(-1)
    if k >= vocab_size:
        return logits

    # Find the k-th largest value
    top_k_values = torch.topk(logits, k, dim=-1).values
    # The minimum value among top-k
    threshold = top_k_values[..., -1:]

    # Mask out everything below threshold
    return logits.masked_fill(logits < threshold, float("-inf"))


def top_p_filtering(logits: torch.Tensor, p: float) -> torch.Tensor:
    """Apply nucleus (top-p) sampling filtering."""
    if p >= 1.0:
        return logits

    # Sort logits in descending order
    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)

    # Compute cumulative probabilities
    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

    # Remove tokens with cumulative probability above the threshold
    # Shift right so the token that pushes past p is included
    sorted_indices_to_remove = cumulative_probs - F.softmax(sorted_logits, dim=-1) >= p

    # Set removed indices to -inf in sorted space
    sorted_logits[sorted_indices_to_remove] = float("-inf")

    # Scatter back to original ordering
    output = torch.zeros_like(logits)
    output.scatter_(-1, sorted_indices, sorted_logits)

    return output


def sample(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
) -> torch.Tensor:
    """Full sampling pipeline."""
    # 1. Temperature scaling
    logits = temperature_scale(logits, temperature)

    # 2. Top-k filtering
    if top_k > 0:
        logits = top_k_filtering(logits, top_k)

    # 3. Top-p filtering
    if top_p < 1.0:
        logits = top_p_filtering(logits, top_p)

    # 4. Convert to probabilities
    probs = F.softmax(logits, dim=-1)

    # 5. Sample from categorical distribution
    return torch.multinomial(probs, num_samples=1).squeeze(-1)


def greedy_decode(
    model: nn.Module,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    eos_token_id: Optional[int] = None,
) -> torch.Tensor:
    """Autoregressive greedy decoding."""
    model.eval()
    generated = input_ids.clone()

    with torch.no_grad():
        for _ in range(max_new_tokens):
            # Forward pass
            logits = model(generated)

            # Take logits for the last position
            next_token_logits = logits[:, -1, :]

            # Greedy: pick argmax
            next_tokens = next_token_logits.argmax(dim=-1, keepdim=True)

            # Append to sequence
            generated = torch.cat([generated, next_tokens], dim=-1)

            # Check for EOS
            if eos_token_id is not None:
                # Check if all sequences have generated EOS
                if (next_tokens == eos_token_id).all():
                    break

    return generated
