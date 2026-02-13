"""
Exercise 04: Sampling Strategies
================================

Implement the decoding/sampling strategies used to generate text from LLMs.
These are what turn raw logits into actual token selections.

Understanding these is crucial for:
- Controlling generation quality vs diversity
- Debugging unexpected generation behavior
- Implementing custom sampling strategies

Key concepts:
- Temperature: controls randomness (lower = more deterministic)
- Top-k: only consider the k most likely tokens
- Top-p (nucleus): only consider the smallest set of tokens with cumulative prob >= p
- These can be combined: temperature -> top_k -> top_p -> sample

Dependencies: torch
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


def temperature_scale(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Scale logits by temperature.

    Temperature controls the "sharpness" of the probability distribution:
    - temperature < 1.0: sharper distribution (more confident / deterministic)
    - temperature = 1.0: unchanged
    - temperature > 1.0: flatter distribution (more random / creative)

    As temperature -> 0+, the distribution collapses to argmax.
    As temperature -> inf, the distribution approaches uniform.

    Formula:
        scaled_logits = logits / temperature

    Handle temperature == 0 specially: since the limit is argmax, you should
    raise a ValueError. (The caller should use argmax directly in that case.)

    Args:
        logits: Raw logits from the model.
                Shape: (batch_size, vocab_size) or (vocab_size,)
        temperature: Positive float. Must be > 0.

    Returns:
        Scaled logits, same shape as input.

    Raises:
        ValueError: If temperature <= 0.
    """
    raise NotImplementedError()


def top_k_filtering(logits: torch.Tensor, k: int) -> torch.Tensor:
    """Apply top-k filtering to logits.

    Keep only the top-k highest logits; set all others to -infinity.
    After softmax, only the k most likely tokens will have non-zero probability.

    Algorithm:
        1. If k <= 0 or k >= vocab_size, return logits unchanged.
        2. Use torch.topk to find the k-th largest value (the threshold).
        3. Create a boolean mask for values below the threshold.
        4. Set masked values to float('-inf').

    Be careful with the last dimension -- this should work for both 1D
    and batched (2D) inputs. Use `logits.size(-1)` for vocab_size and
    operate along dim=-1.

    Args:
        logits: Raw logits. Shape: (..., vocab_size)
        k: Number of top tokens to keep. If 0 or negative, no filtering.

    Returns:
        Filtered logits with same shape. Non-top-k positions are -inf.
    """
    raise NotImplementedError()


def top_p_filtering(logits: torch.Tensor, p: float) -> torch.Tensor:
    """Apply nucleus (top-p) sampling filtering.

    Keep the smallest set of tokens whose cumulative probability mass is >= p.
    Set all other logits to -infinity.

    This is more adaptive than top-k: when the model is confident, fewer
    tokens are kept; when uncertain, more tokens are kept.

    Algorithm:
        1. If p >= 1.0, return logits unchanged (keep everything).
        2. Sort logits in descending order along dim=-1.
        3. Compute softmax probabilities of the sorted logits.
        4. Compute cumulative sum of these probabilities.
        5. Determine which sorted positions to REMOVE:
           - The token that pushes cumulative probability past p should be
             INCLUDED (kept). Only tokens AFTER that should be removed.
           - Hint: shift the cumulative sum right by subtracting the
             individual probability at each position. A position is removed
             if (cumsum - prob_at_position) >= p.
        6. Set removed positions (in sorted space) to -inf.
        7. Scatter the modified sorted logits back to original token order.

    Args:
        logits: Raw logits. Shape: (..., vocab_size)
        p: Cumulative probability threshold in (0, 1].

    Returns:
        Filtered logits with same shape. Positions outside the nucleus are -inf.
    """
    raise NotImplementedError()


def sample(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
) -> torch.Tensor:
    """Full sampling pipeline: temperature -> top_k -> top_p -> categorical sample.

    This is exactly the pipeline used in most LLM inference code (e.g.,
    HuggingFace generate, vLLM, llama.cpp).

    Steps:
        1. Apply temperature_scale(logits, temperature)
        2. If top_k > 0: apply top_k_filtering
        3. If top_p < 1.0: apply top_p_filtering
        4. Convert filtered logits to probabilities via F.softmax(dim=-1)
        5. Sample one token per row via torch.multinomial(probs, num_samples=1)
        6. Squeeze the last dimension so output shape is (batch_size,)

    Args:
        logits: Raw logits. Shape: (batch_size, vocab_size)
        temperature: Temperature for scaling (default 1.0).
        top_k: Number of top tokens for filtering (0 = no filtering).
        top_p: Cumulative probability for nucleus sampling (1.0 = no filtering).

    Returns:
        Sampled token indices. Shape: (batch_size,)
    """
    raise NotImplementedError()


def greedy_decode(
    model: nn.Module,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    eos_token_id: Optional[int] = None,
) -> torch.Tensor:
    """Autoregressive greedy decoding.

    Generate tokens one at a time, always picking the highest-probability
    next token (argmax over the vocabulary). This is the simplest and most
    deterministic decoding strategy.

    Algorithm:
        1. Set model to eval mode.
        2. Clone input_ids to avoid mutating the caller's tensor.
        3. Wrap everything in torch.no_grad() for efficiency.
        4. For each step (up to max_new_tokens):
           a. Run model(generated) to get logits of shape (batch, seq_len, vocab).
           b. Take only the last position's logits: logits[:, -1, :]
           c. Pick the argmax token: next_token = logits_last.argmax(dim=-1, keepdim=True)
           d. Concatenate next_token to the generated sequence.
           e. If eos_token_id is not None and ALL sequences in the batch have
              generated it, break early.
        5. Return the full sequence (prompt + generated tokens).

    Args:
        model: Language model. Takes input_ids of shape (batch, seq_len) and
               returns logits of shape (batch, seq_len, vocab_size).
        input_ids: Starting prompt tokens. Shape: (batch_size, prompt_len).
        max_new_tokens: Maximum number of new tokens to generate.
        eos_token_id: Optional end-of-sequence token ID. If provided and every
                      sequence in the batch generates this token, stop early.

    Returns:
        Full sequence tensor: (batch_size, prompt_len + num_generated).
    """
    raise NotImplementedError()
