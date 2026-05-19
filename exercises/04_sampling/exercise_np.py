"""
Exercise 04 (NumPy): Sampling Strategies
========================================

Pure-NumPy port of the decoding/sampling drill — the functions that turn
raw logits into actual token selections in every LLM inference stack
(HuggingFace generate, vLLM, llama.cpp).

No torch, no autograd. Randomness uses the GLOBAL numpy RNG so the autouse
`np.random.seed(42)` fixture fully controls reproducibility (same idea as
the np_nn / attention exemplars).

Key concepts:
- Temperature: controls randomness (lower = more deterministic)
- Top-k: only consider the k most likely tokens
- Top-p (nucleus): smallest set of tokens with cumulative prob >= p
- Combined pipeline: temperature -> top_k -> top_p -> categorical sample

torch -> numpy cheat-sheet:
    torch.topk(x, k, dim=-1).values   ->  np.sort(x, -1)[..., -k:]  (asc)
    x.masked_fill(cond, -inf)         ->  np.where(cond, -inf, x)
    torch.sort(x, descending=True)    ->  -np.sort(-x, -1) / np.argsort(-x, -1)
    torch.cumsum(p, dim=-1)           ->  np.cumsum(p, axis=-1)
    scatter_(-1, idx, src)            ->  np.take_along_axis / put_along_axis
    F.softmax(x, dim=-1)              ->  exercises.np_nn.softmax(x, axis=-1)
    torch.multinomial(p, 1)           ->  inverse-CDF sample on np.random.rand

Dependencies: numpy, exercises.np_nn
"""

from typing import Optional

import numpy as np

from exercises.np_nn import Module, softmax


def temperature_scale(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Scale logits by temperature.

    Temperature controls the "sharpness" of the probability distribution:
    - temperature < 1.0: sharper distribution (more confident / deterministic)
    - temperature = 1.0: unchanged
    - temperature > 1.0: flatter distribution (more random / creative)

    As temperature -> 0+, the distribution collapses to argmax.
    As temperature -> inf, the distribution approaches uniform.

    Formula:
        scaled_logits = logits / temperature

    Handle temperature <= 0 specially: since the limit is argmax, raise a
    ValueError. (The caller should use argmax directly in that case.)

    Args:
        logits: Raw logits. Shape: (batch_size, vocab_size) or (vocab_size,)
        temperature: Positive float. Must be > 0.

    Returns:
        Scaled logits, same shape as input.

    Raises:
        ValueError: If temperature <= 0.
    """
    raise NotImplementedError("Implement temperature_scale")


def top_k_filtering(logits: np.ndarray, k: int) -> np.ndarray:
    """Apply top-k filtering to logits.

    Keep only the top-k highest logits; set all others to -infinity.
    After softmax, only the k most likely tokens have non-zero probability.

    Algorithm:
        1. If k <= 0 or k >= vocab_size, return logits unchanged.
        2. Find the k-th largest value per row (the threshold). With NumPy:
           np.sort(logits, axis=-1)[..., -k] gives the k-th largest, or use
           np.partition for efficiency. Keep the threshold dim for broadcast.
        3. Set positions strictly below the threshold to -inf via np.where.

    Works for both 1D and batched (2D) inputs; operate along axis=-1 and use
    `logits.shape[-1]` for vocab_size.

    Args:
        logits: Raw logits. Shape: (..., vocab_size)
        k: Number of top tokens to keep. If 0 or negative, no filtering.

    Returns:
        Filtered logits with same shape. Non-top-k positions are -inf.
    """
    raise NotImplementedError("Implement top_k_filtering")


def top_p_filtering(logits: np.ndarray, p: float) -> np.ndarray:
    """Apply nucleus (top-p) sampling filtering.

    Keep the smallest set of tokens whose cumulative probability mass is >= p.
    Set all other logits to -infinity. More adaptive than top-k: when the
    model is confident, fewer tokens are kept; when uncertain, more are kept.

    Algorithm:
        1. If p >= 1.0, return logits unchanged (keep everything).
        2. Sort logits in descending order along axis=-1. NumPy has no
           descending sort: use idx = np.argsort(-logits, axis=-1) and
           sorted = np.take_along_axis(logits, idx, axis=-1).
        3. Compute softmax probabilities of the sorted logits.
        4. Compute cumulative sum of these probabilities (np.cumsum, axis=-1).
        5. Determine which sorted positions to REMOVE:
           - The token that pushes cumulative prob past p must be INCLUDED.
             Only tokens AFTER it are removed.
           - A position is removed if (cumsum - prob_at_position) >= p.
        6. Set removed positions (in sorted space) to -inf.
        7. Scatter the modified sorted logits back to original token order
           with np.put_along_axis (or np.take_along_axis on the inverse perm).

    Args:
        logits: Raw logits. Shape: (..., vocab_size)
        p: Cumulative probability threshold in (0, 1].

    Returns:
        Filtered logits with same shape. Positions outside the nucleus are -inf.
    """
    raise NotImplementedError("Implement top_p_filtering")


def sample(
    logits: np.ndarray,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
) -> np.ndarray:
    """Full sampling pipeline: temperature -> top_k -> top_p -> categorical.

    Exactly the pipeline used in most LLM inference code.

    Steps:
        1. logits = temperature_scale(logits, temperature)
        2. If top_k > 0: logits = top_k_filtering(logits, top_k)
        3. If top_p < 1.0: logits = top_p_filtering(logits, top_p)
        4. probs = softmax(logits, axis=-1)
        5. Sample one token per row. NumPy has no torch.multinomial; use the
           inverse-CDF trick on the GLOBAL np.random RNG:
               cdf = np.cumsum(probs, axis=-1)
               r = np.random.rand(batch_size, 1)
               idx = (r < cdf).argmax(axis=-1)
        6. Output shape is (batch_size,).

    Args:
        logits: Raw logits. Shape: (batch_size, vocab_size)
        temperature: Temperature for scaling (default 1.0).
        top_k: Number of top tokens for filtering (0 = no filtering).
        top_p: Cumulative probability for nucleus sampling (1.0 = no filtering).

    Returns:
        Sampled token indices. Shape: (batch_size,)
    """
    raise NotImplementedError("Implement sample")


def greedy_decode(
    model: Module,
    input_ids: np.ndarray,
    max_new_tokens: int,
    eos_token_id: Optional[int] = None,
) -> np.ndarray:
    """Autoregressive greedy decoding.

    Generate tokens one at a time, always picking the highest-probability
    next token (argmax over the vocabulary). Simplest, fully deterministic.

    Algorithm:
        1. Set model to eval mode (model.eval()).
        2. Copy input_ids so the caller's array is not mutated.
        3. For each step (up to max_new_tokens):
           a. logits = model(generated), shape (batch, seq_len, vocab).
           b. Take the last position's logits: logits[:, -1, :]
           c. next_tokens = argmax(axis=-1), kept as a (batch, 1) column.
           d. Concatenate next_tokens onto generated along axis=-1.
           e. If eos_token_id is not None and ALL sequences in the batch just
              generated it, break early.
        4. Return the full sequence (prompt + generated tokens).

    Note: there is no autograd in the NumPy track, so the torch
    `torch.no_grad()` wrapper has no analogue and is simply omitted.

    Args:
        model: Language model. Takes input_ids of shape (batch, seq_len) and
               returns logits of shape (batch, seq_len, vocab_size).
        input_ids: Starting prompt tokens. Shape: (batch_size, prompt_len).
        max_new_tokens: Maximum number of new tokens to generate.
        eos_token_id: Optional end-of-sequence token ID. If provided and every
                      sequence in the batch generates this token, stop early.

    Returns:
        Full sequence array: (batch_size, prompt_len + num_generated).
    """
    raise NotImplementedError("Implement greedy_decode")
