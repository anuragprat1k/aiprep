"""
Solution 04 (NumPy): Sampling Strategies

Pure-NumPy port. Randomness uses the GLOBAL numpy RNG so the autouse
`np.random.seed(42)` fixture controls reproducibility.

torch -> numpy notes:
    torch.sort(x, descending=True)  ->  argsort(-x); take_along_axis
    scatter_(-1, idx, src)          ->  put_along_axis
    torch.multinomial(p, 1)         ->  inverse-CDF on np.random.rand
"""

from typing import Optional

import numpy as np

from exercises.np_nn import Module, softmax


def temperature_scale(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Scale logits by temperature."""
    if temperature <= 0:
        raise ValueError("Temperature must be positive")
    return logits / temperature


def top_k_filtering(logits: np.ndarray, k: int) -> np.ndarray:
    """Apply top-k filtering to logits."""
    if k <= 0:
        return logits

    vocab_size = logits.shape[-1]
    if k >= vocab_size:
        return logits

    # k-th largest value per row = threshold (keep dim for broadcasting).
    threshold = np.sort(logits, axis=-1)[..., -k][..., None]
    return np.where(logits < threshold, -np.inf, logits)


def top_p_filtering(logits: np.ndarray, p: float) -> np.ndarray:
    """Apply nucleus (top-p) sampling filtering."""
    if p >= 1.0:
        return logits

    # Descending sort along the last axis.
    sorted_indices = np.argsort(-logits, axis=-1)
    sorted_logits = np.take_along_axis(logits, sorted_indices, axis=-1)

    sorted_probs = softmax(sorted_logits, axis=-1)
    cumulative_probs = np.cumsum(sorted_probs, axis=-1)

    # The token pushing cumulative prob past p stays; only ones after it go.
    sorted_indices_to_remove = (cumulative_probs - sorted_probs) >= p
    sorted_logits = np.where(sorted_indices_to_remove, -np.inf, sorted_logits)

    # Scatter the modified sorted logits back to original token order.
    output = np.empty_like(logits)
    np.put_along_axis(output, sorted_indices, sorted_logits, axis=-1)
    return output


def sample(
    logits: np.ndarray,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
) -> np.ndarray:
    """Full sampling pipeline."""
    # 1. Temperature scaling
    logits = temperature_scale(logits, temperature)

    # 2. Top-k filtering
    if top_k > 0:
        logits = top_k_filtering(logits, top_k)

    # 3. Top-p filtering
    if top_p < 1.0:
        logits = top_p_filtering(logits, p=top_p)

    # 4. Convert to probabilities
    probs = softmax(logits, axis=-1)

    # 5. Categorical sample via inverse CDF on the global numpy RNG.
    cdf = np.cumsum(probs, axis=-1)
    r = np.random.rand(*probs.shape[:-1], 1)
    # argmax returns the first True -> first index where r < cdf.
    return (r < cdf).argmax(axis=-1)


def greedy_decode(
    model: Module,
    input_ids: np.ndarray,
    max_new_tokens: int,
    eos_token_id: Optional[int] = None,
) -> np.ndarray:
    """Autoregressive greedy decoding."""
    model.eval()
    generated = np.array(input_ids, copy=True)

    # No autograd in the NumPy track, so torch.no_grad() has no analogue.
    for _ in range(max_new_tokens):
        # Forward pass
        logits = model(generated)

        # Take logits for the last position
        next_token_logits = logits[:, -1, :]

        # Greedy: pick argmax, keep as a (batch, 1) column.
        next_tokens = next_token_logits.argmax(axis=-1, keepdims=True)

        # Append to sequence
        generated = np.concatenate([generated, next_tokens], axis=-1)

        # Check for EOS: stop when every sequence has generated it.
        if eos_token_id is not None:
            if np.all(next_tokens == eos_token_id):
                break

    return generated
