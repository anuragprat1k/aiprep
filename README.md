# LLM Training Interview Prep

Practice exercises for a 60-minute coding interview focused on training pipeline
components, tensor manipulation, and performance-focused problems.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Structure

### Coding Exercises (timed practice)

Each exercise has a problem file with skeleton code and a test file.
Work through them without AI tools — that's the interview constraint.

| # | Exercise | Focus | Target Time |
|---|----------|-------|-------------|
| 01 | Tensor Ops | Softmax, layer norm, matrix ops | 10 min |
| 02 | Multi-Head Attention | Full MHA from scratch | 15 min |
| 03 | Training Loop | Mixed-precision training step | 10 min |
| 04 | Sampling | Top-k, top-p, temperature | 10 min |
| 05 | Optimizers | AdamW from scratch | 10 min |
| 06 | Data Pipeline | Collation, padding, masking | 10 min |
| 07 | Positional Encodings | Sinusoidal + RoPE | 15 min |
| 08 | Loss Functions | Cross-entropy, label smoothing, KL div | 10 min |
| 09 | KV Cache | Inference-time KV caching | 15 min |
| 10 | Gradient Accumulation | Correct accumulation loop | 10 min |
| 11 | RL for LLMs | GAE, PPO clip, reward model, DPO, GRPO | 15 min |
| 12 | Sutton & Barto | Bandits, DP, MC, TD, SARSA, Q-learning, Dyna-Q | 20 min |
| 13 | Memory Estimation | Calculate training memory from model config | 10 min |
| 14 | Gradient Checkpointing | Activation recomputation (trade compute for memory) | 15 min |
| 15 | Quantization | Absmax, zero-point, per-channel INT8 quantization | 15 min |
| 16 | Sequence Packing | Pack sequences + block-diagonal attention masks | 15 min |
| 17 | Fused Operations | Fused softmax+mask, bias+GELU, residual+LN, linear+CE | 10 min |
| 18 | Tensor Parallelism | Column/row parallel linear, Megatron-LM MLP | 15 min |

### How to practice

1. Read the exercise file: `exercises/01_tensor_ops/exercise.py`
2. Implement the functions (no peeking at solutions!)
3. Run tests: `pytest tests/test_01_tensor_ops.py -v`
4. Check solution only if stuck: `solutions/01_tensor_ops.py`

**Simulate interview conditions:** Pick 3-4 exercises, set a 60-minute timer.

### Check your progress

```bash
python score.py
```

This shows a scoreboard with problems solved per chapter. A problem counts as solved only when all its tests pass.

### Theory Review

- `theory/quiz/` — Flash cards covering Classic ML, RL, LLMs
- `theory/system_design/` — Story-driven system design scenarios

### Presentation Prep

- `presentation_prep/` — Outline templates for post-training topics

## Flight Plan

**Outbound flight (12h):**
- Hours 1-2: Exercises 01-04 (timed, interview-style)
- Hours 3-4: Exercises 05-08 (timed, interview-style)
- Hours 5-6: Theory quiz self-test
- Hours 7-8: System design practice
- Hours 9-10: Exercises 09-11 + revisit weak areas
- Hours 11-12: Presentation outline drafting

**Return flight (12h):**
- Full mock interviews (3x 60-min coding rounds with different exercise combos)
- Theory deep-dive on weak areas
- Presentation rehearsal and refinement
