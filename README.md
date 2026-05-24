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
| 19 | Mixture of Experts | Top-K gating, load-balancing loss, MoE layer | 20 min |
| 20 | Data Parallelism (DDP) | AllReduce, gradient sync, DDP memory model | 15 min |
| 21 | FSDP / ZeRO | ReduceScatter, AllGather, ZeRO-1/2/3 memory, FSDP forward/backward | 20 min |
| 22 | Pipeline Parallelism | Layer assignment, GPipe schedule, bubble fraction | 15 min |
| 23 | Vocab Parallel Cross Entropy | Distributed CE loss without all-gathering logits | 15 min |
| 24 | Dist Primitives | Real gloo all_reduce, all_gather, reduce_scatter, broadcast | 15 min |
| 25 | Dist Autograd | autograd.Function wrapping dist collectives (AllGather, ReduceScatter, DistLogSoftmax) | 20 min |
| 26 | Dist Mesh & Loss | DP×CP process groups, distributed cross-entropy across a 2D mesh | 20 min |
| 27 | Dist Vocab Parallel CE | Real dist vocab-parallel cross-entropy (upgrade of Ex 23) | 15 min |
| 28 | Distributed Debug & Train | Debug buggy GPT + fix DDP training, train to convergence (NVIDIA-style) | 30 min |
| 29 | Decoder-Only Transformer | Build GPT/LLaMA-style decoder (CausalSelfAttention + SwiGLU + RoPE + RMSNorm) | 25 min |
| 30 | MoE Transformer | Decoder-only transformer with MoE FFN blocks | 20 min |
| 31 | Hybrid Mamba-Transformer | Interleave Mamba SSM blocks with attention blocks | 20 min |
| 32 | Atomic Torch Op Flash Cards | 26 one-liner drills: unsqueeze/broadcasting, repeat_interleave, gather/scatter, masked_fill, topk, cumsum | 10 min |

### How to practice

#### Start a fresh practice session

Each practice session runs on its own branch so you can repeat exercises with a clean slate.

```bash
# Create a new branch for this session
git checkout -b practice/$(date +%Y-%m-%d) main

# Or name it after what you're focusing on
git checkout -b practice/efficiency-round main
```

#### Work through exercises

1. Read the exercise file: `exercises/01_tensor_ops/exercise.py`
2. Implement the functions (no peeking at solutions!)
3. Run tests: `pytest tests/test_01_tensor_ops.py -v`
4. Check solution only if stuck: `solutions/01_tensor_ops.py`

#### Simulate interview conditions

Pick a set of exercises, set a 60-minute timer, and work through them under pressure.

**Suggested sets (60 min each):**

| Set | Exercises | Focus |
|-----|-----------|-------|
| Fundamentals | 01, 02, 04, 08 | Core tensor ops, attention, sampling, losses |
| Training | 03, 05, 10, 14 | Training loop, optimizer, grad accumulation, checkpointing |
| Inference | 04, 09, 15, 17 | Sampling, KV cache, quantization, fused ops |
| Systems | 13, 14, 16, 18 | Memory estimation, checkpointing, packing, tensor parallelism |
| RL | 11, 12 | PPO/DPO/GRPO, bandits/TD/Q-learning |
| Distributed | 18, 20, 21, 22 | Tensor parallelism, DDP, FSDP/ZeRO, pipeline parallelism |

#### Check your progress

```bash
python score.py
```

This shows a scoreboard with problems solved per chapter. A problem counts as solved only when all its tests pass.

#### Disable exercises you don't need

You can skip chapters that are out of scope for your interview. Disabled exercises are shown in the scoreboard but excluded from all scoring totals.

**One-off (single run):**
```bash
python score.py --disable 11 12 18 20 21 22
```

**Persistent (all runs):** create `disabled_exercises.txt` in the project root:

```
# Skip RL and distributed training — not in scope
11
12
18
20
21
22
```

CLI `--disable` flags are merged with the file at runtime, so you can maintain a base set in the file and add temporary overrides on the command line.

#### Save or discard a session

```bash
# Happy with your work? Commit it on the practice branch.
git add exercises/ && git commit -m "Practice session — fundamentals set"

# Start fresh for the next round — switch back to main
git checkout main

# Or reset the current branch to retry the same set
git checkout -- exercises/
```

#### Compare sessions

```bash
# See which exercises you solved in a past session
git diff main..practice/2026-02-25 -- exercises/ | head -100

# List all your practice branches
git branch --list 'practice/*'
```

### Theory Review

- `theory/quiz/` — Flash cards covering Classic ML, RL, LLMs
- `theory/system_design/` — Story-driven system design scenarios

### Presentation Prep

- `presentation_prep/` — Outline templates for post-training topics
