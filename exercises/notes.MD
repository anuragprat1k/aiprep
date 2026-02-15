Coding
1. what is the mental model for dims and keepdims

dim specifies which axis to collapse/reduce over. For a tensor of shape (batch, seq, hidden):
- dim=0 reduces over batch -> shape (seq, hidden)
- dim=-1 reduces over hidden -> shape (batch, seq)
keepdim=True keeps the reduced dimension as size 1 instead of removing it, so you can
broadcast the result back against the original tensor. E.g. x.mean(dim=-1, keepdim=True)
on shape (2,3,4) gives (2,3,1) instead of (2,3), which lets you do x - x.mean(dim=-1, keepdim=True) directly.

2. what does unbiased do in  x.var(dim=dims, unbiased=False, keepdim=True)

unbiased=True (default) uses Bessel's correction: divides by N-1 instead of N. This gives
an unbiased estimate of population variance from a sample. unbiased=False divides by N,
giving the biased (but lower-MSE) estimator. Layer norm uses unbiased=False because we're
computing the variance of the actual activations (the full "population" for that layer),
not estimating population stats from a sample. Note: in newer PyTorch, use
correction=0 instead of unbiased=False.

3. what is the difference between F.softmax and torch.softmax

They are identical. torch.softmax is an alias for torch.nn.functional.softmax (i.e. F.softmax).
Use whichever is more convenient given your imports. F.softmax is more common in practice
since you typically already have `import torch.nn.functional as F`.

4. diff between masked fill and torch.where?

Both can apply masks, but differ in interface:
- masked_fill(mask, value): in-place-style, sets positions where mask is True to value.
  Reads naturally for "fill these positions with -inf". Returns a new tensor (not actually in-place unless using masked_fill_).
- torch.where(condition, x, y): ternary select, picks from x where condition is True,
  y where False. More general (can pick between two different tensors).
For attention masking both work: scores.masked_fill(mask == 0, -1e9) vs
torch.where(mask == 1, scores, torch.tensor(-1e9)). masked_fill is more readable for
the common case of filling with a constant.

5. what is d_k and d_v in attention?

d_k is the dimensionality of queries and keys per head. d_v is the dimensionality of
values per head. In standard transformers, d_k = d_v = d_model / num_heads (e.g. 768/12 = 64).
We scale by 1/sqrt(d_k) in the attention score because the dot product of two d_k-dimensional
vectors has variance proportional to d_k (assuming unit-variance entries), so dividing by
sqrt(d_k) keeps the scores at unit variance, preventing softmax from saturating into
near-one-hot distributions for large d_k.

6. understand .view and .contiguous. What is the diff between .view and .reshape

- .view() reinterprets the tensor's shape without copying data. It requires the tensor
  to be contiguous in memory (elements laid out sequentially in row-major order).
- .contiguous() returns a contiguous copy of the tensor if it isn't already. Operations
  like .transpose() make a tensor non-contiguous (they change strides but not data layout).
- .reshape() works like .view() when possible but falls back to copying if the tensor
  isn't contiguous. So .reshape() = .view() when contiguous, .contiguous().view() otherwise.
Rule of thumb: use .view() when you know the tensor is contiguous (e.g. right after a
linear layer). After a .transpose(), either call .contiguous().view() or just .reshape().

7. in MHA, we don't have separate parameters per head but just reshape Q,K,V into num_heads and then combine. This is mathematically equivalent and more efficient.

Correct. A single W_q of shape (d_model, d_model) is equivalent to num_heads separate
matrices of shape (d_model, d_k) stacked together. After the linear projection, we
reshape (batch, seq, d_model) -> (batch, seq, num_heads, d_k) -> transpose to
(batch, num_heads, seq, d_k). This way all heads are computed in one matmul instead of
num_heads separate ones, which is much more GPU-friendly.

Sutton & Barto
Read 3 chapters so far. It starts off with introducing the k-bandit problem and talks about the different ways to approximate it (epsilon-greedy, UCB search, gradient methods), extends to contextual bandit (outcome is dependent on state and action), introduces MDP. When states and actions are finite, the action values can be estimated in a table hence this is called tabular learning. Exact, albeit expensive, analytical solutions exist here if you want to solve for the Bellman equations.

Each chapter has exercises which will nice to do on pen and paper. What are Bellman backups?

A Bellman backup is a single update step where you replace a state's value with the
right-hand side of the Bellman equation. For value iteration:
  V(s) <- max_a sum_{s'} P(s'|s,a) [R(s,a,s') + gamma * V(s')]
You "back up" the value from successor states into the current state. One full sweep
over all states = one iteration. The term "backup" comes from the idea that information
flows backward from future states to the current state through the backup diagram
(the tree of possible next states).

Enter Dynamic Programming ..