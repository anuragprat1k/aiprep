# Classic Machine Learning — Theory Quiz

A comprehensive set of questions and detailed answers for interview preparation covering foundational ML concepts.

---

## Bias-Variance Tradeoff

### Q1: What is the bias-variance tradeoff, and how does it relate to model complexity?

**Answer:**

The bias-variance tradeoff decomposes the expected prediction error of a model into three terms:

```
E[(y - f_hat(x))^2] = Bias^2 + Variance + Irreducible Noise
```

- **Bias** measures how far the average prediction of the model is from the true value. High bias means the model is systematically wrong — it underfits the data because its hypothesis class is too restrictive. A linear model fit to a quadratic relationship has high bias.

- **Variance** measures how much the model's predictions fluctuate across different training sets. High variance means the model is overfitting — it captures noise in the training data. A degree-20 polynomial fit to 25 data points has high variance.

- **Irreducible noise** (also called Bayes error) is the inherent noise in the data-generating process that no model can eliminate.

As model complexity increases, bias decreases (more flexible models can fit more patterns) but variance increases (more flexible models are more sensitive to the specific training set). The optimal model complexity minimizes the sum of bias squared and variance.

In practice, this tradeoff guides decisions like choosing model architecture, setting regularization strength, and deciding when to collect more data (high bias) vs. when to simplify the model (high variance). Modern deep learning partially challenges this with the "double descent" phenomenon, where very overparameterized models can have low test error despite having enough capacity to memorize training data, but the core intuition remains foundational.

---

### Q2: How would you diagnose whether a model suffers from high bias or high variance?

**Answer:**

The primary diagnostic tool is comparing training error to validation error:

- **High bias (underfitting):** Both training error and validation error are high. The model cannot even fit the training data well. The gap between training and validation error is small. Adding more training data will not help significantly.

- **High variance (overfitting):** Training error is low but validation error is much higher. The model fits the training data well but fails to generalize. The gap between training and validation error is large. Adding more training data can help by making it harder for the model to memorize.

Additional diagnostics:

1. **Learning curves:** Plot training and validation error as a function of training set size. For high bias, both curves plateau at a high error. For high variance, there is a persistent gap that closes slowly as data increases.

2. **Complexity curves:** Plot errors as a function of model complexity (e.g., polynomial degree, number of layers, regularization strength). The validation error will have a U-shape, and the minimum indicates the sweet spot.

3. **Cross-validation variance:** If cross-validation scores vary wildly across folds, the model likely has high variance.

Remedies for high bias: increase model complexity, add features, reduce regularization, use a more expressive architecture. Remedies for high variance: add regularization, reduce model complexity, get more training data, use dropout or ensembling.

---

## Regularization

### Q3: Compare L1 and L2 regularization. When would you prefer one over the other?

**Answer:**

**L2 regularization (Ridge)** adds `lambda * ||w||_2^2` to the loss. It penalizes the squared magnitude of weights, pushing all weights toward zero but rarely making them exactly zero. Geometrically, the L2 constraint is a sphere, and the intersection with the elliptical loss contours typically lands at a point where all weights are small but nonzero. The gradient of the penalty is `2 * lambda * w`, which is proportional to the weight itself — large weights get penalized more.

**L1 regularization (Lasso)** adds `lambda * ||w||_1` to the loss. It penalizes the absolute value of weights and tends to produce sparse solutions — many weights become exactly zero. Geometrically, the L1 constraint is a diamond (hypercube), and the corners of the diamond lie on the axes, so intersections with loss contours frequently happen at corners where some coordinates are zero. The gradient of the penalty is `lambda * sign(w)`, which is constant regardless of weight magnitude.

**When to prefer L1:**
- When you expect the true model to be sparse (few relevant features out of many).
- For feature selection — L1 automatically zeros out irrelevant features.
- When interpretability is important and you want to identify which features matter.

**When to prefer L2:**
- When many features are expected to contribute small amounts (dense signal).
- When features are correlated — L1 tends to arbitrarily pick one among correlated features, while L2 distributes weight among them.
- For numerical stability — L2 makes the optimization problem strongly convex.
- In deep learning, L2 (weight decay) is standard because sparsity in neural network weights is usually not desirable.

**Elastic Net** combines both: `alpha * ||w||_1 + (1 - alpha) * ||w||_2^2`, getting sparsity from L1 and the grouping effect from L2.

---

### Q4: What is dropout, and why does it work as a regularizer?

**Answer:**

Dropout randomly sets each neuron's activation to zero with probability `p` during training. At test time, all neurons are active but their outputs are scaled by `(1 - p)` (or equivalently, training activations are scaled by `1 / (1 - p)`, which is "inverted dropout").

**Why it works — multiple perspectives:**

1. **Ensemble interpretation:** Each forward pass uses a different random subnetwork. Training with dropout is approximately training an exponentially large ensemble of subnetworks that share weights. At test time, the scaled full network approximates the geometric average of all these subnetworks.

2. **Co-adaptation prevention:** Without dropout, neurons can develop complex co-dependencies where one neuron's "mistakes" are compensated by another. Dropout forces each neuron to learn useful features independently, since it cannot rely on any particular other neuron being present.

3. **Noise injection / implicit regularization:** Dropout injects multiplicative Bernoulli noise into activations. This noise acts as a regularizer by adding a penalty term to the effective loss that is related to the Fisher information, encouraging the model to be robust to perturbations.

4. **Bayesian interpretation:** Dropout training can be viewed as approximate variational inference in a Bayesian neural network, where the dropout mask corresponds to sampling from an approximate posterior over weights.

**Practical considerations:**
- Typical dropout rates: 0.1-0.5 (0.1 is common in transformers, 0.5 was common in early CNNs).
- Dropout is less commonly used in batch-normalized networks because batch norm already provides regularization.
- In modern transformer training, dropout is sometimes set to 0 and other regularization methods are preferred.
- Dropout should be turned off during evaluation/inference.

---

### Q5: What is the relationship between weight decay and L2 regularization? Are they always equivalent?

**Answer:**

For standard SGD, weight decay and L2 regularization are mathematically equivalent. Adding L2 regularization `lambda * ||w||^2 / 2` to the loss gives a gradient contribution of `lambda * w`, so the update becomes:

```
w <- w - lr * (grad_loss + lambda * w) = w * (1 - lr * lambda) - lr * grad_loss
```

Weight decay directly multiplies weights by `(1 - lr * lambda)` before the gradient step:

```
w <- w * (1 - lr * lambda) - lr * grad_loss
```

These are identical for SGD. However, **for adaptive optimizers like Adam, they are NOT equivalent.** This is the key insight from the "Decoupled Weight Decay" paper (Loshchilov & Hutter, 2019) that introduced AdamW.

In Adam with L2 regularization, the regularization gradient `lambda * w` gets divided by the second moment estimate, so large-weight dimensions (which tend to have large gradients and thus large second moments) get less regularization than intended. This effectively reduces the regularization effect.

AdamW instead applies weight decay directly (decoupled from the adaptive learning rate):

```
w <- w * (1 - lr * lambda) - lr * (Adam_step)
```

This ensures all weights are decayed uniformly regardless of the adaptive scaling, and empirically works much better. AdamW is now the standard optimizer for training transformers.

---

## Optimization

### Q6: Explain SGD with momentum. Why does momentum help, and how does Nesterov momentum differ?

**Answer:**

**Standard SGD** updates weights by: `w <- w - lr * gradient`. This can be slow in ravine-like loss landscapes where the gradient oscillates across the narrow dimension while making slow progress along the long dimension.

**SGD with momentum** maintains a velocity vector that accumulates past gradients:

```
v <- beta * v + gradient
w <- w - lr * v
```

(Some formulations include `(1 - beta)` scaling on the gradient term.)

Momentum helps in several ways:
- **Accelerates convergence** in consistent gradient directions by building up velocity.
- **Dampens oscillations** in high-curvature directions because oscillating gradients cancel out in the velocity.
- **Helps escape shallow local minima** and saddle points because the accumulated velocity can carry the iterate past small barriers.
- The typical momentum coefficient `beta` is 0.9, meaning the effective step considers roughly the last 10 gradients.

**Nesterov momentum** (Nesterov Accelerated Gradient) evaluates the gradient at the "lookahead" position rather than the current position:

```
v <- beta * v + gradient(w - lr * beta * v)
w <- w - lr * v
```

The intuition: standard momentum blindly follows the velocity and then corrects. Nesterov momentum first looks ahead to where the velocity would take you, then computes the gradient there. This provides a "correction" that can slow down before overshooting. Nesterov momentum achieves optimal convergence rate O(1/t^2) for convex functions, compared to O(1/t) for standard gradient descent.

In practice, momentum (Nesterov or standard) with SGD remains competitive with Adam for some tasks, particularly in computer vision where SGD with momentum often generalizes better than Adam.

---

### Q7: How does Adam work, and what are its key hyperparameters?

**Answer:**

Adam (Adaptive Moment Estimation) maintains per-parameter adaptive learning rates using exponential moving averages of the first and second moments of gradients:

```
m_t = beta1 * m_{t-1} + (1 - beta1) * g_t          # First moment (mean)
v_t = beta2 * v_{t-1} + (1 - beta2) * g_t^2         # Second moment (uncentered variance)
m_hat = m_t / (1 - beta1^t)                           # Bias correction
v_hat = v_t / (1 - beta2^t)                           # Bias correction
w <- w - lr * m_hat / (sqrt(v_hat) + epsilon)
```

**Key hyperparameters:**

- **Learning rate (lr):** Typically 1e-4 to 1e-3 for most tasks, 1e-4 to 3e-4 for transformers. Still the most important hyperparameter.

- **beta1 (default 0.9):** Controls the decay rate of the first moment (momentum-like). Higher values give more smoothing of gradient direction. Sometimes reduced to 0.0 in some LLM training setups.

- **beta2 (default 0.999):** Controls the decay rate of the second moment (adaptive scaling). Higher values give a longer memory of gradient magnitudes. For LLM training, 0.95 is common to allow faster adaptation.

- **epsilon (default 1e-8):** Prevents division by zero. Usually not tuned, but can matter for mixed-precision training (1e-6 or 1e-7 may be needed for fp16 stability).

**Bias correction** is crucial in early training. Since `m_0 = 0` and `v_0 = 0`, the estimates are biased toward zero initially. Dividing by `(1 - beta^t)` corrects this, and the correction becomes negligible after enough steps (t >> 1/(1-beta)).

**Why Adam works well:**
- Adapts learning rates per-parameter, so parameters with sparse gradients get larger effective learning rates.
- Combines momentum (via first moment) with adaptive scaling (via second moment).
- Relatively robust to hyperparameter choices compared to SGD.

**Known issues:**
- May not generalize as well as SGD for some tasks (though AdamW largely fixes this).
- Can converge to sharp minima if not combined with weight decay.
- The adaptive learning rate can become too small for infrequent features, addressed by variants like AMSGrad.

---

### Q8: What are learning rate schedules, and which ones are commonly used in LLM training?

**Answer:**

A learning rate schedule adjusts the learning rate over the course of training. Using a fixed learning rate is suboptimal because early training benefits from larger steps (to make rapid progress) while late training benefits from smaller steps (to fine-tune the solution).

**Common schedules:**

1. **Linear warmup + cosine decay:** The dominant schedule for LLM training. The learning rate linearly increases from 0 (or a small value) to the peak learning rate over a warmup period (e.g., first 1-5% of training), then follows a cosine curve down to some minimum (often ~10% of peak or 0).

   Warmup helps because: (a) Adam's second moment estimates are inaccurate early on, so large steps can be destabilizing; (b) early gradients on random weights can be very large.

2. **Step decay:** Multiply lr by a factor (e.g., 0.1) at predefined milestones. Common in vision (e.g., decay at epochs 30, 60, 90). Simple but requires knowing good milestone points.

3. **Linear decay:** Linearly decrease lr from peak to 0. Used in some NLP fine-tuning setups.

4. **Inverse square root:** `lr = lr_0 / sqrt(t)`. Used in the original Transformer paper. Includes warmup.

5. **Warmup-Stable-Decay (WSD):** Used in some recent LLM training runs. Warmup, then hold constant for most of training, then decay. Benefits: you can extend training without committing to a cosine schedule length upfront, and you can "anneal" the model at any point.

6. **Cyclic learning rates / one-cycle:** Oscillate the learning rate. Can help escape local minima. Less common for LLMs but used in some fine-tuning settings.

**Practical considerations for LLMs:**
- Peak learning rate scales with batch size (often linear or square root scaling).
- Warmup duration scales with batch size — larger batches need longer warmup.
- The cosine schedule requires knowing total training steps upfront, which can be inconvenient; WSD avoids this.
- For fine-tuning, much lower peak learning rates are used (e.g., 1e-5 to 5e-5 vs. 1e-4 to 3e-4 for pretraining).

---

### Q9: What is the loss landscape of neural networks like, and why are saddle points more of a concern than local minima in high dimensions?

**Answer:**

The loss landscape of a neural network is the surface defined by the loss function over the high-dimensional weight space. Key properties:

**Saddle points dominate over local minima in high dimensions.** At a critical point (where gradient = 0), the Hessian eigenvalues determine the nature of the point. For a local minimum, ALL eigenvalues must be positive. For a saddle point, there is a mixture of positive and negative eigenvalues. In a d-dimensional space, the probability that all d eigenvalues are positive shrinks exponentially with d. For a random function, the fraction of negative eigenvalues at a critical point correlates with the loss value — high-loss critical points tend to be saddle points, while low-loss critical points are more likely to be local minima.

**Local minima in neural networks tend to be "good."** Empirical evidence suggests that most local minima in neural networks have loss values close to the global minimum. The loss landscape has many nearly-equivalent local minima connected by low-loss paths (mode connectivity). This is partly because neural networks have many symmetries (permutation of neurons, scaling, etc.) creating equivalent solutions.

**Flat vs. sharp minima:** A flat minimum (low curvature in all directions) is widely believed to generalize better than a sharp minimum (high curvature). Intuition: if the minimum is flat, small perturbations (like seeing test data instead of training data) don't change the loss much. SGD noise naturally biases optimization toward flatter minima because sharp minima have small "basins of attraction." This is one reason SGD with large learning rates and small batches can generalize better than full-batch gradient descent.

**Loss landscape structure:**
- The landscape becomes smoother with overparameterization.
- Skip connections (residual networks) significantly smooth the landscape.
- Batch normalization also helps smooth the landscape.
- The loss landscape is highly non-convex but has benign non-convexity in practice.

---

## Generalization Theory

### Q10: What is PAC learning, and what is the basic PAC bound?

**Answer:**

**PAC (Probably Approximately Correct) learning** is a theoretical framework for understanding when learning is feasible. A concept class C is PAC-learnable if there exists an algorithm that, for any distribution over inputs and any target concept in C:

- Given `m` training examples drawn i.i.d. from the distribution,
- With probability at least `1 - delta` (the "probably" part),
- Returns a hypothesis with error at most `epsilon` (the "approximately correct" part),
- In time polynomial in `1/epsilon`, `1/delta`, and relevant problem parameters.

**The basic (finite hypothesis class) PAC bound:**

For a finite hypothesis class H of size |H|, the number of training samples needed to achieve error at most epsilon with probability at least 1 - delta is:

```
m >= (1 / epsilon) * (ln|H| + ln(1/delta))
```

This comes from a union bound over all hypotheses: the probability that any specific hypothesis has low training error but high true error decreases exponentially with m. We union-bound over all |H| hypotheses.

**Key takeaways:**
- Sample complexity grows logarithmically with the size of the hypothesis class — you need surprisingly few samples relative to the number of hypotheses you're searching over.
- There's a tradeoff: richer hypothesis classes (larger |H|) can reduce bias but require more samples.
- PAC learning makes no assumptions about the data distribution (distribution-free).
- The framework motivated concepts like VC dimension for infinite hypothesis classes.

**Limitations:** PAC bounds are often extremely loose — they might suggest you need billions of samples for a problem that works fine with thousands. They provide worst-case guarantees that are rarely tight in practice. But the framework is valuable for understanding what makes learning possible in principle.

---

### Q11: What is VC dimension, and what is the intuition behind it?

**Answer:**

**VC (Vapnik-Chervonenkis) dimension** measures the capacity of a hypothesis class — the complexity of functions it can represent. Formally, the VC dimension of a hypothesis class H is the largest number of points that H can shatter.

**Shattering** means: for a set of n points, H can realize all 2^n possible binary labelings. If H can shatter n points but cannot shatter any set of n+1 points, then VC(H) = n.

**Examples:**
- Linear classifiers in R^d have VC dimension d+1. In 2D, a line can shatter any 3 non-collinear points (achieve all 8 labelings) but cannot shatter any set of 4 points.
- A single threshold on R (classify x > theta as positive) has VC dimension 1.
- The set of all functions has infinite VC dimension.
- A neural network's VC dimension depends on its architecture, roughly proportional to the number of parameters times log(number of parameters) for networks with threshold activations.

**Why it matters — the VC generalization bound:**

```
True error <= Training error + O(sqrt((VC * log(m/VC) + log(1/delta)) / m))
```

The second term is the "complexity penalty." It says:
- Higher VC dimension (more complex model) means larger gap between training and true error.
- More training data (larger m) shrinks the gap.
- The bound holds uniformly for all hypotheses in H with probability 1 - delta.

**Intuition:** VC dimension captures the "effective number of degrees of freedom" of a model. A model with high VC dimension can fit more labeling patterns, which is powerful but also means it can overfit more easily.

**Limitations for deep learning:** Classical VC bounds for neural networks based on parameter count give vacuous bounds (the bound is greater than 1) for modern overparameterized networks. This has motivated newer generalization theories based on PAC-Bayes, compression, algorithmic stability, and norm-based bounds, though a fully satisfactory theory of deep learning generalization remains open.

---

## Kernel Methods and SVMs

### Q12: What is the kernel trick, and why is it powerful?

**Answer:**

The **kernel trick** allows algorithms that operate on inner products of data points to implicitly work in a high-dimensional (even infinite-dimensional) feature space without ever explicitly computing the feature vectors in that space.

**Setup:** Many algorithms (SVMs, PCA, ridge regression) can be expressed purely in terms of inner products `<x_i, x_j>`. If we want to use a nonlinear feature map `phi(x)` to map data to a higher-dimensional space, we'd need to compute `<phi(x_i), phi(x_j)>`. The kernel trick replaces this with a kernel function `K(x_i, x_j) = <phi(x_i), phi(x_j)>` that can be computed directly from the original inputs, without ever computing `phi(x)`.

**Examples:**
- **Linear kernel:** `K(x, y) = x^T y` — just the dot product.
- **Polynomial kernel:** `K(x, y) = (x^T y + c)^d` — corresponds to all polynomial features up to degree d.
- **RBF (Gaussian) kernel:** `K(x, y) = exp(-||x - y||^2 / (2 * sigma^2))` — corresponds to an infinite-dimensional feature space. This is remarkable: you're implicitly working in infinite dimensions at finite computational cost.

**Why it's powerful:**
1. **Computational efficiency:** Computing `phi(x)` for the RBF kernel would require infinite dimensions. The kernel trick avoids this entirely.
2. **Modularity:** You can swap kernels to change the feature space without changing the algorithm.
3. **Mercer's theorem:** Any positive semi-definite function is a valid kernel, providing a rich class of similarity measures.
4. **Representer theorem:** The optimal solution in kernel methods can always be expressed as a linear combination of kernel evaluations at training points: `f(x) = sum_i alpha_i K(x_i, x)`.

**Limitations:** Kernel methods scale poorly with dataset size — the kernel matrix is n x n, so training is O(n^2) in memory and O(n^3) in time for exact methods. This limits applicability to datasets with at most ~100K points without approximation techniques (random Fourier features, Nystrom approximation).

---

### Q13: Explain the SVM objective, the role of support vectors, and the concept of the margin.

**Answer:**

A **Support Vector Machine (SVM)** finds the maximum-margin hyperplane that separates two classes.

**Hard-margin SVM (linearly separable data):**

```
Minimize:    (1/2) * ||w||^2
Subject to:  y_i * (w^T x_i + b) >= 1  for all i
```

The constraint ensures all points are correctly classified with a margin of at least 1/||w||. Minimizing ||w||^2 maximizes the margin (distance between the decision boundary and the nearest points).

**The margin** is `2 / ||w||` — the distance between the two parallel hyperplanes `w^T x + b = +1` and `w^T x + b = -1`. A larger margin provides better generalization (VC theory connects margin to effective capacity reduction).

**Support vectors** are the training points that lie exactly on the margin boundaries (where `y_i * (w^T x_i + b) = 1`). They are the "hardest" points to classify and they completely determine the decision boundary. If you remove any non-support-vector point from the training set, the solution doesn't change. This gives SVMs a form of sparsity — the model depends on only a subset of training points.

**Soft-margin SVM (non-separable data):**

```
Minimize:    (1/2) * ||w||^2 + C * sum_i xi_i
Subject to:  y_i * (w^T x_i + b) >= 1 - xi_i,  xi_i >= 0
```

Slack variables `xi_i` allow points to violate the margin (or even be misclassified). The hyperparameter C controls the tradeoff: large C penalizes violations heavily (small margin, low training error), small C allows more violations (large margin, higher training error but potentially better generalization).

**The hinge loss** interpretation: the soft-margin SVM minimizes `(1/2) * ||w||^2 + C * sum_i max(0, 1 - y_i * f(x_i))`. The `max(0, 1 - y_i * f(x_i))` term is the hinge loss. Points correctly classified with margin >= 1 incur zero loss.

**Dual formulation** is important because: (a) it reveals the kernel trick — the dual depends only on inner products `x_i^T x_j`; (b) it shows that the solution is a sparse combination of support vectors; (c) it converts an optimization over d-dimensional w to optimization over n Lagrange multipliers (useful when d >> n).

---

## Ensemble Methods

### Q14: How does bagging work, and why does it reduce variance?

**Answer:**

**Bagging (Bootstrap Aggregating)** is an ensemble method that trains multiple models on different bootstrap samples of the training data and averages their predictions (for regression) or takes a majority vote (for classification).

**Procedure:**
1. Generate B bootstrap samples by sampling n points with replacement from the training set.
2. Train a base model on each bootstrap sample.
3. Aggregate predictions: average for regression, majority vote for classification.

**Why it reduces variance:**

Consider B i.i.d. random variables, each with variance `sigma^2`. Their average has variance `sigma^2 / B`. Bagged models are not fully independent (they share training data), so the variance of the average is:

```
Var(average) = rho * sigma^2 + ((1 - rho) / B) * sigma^2
```

where `rho` is the pairwise correlation between models and `sigma^2` is the variance of each model. As B increases, the second term vanishes, but the first term remains. The variance reduction is bounded by the correlation `rho`.

**Key insight:** Bagging reduces variance without significantly increasing bias (assuming base models have low bias). This is why it works best with high-variance, low-bias base models like deep decision trees.

**Random Forests** extend bagging by additionally randomizing feature selection at each split (using only a random subset of `sqrt(d)` or `d/3` features). This decorrelates the trees (reduces `rho`), which further reduces variance. Without feature randomization, all trees might split on the same dominant feature, making them highly correlated and limiting the variance reduction.

**Out-of-bag (OOB) estimation:** Each bootstrap sample includes about 63.2% of the original data (since `(1 - 1/n)^n -> 1/e`). The remaining ~36.8% can be used as a validation set for that model. Aggregating OOB predictions provides a nearly unbiased estimate of generalization error without needing a separate validation set.

---

### Q15: How does boosting work? Explain AdaBoost and gradient boosting.

**Answer:**

**Boosting** builds an ensemble sequentially, where each new model focuses on correcting the errors of the previous ensemble. Unlike bagging (which reduces variance), boosting primarily reduces bias by combining many weak learners into a strong one.

**AdaBoost:**
1. Initialize uniform sample weights: `w_i = 1/n`.
2. For each round t:
   a. Train a weak learner `h_t` on the weighted training set.
   b. Compute weighted error: `epsilon_t = sum of w_i for misclassified points`.
   c. Compute model weight: `alpha_t = 0.5 * log((1 - epsilon_t) / epsilon_t)`.
   d. Update sample weights: increase weights on misclassified points, decrease on correct ones. `w_i <- w_i * exp(-alpha_t * y_i * h_t(x_i))`.
   e. Renormalize weights.
3. Final prediction: `H(x) = sign(sum_t alpha_t * h_t(x))`.

AdaBoost can be shown to minimize an exponential loss function, and it provably reduces training error exponentially fast (as long as each weak learner is slightly better than random).

**Gradient Boosting:**
A more general framework that works with any differentiable loss function:
1. Initialize with a constant prediction: `F_0(x) = argmin_c sum L(y_i, c)`.
2. For each round t:
   a. Compute pseudo-residuals: `r_i = -dL/dF(x_i)` evaluated at `F_{t-1}(x_i)`.
   b. Fit a base learner `h_t` to the pseudo-residuals.
   c. Choose step size `gamma_t` by line search.
   d. Update: `F_t(x) = F_{t-1}(x) + learning_rate * gamma_t * h_t(x)`.

**Why boosting works:** It can be viewed as gradient descent in function space. Each new model takes a "step" in the direction that most reduces the loss. The functional gradient at each point is the negative residual, so we fit a model to approximate this functional gradient.

**XGBoost / LightGBM** are modern implementations that add:
- Regularization on tree complexity.
- Second-order Taylor expansion of the loss (Newton's method in function space).
- Efficient histogram-based splitting.
- Column subsampling (like random forests).
- GPU acceleration.

**Bias-variance perspective:** Boosting primarily reduces bias (each round corrects remaining errors) but can increase variance if run too long (overfitting). Regularization via learning rate (shrinkage), early stopping, and tree depth limits controls this.

---

### Q16: Why do ensemble methods work so well in practice? Explain the "wisdom of crowds" effect.

**Answer:**

Ensemble methods work because of several complementary mechanisms:

**1. Variance reduction (the statistical view):** Averaging predictions from diverse models reduces variance. If errors are uncorrelated, variance drops by 1/B. Even with correlated models, the variance reduction can be substantial. This is the primary mechanism behind bagging.

**2. Bias reduction (the computational view):** The ensemble's effective hypothesis class is richer than any individual model. A weighted combination of weak models can approximate complex functions. Boosting exploits this: no single weak learner can fit the data well, but their combination can.

**3. The Condorcet Jury Theorem analog:** If each model is better than random (accuracy > 50%) and errors are somewhat independent, the probability that the majority vote is correct approaches 1 as the number of models increases. For this to work, models must be diverse — they should make different errors.

**4. Regularization effect:** The averaging process smooths out individual models' idiosyncrasies. This is related to Bayesian model averaging, where predictions are weighted by posterior probability.

**What makes ensembles diverse (the key ingredient):**
- **Bagging:** Random subsets of data.
- **Random forests:** Random subsets of data AND features.
- **Boosting:** Re-weighting of data points.
- **Stacking:** Different model architectures.
- **Random initialization:** Different local optima.

**The "diversity vs. accuracy" tradeoff:** Each model should be as accurate as possible, but the ensemble benefits from diversity (uncorrelated errors). Random forests navigate this by using full-depth trees (high accuracy per tree) with random feature selection (diversity). The optimal balance depends on the problem.

**In deep learning:** Ensembles of neural networks (training 5-10 models with different random seeds) reliably improve performance by 1-2% but at 5-10x cost. This is why many Kaggle winners use ensembles but production systems often don't.

---

## Information Theory

### Q17: Define entropy, cross-entropy, and KL divergence. How do they relate to each other?

**Answer:**

**Entropy** `H(P)` measures the average information content (or uncertainty) of a distribution P:

```
H(P) = -sum_x P(x) * log P(x)
```

It's the expected number of bits needed to encode samples from P using the optimal code. Maximum entropy occurs for the uniform distribution (maximum uncertainty). Entropy is always non-negative and equals zero only for deterministic distributions.

**Cross-entropy** `H(P, Q)` measures the average number of bits needed to encode samples from distribution P using an optimal code designed for distribution Q:

```
H(P, Q) = -sum_x P(x) * log Q(x)
```

When Q = P, cross-entropy equals entropy (optimal encoding). When Q differs from P, cross-entropy is higher — you're using a suboptimal code.

**KL divergence** `D_KL(P || Q)` measures how much extra information is needed when using Q instead of P:

```
D_KL(P || Q) = sum_x P(x) * log(P(x) / Q(x)) = H(P, Q) - H(P)
```

**Key relationship:**

```
Cross-entropy(P, Q) = Entropy(P) + KL_divergence(P || Q)
```

Since `H(P)` is constant for a fixed data distribution P, minimizing cross-entropy `H(P, Q)` over the model distribution Q is equivalent to minimizing KL divergence `D_KL(P || Q)`. This is why cross-entropy loss is the standard for classification — it's equivalent to finding the model distribution Q closest to the data distribution P in KL divergence.

**Properties of KL divergence:**
- `D_KL(P || Q) >= 0` with equality iff P = Q (Gibbs' inequality).
- **Not symmetric:** `D_KL(P || Q) != D_KL(Q || P)`.
- Not a metric (violates triangle inequality).
- `D_KL(P || Q)` penalizes Q heavily where P has mass but Q doesn't (mode-covering).
- `D_KL(Q || P)` penalizes Q heavily where Q has mass but P doesn't (mode-seeking).

**Why this matters for ML:** In MLE, we minimize `D_KL(P_data || P_model)` (mode-covering, avoids missing modes). In variational inference, we minimize `D_KL(Q || P_posterior)` (mode-seeking, tends to pick one mode). The direction of KL divergence has major practical consequences.

---

### Q18: What is mutual information, and how is it used in machine learning?

**Answer:**

**Mutual information** `I(X; Y)` measures the amount of information that one random variable X provides about another random variable Y:

```
I(X; Y) = D_KL(P(X,Y) || P(X) * P(Y))
         = H(X) + H(Y) - H(X,Y)
         = H(X) - H(X|Y)
         = H(Y) - H(Y|X)
```

It measures how much knowing X reduces the uncertainty about Y (and vice versa). `I(X; Y) = 0` iff X and Y are independent. Unlike correlation, mutual information captures all statistical dependencies, not just linear ones.

**Interpretations:**
- The KL divergence between the joint distribution and the product of marginals — how far X and Y are from being independent.
- The reduction in entropy of Y when X is known (or vice versa).
- The shared information between X and Y.

**Applications in ML:**

1. **Feature selection:** Select features that maximize mutual information with the target variable. This captures nonlinear dependencies that correlation misses. Algorithms: mRMR (maximum relevance, minimum redundancy) selects features with high MI with the target and low MI with each other.

2. **Information bottleneck:** Compress input X into a representation T that preserves information about Y: maximize I(T; Y) while minimizing I(T; X). This provides a theoretical framework for understanding representation learning.

3. **Contrastive learning objectives:** InfoNCE loss (used in CLIP, SimCLR) can be interpreted as a lower bound on mutual information between two views of the data.

4. **Decision trees:** Information gain (the criterion for splitting) is the mutual information between the feature threshold and the label: `I(Y; X_j > threshold) = H(Y) - H(Y | X_j > threshold)`.

5. **Variational autoencoders:** The ELBO can be expressed in terms of mutual information between latent and observed variables.

**Estimation challenges:** For continuous variables, MI is hard to estimate. Methods include binning (loses information), k-nearest-neighbor estimators (KSG), and neural estimators (MINE — Mutual Information Neural Estimation). The estimation difficulty increases rapidly with dimensionality.

---

## Maximum Likelihood and Bayesian Methods

### Q19: Compare maximum likelihood estimation (MLE) and maximum a posteriori (MAP) estimation.

**Answer:**

**MLE** finds the parameter values that maximize the likelihood of the observed data:

```
theta_MLE = argmax_theta P(D | theta) = argmax_theta prod_i P(x_i | theta)
```

Equivalently (taking the log):

```
theta_MLE = argmax_theta sum_i log P(x_i | theta)
```

**MAP** finds the parameter values that maximize the posterior distribution:

```
theta_MAP = argmax_theta P(theta | D) = argmax_theta P(D | theta) * P(theta)
```

Equivalently:

```
theta_MAP = argmax_theta [sum_i log P(x_i | theta) + log P(theta)]
```

**Comparison:**

| Aspect | MLE | MAP |
|--------|-----|-----|
| Prior | None (or implicit uniform prior) | Explicit prior P(theta) |
| Regularization | No built-in regularization | Prior acts as regularization |
| Overfitting | More prone to overfitting | More robust, especially with small data |
| Uncertainty | Point estimate, no uncertainty quantification | Still a point estimate |
| Convergence | Consistent and asymptotically efficient | Consistent (prior washes out with enough data) |

**Key connection to regularization:**
- MAP with a Gaussian prior `P(theta) = N(0, sigma^2 * I)` is equivalent to MLE with L2 regularization. The log-prior becomes `-||theta||^2 / (2 * sigma^2)`, which is the L2 penalty (with regularization strength `lambda = 1 / sigma^2`).
- MAP with a Laplace prior `P(theta) = Laplace(0, b)` is equivalent to MLE with L1 regularization.

**Limitations of both:**
- Both give point estimates — they don't capture the full posterior distribution over parameters.
- They don't naturally provide uncertainty in predictions.
- MAP can be sensitive to parameterization (the MAP estimate can change under reparameterization because the prior density transforms).

**Full Bayesian inference** (computing the full posterior and marginalizing) avoids these issues but is usually intractable for complex models. Approximations include variational inference, MCMC, and ensemble methods.

---

### Q20: What is variational inference, and how does it relate to the ELBO?

**Answer:**

**Variational inference (VI)** approximates an intractable posterior distribution `P(theta | D)` by finding the closest distribution within a tractable family Q:

```
q*(theta) = argmin_{q in Q} D_KL(q(theta) || P(theta | D))
```

The posterior `P(theta | D) = P(D | theta) * P(theta) / P(D)` is intractable because the evidence `P(D) = integral P(D | theta) * P(theta) d(theta)` is typically an intractable integral.

**The ELBO (Evidence Lower Bound):**

Since we can't compute `D_KL(q || p_posterior)` directly (it requires `log P(D)` which is intractable), we instead maximize the ELBO, which is equivalent:

```
log P(D) = ELBO(q) + D_KL(q(theta) || P(theta | D))
```

Since KL divergence is non-negative and `log P(D)` is constant:

```
ELBO(q) = E_q[log P(D | theta)] - D_KL(q(theta) || P(theta)) <= log P(D)
```

Maximizing the ELBO is equivalent to minimizing `D_KL(q || p_posterior)`.

**ELBO decomposition:**
- `E_q[log P(D | theta)]`: Expected log-likelihood — encourages q to place mass where the data is well-explained.
- `-D_KL(q(theta) || P(theta))`: Negative KL from prior — encourages q to stay close to the prior (regularization).

**Mean-field VI:** The simplest variational family assumes all parameters are independent: `q(theta) = prod_i q_i(theta_i)`. This makes optimization tractable but can miss correlations.

**Applications:**
- **VAEs:** Variational autoencoders use VI where q is the encoder (approximating the posterior over latent variables) and the generative model is the decoder.
- **Bayesian neural networks:** VI can approximate the weight posterior, enabling uncertainty estimation.
- **Topic models:** Latent Dirichlet Allocation was a classic VI success.

**Reparameterization trick:** For gradient-based optimization of the ELBO, we need gradients through sampling. The reparameterization trick expresses sampling from `q(theta; phi)` as a deterministic transformation of noise: `theta = mu + sigma * epsilon, epsilon ~ N(0, I)`. This allows backpropagation through the sampling step, enabling efficient optimization via SGD.

---

### Q21: What is the difference between frequentist and Bayesian approaches to machine learning?

**Answer:**

**Frequentist perspective:**
- Parameters are fixed but unknown constants.
- Probability refers to long-run frequencies of events.
- Inference is about finding the single best parameter estimate (MLE, MAP).
- Uncertainty is expressed through confidence intervals, which have a frequentist interpretation: "If I repeated this experiment many times, 95% of the intervals would contain the true parameter."
- Model selection uses criteria like AIC, BIC, cross-validation.

**Bayesian perspective:**
- Parameters are random variables with probability distributions.
- Probability represents degrees of belief.
- Inference computes the full posterior distribution over parameters given data.
- Predictions integrate over all possible parameter values, weighted by their posterior probability: `P(y_new | x_new, D) = integral P(y_new | x_new, theta) * P(theta | D) d(theta)`.
- Uncertainty is naturally quantified — the width of the posterior reflects parameter uncertainty.
- Model selection uses the marginal likelihood (Bayesian evidence) `P(D | M)`.

**Practical differences:**

1. **With limited data:** Bayesian methods shine because the prior provides useful regularization and the posterior honestly reflects high uncertainty. Frequentist methods may overfit or give overconfident estimates.

2. **With abundant data:** The differences diminish — the likelihood dominates the prior, and Bayesian and frequentist estimates converge.

3. **Computational cost:** Full Bayesian inference is typically much more expensive (MCMC, VI) than point estimation (MLE, MAP). This is why large-scale deep learning predominantly uses frequentist/MAP-like approaches.

4. **Calibration:** Bayesian predictions tend to be better calibrated (predicted probabilities match empirical frequencies) because they account for parameter uncertainty. Frequentist models, especially overconfident deep networks, often need post-hoc calibration (temperature scaling, Platt scaling).

5. **Neural networks:** Bayesian deep learning (e.g., MC Dropout, deep ensembles, Bayes by Backprop) attempts to bring Bayesian benefits to deep learning but is still a research frontier. In practice, deep ensembles (training multiple models with different random seeds) provide a practical approximation to Bayesian model averaging.

---

## Feature Selection and Dimensionality Reduction

### Q22: How does PCA work, and what assumptions does it make?

**Answer:**

**Principal Component Analysis (PCA)** finds orthogonal directions in the data that capture the maximum variance.

**Procedure:**
1. Center the data: subtract the mean from each feature.
2. Compute the covariance matrix: `C = (1/n) * X^T * X`.
3. Compute eigendecomposition: `C = V * Lambda * V^T`, where columns of V are eigenvectors and Lambda is diagonal with eigenvalues.
4. The k principal components are the k eigenvectors with the largest eigenvalues.
5. Project data onto these components: `Z = X * V_k`.

Equivalently, PCA finds the rank-k matrix that minimizes the reconstruction error `||X - X_k||_F^2` (Eckart-Young-Mirsky theorem).

**Assumptions:**
1. **Linearity:** PCA assumes that the most important structure in the data lies in a linear subspace. Nonlinear structure is missed (kernel PCA addresses this).
2. **Variance = importance:** PCA equates variance with information. High-variance directions are preserved. But a high-variance direction might be noise, and a low-variance direction might be the signal.
3. **Orthogonality:** Principal components are orthogonal. Real latent factors might not be.
4. **Mean-centered, continuous data:** PCA works best with mean-centered, approximately Gaussian data.

**Choosing the number of components:**
- **Explained variance ratio:** Keep enough components to explain, e.g., 95% of the total variance.
- **Scree plot:** Look for an "elbow" in the eigenvalue spectrum.
- **Cross-validation:** Choose k that minimizes reconstruction error on held-out data.

**Connections:**
- PCA is equivalent to finding the directions that maximize the variance of the projected data.
- PCA corresponds to the singular value decomposition (SVD) of the centered data matrix.
- Probabilistic PCA adds a generative model: `x = W * z + mu + noise`, where `z ~ N(0, I)` and `noise ~ N(0, sigma^2 * I)`. MLE for W recovers PCA directions.
- PCA can be viewed as a linear autoencoder (no nonlinearity, squared error loss).

**Practical tips:**
- Always center (and often scale) the data before PCA.
- PCA is sensitive to feature scales — standardize features if they have different units.
- For very high-dimensional data, use randomized PCA or incremental PCA.
- PCA doesn't use labels — it's unsupervised. Linear Discriminant Analysis (LDA) is the supervised analog.

---

### Q23: Compare t-SNE and UMAP for dimensionality reduction and visualization.

**Answer:**

Both t-SNE and UMAP are nonlinear dimensionality reduction methods used primarily for visualization, but they differ in important ways.

**t-SNE (t-distributed Stochastic Neighbor Embedding):**
- Converts pairwise distances in high-dimensional space to probability distributions using Gaussian kernels.
- Converts pairwise distances in low-dimensional space to probability distributions using Student-t kernels (the t-distribution has heavier tails, which alleviates the "crowding problem").
- Minimizes the KL divergence between the two distributions.
- Perplexity hyperparameter controls the effective number of neighbors (typically 5-50).

**UMAP (Uniform Manifold Approximation and Projection):**
- Based on Riemannian geometry and algebraic topology (fuzzy simplicial sets), but in practice constructs a weighted k-nearest-neighbor graph.
- Optimizes a cross-entropy-like objective between the high-dimensional and low-dimensional graphs.
- Parameters: n_neighbors (similar to perplexity) and min_dist (controls how tightly points cluster).

**Key differences:**

1. **Speed:** UMAP is significantly faster, especially for large datasets (minutes vs. hours). UMAP scales approximately O(n) with approximate nearest neighbors, while t-SNE is O(n * log(n)) with the Barnes-Hut approximation.

2. **Global structure:** UMAP better preserves global relationships between clusters (relative distances between clusters are more meaningful). t-SNE focuses on local structure and can distort between-cluster distances arbitrarily.

3. **Cluster sizes:** t-SNE tends to make all clusters similar sizes regardless of actual density differences. UMAP better preserves density differences.

4. **Determinism:** Both are stochastic, but UMAP is more reproducible across runs.

5. **Dimensions:** UMAP works well for embedding into dimensions > 2 (useful for downstream ML tasks). t-SNE is typically only used for 2D visualization.

**Important caveats for both:**
- Distances within clusters are meaningful; distances between clusters should be interpreted with caution (especially for t-SNE).
- Hyperparameters significantly affect the result — always try multiple settings.
- These are for visualization and exploration, not typically for feature extraction for downstream models.
- Neither preserves density perfectly — a tight cluster in the visualization doesn't necessarily mean high density in the original space.

---

## Additional Topics

### Q24: What is the No Free Lunch theorem, and what does it imply for machine learning practice?

**Answer:**

The **No Free Lunch (NFL) theorem** (Wolpert, 1996) states that, averaged over all possible problems (all possible data distributions), no learning algorithm is better than any other — including random guessing.

**Formal statement:** For any two learning algorithms A and B, their performance averaged uniformly over all possible target functions is identical.

**Implications:**

1. **There is no universally best algorithm.** An algorithm that excels on one class of problems must perform worse on another class. This is why algorithm selection (choosing the right tool for the problem) is important.

2. **Assumptions are necessary.** Any practical algorithm that works well must encode assumptions (inductive biases) about the problem structure. These assumptions make it perform well on problems matching those assumptions but poorly on problems that violate them.

3. **What matters is the match between algorithm and problem.** The success of deep learning doesn't contradict NFL — it tells us that the inductive biases of deep learning (compositionality, locality, translation invariance in CNNs, etc.) match the structure of real-world problems remarkably well.

**What it does NOT mean:**
- It does not mean all algorithms perform the same on a specific problem — they can differ dramatically.
- It does not make ML hopeless — real-world problems have structure that can be exploited.
- It does not apply to specific problem distributions (e.g., smooth functions, natural images) — only to the uniform average over all possible problems.

**Practical takeaway:** Always consider the inductive biases of your model and whether they match your problem. There's no substitute for understanding your data and choosing appropriate methods.

---

### Q25: Explain the difference between generative and discriminative models. Give examples and discuss tradeoffs.

**Answer:**

**Discriminative models** learn the conditional distribution `P(Y | X)` directly — they model the decision boundary between classes.
- Examples: logistic regression, SVMs, neural network classifiers, CRFs.

**Generative models** learn the joint distribution `P(X, Y) = P(X | Y) * P(Y)` and use Bayes' rule for classification: `P(Y | X) = P(X | Y) * P(Y) / P(X)`.
- Examples: Naive Bayes, Gaussian mixture models, Hidden Markov Models, VAEs, GPT (for language).

**Tradeoffs:**

| Aspect | Discriminative | Generative |
|--------|---------------|------------|
| **Asymptotic performance** | Generally better — directly optimizes for the task | May waste capacity modeling P(X) |
| **Sample efficiency** | Needs more data | Can be more sample-efficient (Ng & Jordan 2002: Naive Bayes reaches asymptotic error faster than logistic regression) |
| **Flexibility** | Only makes predictions | Can generate samples, detect outliers, handle missing data |
| **Assumptions** | Fewer assumptions about data distribution | Must model the full data distribution |
| **Robustness** | More robust to model misspecification for classification | If generative assumptions wrong, classification suffers |
| **Semi-supervised** | Harder to leverage unlabeled data | Naturally uses unlabeled data (fit P(X)) |

**The Ng & Jordan (2002) result:** On asymptotic performance, discriminative models win. But generative models (Naive Bayes) can reach their (somewhat worse) asymptotic error with O(log d) samples while discriminative models (logistic regression) need O(d) samples. So with very limited data, generative models can be better.

**In modern deep learning:** The distinction has blurred. Large language models are generative (model P(text)) but achieve state-of-the-art discriminative performance via prompting. Contrastive learning (CLIP) is discriminative but learns rich representations useful for generation. The most powerful systems often combine both approaches.

---

### Q26: What is the curse of dimensionality, and how does it affect machine learning?

**Answer:**

The **curse of dimensionality** refers to the collection of phenomena that arise when working with data in high-dimensional spaces, where many intuitions from 2D or 3D break down.

**Key phenomena:**

1. **Volume of space grows exponentially.** A hypercube with side length 1 in d dimensions has volume 1, but a ball of radius 1 has volume that goes to 0 as d grows. This means data points become increasingly sparse — to maintain the same density of points, you need exponentially more data.

2. **Distance concentration.** In high dimensions, the ratio of the maximum distance to the minimum distance between points converges to 1:
   ```
   (max_distance - min_distance) / min_distance -> 0 as d -> infinity
   ```
   All points become roughly equidistant, making distance-based methods (k-NN, kernel methods, clustering) less discriminative.

3. **Volume near the surface.** Most of the volume of a high-dimensional ball is concentrated near its surface. For a d-dimensional ball, the fraction of volume within the outer 1% shell is `1 - 0.99^d`, which approaches 1 for large d.

4. **Sampling difficulty.** To get a representative sample, you need exponentially more points. A grid with 10 points per dimension requires 10^d points for d dimensions.

**Implications for ML:**

- **k-NN degrades:** When all points are equidistant, nearest neighbors become meaningless. k-NN needs exponentially more data as d grows.
- **Kernel methods:** The RBF kernel becomes uniform when all distances are similar.
- **Feature selection is critical:** Removing irrelevant features is crucial to avoid the curse.
- **Regularization is necessary:** In high dimensions, there are many more ways to overfit.

**Why deep learning survives:** Real-world high-dimensional data (images, text) typically lies on a much lower-dimensional manifold. A 1000x1000 image has 1M pixels but natural images occupy a tiny fraction of that space. Deep learning learns this manifold structure implicitly. Also, the compositionality and weight sharing in neural networks provide strong inductive biases that combat the curse.

---

### Q27: Explain the concepts of precision, recall, F1 score, and ROC-AUC. When would you prefer one metric over another?

**Answer:**

For a binary classifier:

- **Precision** = TP / (TP + FP) = "Of all positive predictions, how many were actually positive?" Answers: "How trustworthy are the positive predictions?"

- **Recall (Sensitivity)** = TP / (TP + FN) = "Of all actual positives, how many did we catch?" Answers: "How complete is our detection?"

- **F1 Score** = 2 * (Precision * Recall) / (Precision + Recall) = harmonic mean of precision and recall. Ranges from 0 to 1. The harmonic mean penalizes extreme imbalance between precision and recall.

- **ROC-AUC** = Area under the ROC (Receiver Operating Characteristic) curve, which plots True Positive Rate (recall) vs. False Positive Rate at various classification thresholds. AUC = 0.5 means random, AUC = 1.0 means perfect.

**When to prefer which:**

- **Precision:** When false positives are costly. Example: spam filtering (marking a legitimate email as spam is worse than letting some spam through). Medical screening for a rare condition where positives trigger expensive follow-up.

- **Recall:** When false negatives are costly. Example: cancer detection (missing a cancer case is worse than a false alarm). Fraud detection (missing fraud is worse than investigating false alarms).

- **F1 Score:** When you need to balance precision and recall, especially with imbalanced classes. Class imbalance makes accuracy misleading (99% accuracy when 99% of data is negative is useless). F1 is threshold-dependent — you need to pick a classification threshold.

- **ROC-AUC:** When you want a threshold-independent measure of how well the model ranks positive examples above negative ones. Good for comparing models without committing to a threshold. However, AUC can be misleading for highly imbalanced datasets (PR-AUC is better in that case).

- **PR-AUC (Precision-Recall AUC):** Better than ROC-AUC for imbalanced datasets because it focuses on the positive class performance without being inflated by the large number of true negatives.

**Additional metrics:** Specificity (TNR), Matthews Correlation Coefficient (MCC, which is balanced even on imbalanced data), Cohen's Kappa.

---

### Q28: What is the difference between online learning and batch learning?

**Answer:**

**Batch learning:** The model is trained on the entire training dataset at once (or in mini-batches drawn from the full dataset). The model sees all the data, updates parameters, and is then deployed. To incorporate new data, you typically retrain from scratch or fine-tune.

**Online learning:** The model is updated incrementally as each new data point (or small batch) arrives. The model makes a prediction, receives feedback, and updates its parameters one example at a time.

**Key differences:**

1. **Data availability:** Batch assumes all data is available upfront. Online learning handles streaming data where data arrives sequentially and may not be stored.

2. **Adaptation:** Online learning can adapt to changing distributions (concept drift, non-stationarity). Batch learning captures the distribution at training time and is static until retrained.

3. **Computational cost:** Online learning has low per-update cost and constant memory. Batch learning may require storing and processing the entire dataset.

4. **Theory:** Online learning is analyzed via regret bounds: the cumulative loss compared to the best fixed strategy in hindsight. For convex online learning, algorithms like online gradient descent achieve O(sqrt(T)) regret.

**Online learning algorithms:**
- **Perceptron:** The original online classification algorithm.
- **Online SGD:** Standard gradient descent applied one example at a time.
- **Bandit algorithms:** When you only observe the reward for the action taken (partial feedback), like in recommendation systems.
- **Follow-the-regularized-leader (FTRL):** Used in large-scale online advertising (Google).

**Practical considerations:**
- Online learning is vulnerable to catastrophic forgetting — the model can lose previously learned patterns when adapting to new data.
- Online learning is important for recommendation systems, ad clicks, and other applications with rapidly evolving data.
- Many production ML systems use a hybrid: periodic batch retraining combined with online updates between retraining cycles.

---

### Q29: Explain the expectation-maximization (EM) algorithm. What problem does it solve, and how?

**Answer:**

The **EM algorithm** is an iterative method for finding maximum likelihood estimates when the model involves latent (unobserved) variables. It solves the problem: "How do I fit a model when some of the data is missing or some variables are hidden?"

**Problem setup:** We observe data X but there are latent variables Z. We want to maximize `log P(X | theta) = log sum_Z P(X, Z | theta)`, but the sum/integral inside the log makes direct optimization difficult.

**The algorithm alternates between two steps:**

**E-step (Expectation):** Compute the expected value of the complete-data log-likelihood with respect to the current estimate of the latent variable posterior:

```
Q(theta | theta_old) = E_{Z|X,theta_old}[log P(X, Z | theta)]
```

This computes the posterior distribution over latent variables `P(Z | X, theta_old)` using the current parameter estimates.

**M-step (Maximization):** Find the parameters that maximize Q:

```
theta_new = argmax_theta Q(theta | theta_old)
```

**Key properties:**
- **Monotonic improvement:** Each EM iteration is guaranteed to increase (or maintain) the log-likelihood. `log P(X | theta_new) >= log P(X | theta_old)`.
- **Convergence to a local maximum** (or saddle point), not necessarily the global maximum.
- **Connection to ELBO:** EM can be viewed as coordinate ascent on the ELBO, alternating between optimizing the variational distribution (E-step) and the parameters (M-step).

**Classic example — Gaussian Mixture Models (GMMs):**
- Latent variables Z_i indicate which Gaussian component generated data point x_i.
- E-step: Compute responsibilities `gamma_{ik} = P(Z_i = k | x_i, theta_old)` — the probability each point belongs to each cluster.
- M-step: Update means, covariances, and mixing weights using the responsibilities as soft assignments.

**Limitations:**
- Sensitive to initialization (can converge to poor local optima).
- Can be slow to converge.
- E-step can be intractable for complex models (motivating variational EM).
- Assumes the model family is correct.

---

### Q30: What is calibration in machine learning, and why does it matter?

**Answer:**

**Calibration** refers to how well a model's predicted probabilities reflect the true likelihood of outcomes. A well-calibrated model that predicts "80% probability of class 1" should be correct about 80% of the time among all predictions where it says 80%.

**Formally:** A model is perfectly calibrated if: `P(Y = 1 | f(X) = p) = p` for all p in [0, 1].

**Why it matters:**
1. **Decision making:** When predicted probabilities feed into downstream decisions (medical diagnosis, loan approval, ad bidding), calibration directly affects the quality of those decisions.
2. **Uncertainty quantification:** An uncalibrated model may be overconfident (predicts 99% when true probability is 70%) or underconfident.
3. **Multi-model combination:** Combining predictions from multiple models requires calibrated probabilities for principled fusion.

**Common calibration issues:**
- **Modern deep networks are often overconfident** — they assign high probabilities to incorrect predictions. This has worsened with increased model depth and width.
- **Temperature scaling** is the simplest and often most effective fix: divide logits by a learned temperature T > 1 (T > 1 makes the model less confident). T is learned on a validation set after training.

**Measuring calibration:**
- **Reliability diagram:** Plot predicted probability (binned) vs. actual frequency of positive class. A well-calibrated model follows the diagonal.
- **Expected Calibration Error (ECE):** Weighted average of |predicted probability - actual frequency| across bins.
- **Brier score:** Mean squared error of predicted probabilities.

**Calibration methods:**
1. **Temperature scaling:** Single parameter T, very effective, preserves ranking.
2. **Platt scaling:** Fit a logistic regression on logits using a validation set.
3. **Isotonic regression:** Non-parametric, fits a monotonic function from predicted to calibrated probabilities.
4. **Histogram binning:** Group predictions into bins and assign each bin its observed frequency.

**Note:** Calibration post-processing preserves the model's discrimination (ranking/AUC) while fixing the probability scale. You don't need to retrain the model.
