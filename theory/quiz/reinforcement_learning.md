# Reinforcement Learning — Theory Quiz

A comprehensive set of questions and detailed answers for interview preparation, with emphasis on RL concepts relevant to LLM training and alignment.

---

## MDP Framework

### Q1: Define the Markov Decision Process (MDP) framework and its components.

**Answer:**

A **Markov Decision Process** is the formal mathematical framework for sequential decision-making under uncertainty. It is defined by the tuple `(S, A, P, R, gamma)`:

- **S (State space):** The set of all possible states the environment can be in. A state must satisfy the Markov property — the future depends only on the current state, not the history of how we got there. In practice, states may need to encode enough history to make this approximately true.

- **A (Action space):** The set of all possible actions the agent can take. Can be discrete (e.g., {left, right, up, down}) or continuous (e.g., torque applied to a joint).

- **P (Transition function):** `P(s' | s, a)` gives the probability of transitioning to state s' when taking action a in state s. This captures the environment's dynamics. In model-based RL, we learn or know P; in model-free RL, we don't need it explicitly.

- **R (Reward function):** `R(s, a, s')` or `R(s, a)` gives the immediate reward for a transition. The reward signal defines the task — it tells the agent what to optimize for. Reward design is critical and notoriously difficult.

- **gamma (Discount factor):** `gamma in [0, 1)` determines how much the agent values future rewards relative to immediate rewards. The discounted return from time t is `G_t = sum_{k=0}^{infinity} gamma^k * R_{t+k+1}`. With gamma = 0, the agent is myopic (only cares about immediate reward). With gamma close to 1, the agent is far-sighted. Gamma also ensures the sum converges for infinite-horizon problems.

**The objective:** Find a policy `pi(a | s)` (a mapping from states to actions, possibly stochastic) that maximizes the expected cumulative discounted reward:

```
J(pi) = E_pi[sum_{t=0}^{infinity} gamma^t * R_t]
```

**The Markov property** is the key assumption: `P(s_{t+1} | s_t, a_t) = P(s_{t+1} | s_0, a_0, ..., s_t, a_t)`. If this doesn't hold, you need a POMDP (Partially Observable MDP) or you need to augment the state with history.

**In the context of RLHF for LLMs:** The state is the generated sequence so far, the action is the next token, the transition is deterministic (appending the token), the reward is typically sparse (given at the end of generation by the reward model), and gamma is usually 1 (no discounting within a single generation).

---

### Q2: What is the Bellman equation, and why is it fundamental to RL?

**Answer:**

The **Bellman equation** expresses a recursive relationship between the value of a state and the values of its successor states. It is the foundation of almost all RL algorithms.

**Bellman equation for V^pi (state-value under policy pi):**

```
V^pi(s) = E_pi[R(s, a) + gamma * V^pi(s')]
         = sum_a pi(a|s) * sum_{s'} P(s'|s,a) * [R(s,a,s') + gamma * V^pi(s')]
```

This says: the value of a state equals the expected immediate reward plus the discounted value of the next state, where the expectation is over the policy's action choice and the environment's transitions.

**Bellman equation for Q^pi (action-value under policy pi):**

```
Q^pi(s, a) = E[R(s,a) + gamma * sum_{a'} pi(a'|s') * Q^pi(s', a')]
```

**Bellman optimality equations (for the optimal value functions V* and Q*):**

```
V*(s) = max_a sum_{s'} P(s'|s,a) * [R(s,a,s') + gamma * V*(s')]
Q*(s,a) = sum_{s'} P(s'|s,a) * [R(s,a,s') + gamma * max_{a'} Q*(s', a')]
```

**Why it's fundamental:**

1. **Dynamic programming:** The Bellman equation enables value iteration and policy iteration — algorithms that solve MDPs exactly when the model (P, R) is known.

2. **Temporal difference learning:** TD methods (Q-learning, SARSA) use the Bellman equation as a bootstrapping target. Instead of waiting for the full return, they estimate value using the immediate reward + estimated value of the next state.

3. **Deep RL:** DQN and related methods train neural networks to approximately satisfy the Bellman equation by minimizing `(Q(s,a) - [r + gamma * max_{a'} Q(s',a')])^2`.

4. **Policy evaluation:** Repeatedly applying the Bellman equation converges to the true value function for any given policy.

5. **Contraction property:** The Bellman backup operator is a gamma-contraction in the infinity norm, which guarantees convergence of value iteration.

---

## Value Functions

### Q3: Explain V(s), Q(s,a), and the advantage function A(s,a). How are they related?

**Answer:**

**V^pi(s) — State-value function:** The expected cumulative discounted return starting from state s and following policy pi:

```
V^pi(s) = E_pi[sum_{t=0}^{infinity} gamma^t * R_t | s_0 = s]
```

It answers: "How good is it to be in state s if I follow policy pi?"

**Q^pi(s,a) — Action-value function:** The expected cumulative discounted return starting from state s, taking action a, and then following policy pi:

```
Q^pi(s,a) = E_pi[sum_{t=0}^{infinity} gamma^t * R_t | s_0 = s, a_0 = a]
```

It answers: "How good is it to take action a in state s and then follow policy pi?"

**A^pi(s,a) — Advantage function:**

```
A^pi(s,a) = Q^pi(s,a) - V^pi(s)
```

It answers: "How much better (or worse) is action a compared to the average action under policy pi in state s?"

**Relationships:**

```
V^pi(s) = E_{a ~ pi}[Q^pi(s,a)] = sum_a pi(a|s) * Q^pi(s,a)
A^pi(s,a) = Q^pi(s,a) - V^pi(s)
E_{a ~ pi}[A^pi(s,a)] = 0  (by definition, the average advantage is zero)
```

**Why the advantage function is useful:**

1. **Variance reduction in policy gradients:** Using A(s,a) instead of Q(s,a) as the signal for policy gradient updates significantly reduces variance. Since E[A] = 0, the advantage naturally centers the gradient signal — positive advantages reinforce actions and negative advantages discourage them, without the large baseline shifts that come from using raw returns.

2. **Clearer learning signal:** The advantage isolates the effect of the action from the "goodness" of the state. If you're in a great state (high V), all actions might have high Q values, but the advantage correctly identifies which actions are better than average.

3. **GAE (Generalized Advantage Estimation):** In practice, the advantage is estimated using a blend of TD errors at different time horizons, controlled by a parameter lambda:
   ```
   A_GAE = sum_{l=0}^{infinity} (gamma * lambda)^l * delta_{t+l}
   ```
   where `delta_t = r_t + gamma * V(s_{t+1}) - V(s_t)` is the TD error. lambda = 0 gives the one-step TD advantage (low variance, high bias), lambda = 1 gives the Monte Carlo advantage (high variance, low bias).

---

## Temporal Difference Learning

### Q4: What is temporal difference (TD) learning, and how does it compare to Monte Carlo methods?

**Answer:**

**TD learning** updates value estimates using the current reward plus the estimated value of the next state (bootstrapping), rather than waiting for the complete episode return.

**TD(0) update:**

```
V(s_t) <- V(s_t) + alpha * [r_t + gamma * V(s_{t+1}) - V(s_t)]
```

The term `r_t + gamma * V(s_{t+1})` is the TD target, and `delta_t = r_t + gamma * V(s_{t+1}) - V(s_t)` is the TD error.

**Monte Carlo (MC) update:**

```
V(s_t) <- V(s_t) + alpha * [G_t - V(s_t)]
```

where `G_t = r_t + gamma * r_{t+1} + gamma^2 * r_{t+2} + ...` is the actual return from time t to the end of the episode.

**Comparison:**

| Aspect | TD Learning | Monte Carlo |
|--------|------------|-------------|
| **Bootstrapping** | Yes — uses estimated V(s_{t+1}) | No — uses actual returns |
| **Bias** | Biased (estimate depends on V which may be wrong) | Unbiased (uses true returns) |
| **Variance** | Lower variance (uses single-step rewards + estimates) | Higher variance (full return has many random steps) |
| **Episode completion** | Can learn online, mid-episode | Must wait for episode to end |
| **Convergence** | Converges with function approximation (under conditions) | Convergent in tabular case |
| **Markov assumption** | Exploits Markov property (good if it holds) | Doesn't require Markov property |

**TD(lambda) — bridging the gap:** The TD(lambda) algorithm interpolates between TD(0) and Monte Carlo using the lambda parameter:
- lambda = 0: TD(0), one-step bootstrapping.
- lambda = 1: Monte Carlo, full returns.
- 0 < lambda < 1: Multi-step blend, averaging n-step returns with exponentially decaying weights.

**Key algorithms based on TD:**
- **SARSA** (on-policy): `Q(s,a) <- Q(s,a) + alpha * [r + gamma * Q(s',a') - Q(s,a)]` where a' is the action actually taken.
- **Q-learning** (off-policy): `Q(s,a) <- Q(s,a) + alpha * [r + gamma * max_{a'} Q(s',a') - Q(s,a)]`.

Q-learning uses the max over actions in the next state, which corresponds to the optimal Bellman equation, making it off-policy (can learn the optimal policy while following an exploratory policy).

---

### Q5: What is Q-learning, and what is the deadly triad problem?

**Answer:**

**Q-learning** is an off-policy TD algorithm that directly learns the optimal action-value function Q*:

```
Q(s_t, a_t) <- Q(s_t, a_t) + alpha * [r_t + gamma * max_{a'} Q(s_{t+1}, a') - Q(s_t, a_t)]
```

It's off-policy because it updates toward the max (optimal) action regardless of what action was actually taken. The agent can follow an exploratory policy (e.g., epsilon-greedy) while learning the optimal Q-function.

**DQN (Deep Q-Network)** extends Q-learning to use neural networks as function approximators, with key innovations:
- **Experience replay:** Store transitions in a buffer and sample mini-batches for training, breaking the correlation between consecutive samples.
- **Target network:** Use a separate, periodically updated copy of Q for computing targets, reducing the instability of a moving target.

**The deadly triad** refers to the combination of three features that can cause divergence in RL:

1. **Function approximation** (e.g., neural networks instead of tables): Approximate Q-functions can propagate errors and create self-fulfilling overestimates.

2. **Bootstrapping** (using estimated values in the update target): Errors in the estimate compound through recursive updates.

3. **Off-policy learning** (learning about a different policy than the one generating data): The distribution of states visited doesn't match the policy being evaluated, causing distribution mismatch.

Any two of these three are fine — the combination of all three can cause the value estimates to diverge to infinity. For example:
- Tabular Q-learning (off-policy + bootstrapping, no function approximation): converges.
- Monte Carlo with function approximation (off-policy + function approximation, no bootstrapping): converges.
- On-policy TD with function approximation (bootstrapping + function approximation, no off-policy): converges (under mild conditions).

**Solutions/mitigations:**
- Target networks (DQN) partially address this by decoupling the update from the target.
- Double DQN reduces overestimation bias by decoupling action selection from evaluation.
- Distributional RL and conservative Q-learning also help with stability.
- On-policy methods (PPO, A2C) avoid the triad entirely by not using off-policy data.

---

## Exploration vs. Exploitation

### Q6: What is the exploration-exploitation tradeoff, and what are common strategies?

**Answer:**

**The tradeoff:** An RL agent must balance:
- **Exploitation:** Taking the best known action to maximize immediate reward.
- **Exploration:** Trying new or uncertain actions to discover potentially better strategies.

Pure exploitation can get stuck at a suboptimal policy (never discovering a better one). Pure exploration wastes time trying things known to be bad. The optimal balance depends on the remaining time horizon and the uncertainty about the environment.

**Common strategies:**

1. **Epsilon-greedy:** With probability epsilon, take a random action; otherwise, take the greedy action. Simple but unintelligent — it explores uniformly regardless of uncertainty. Often combined with a decaying epsilon (more exploration early, less later).

2. **Boltzmann (softmax) exploration:** Choose actions proportionally to `exp(Q(s,a) / tau)` where tau is a temperature parameter. High tau: uniform exploration. Low tau: greedy exploitation. More informed than epsilon-greedy because it explores promising actions more.

3. **Upper Confidence Bound (UCB):** Select the action that maximizes `Q(s,a) + c * sqrt(log(t) / N(s,a))`, where N(s,a) is the visit count and c controls exploration. The bonus term is large for rarely-visited actions and shrinks with more visits. Provably optimal in multi-armed bandits (achieves logarithmic regret).

4. **Thompson Sampling:** Maintain a posterior distribution over Q-values (or model parameters). At each step, sample from the posterior and act greedily with respect to the sample. This naturally balances exploration (uncertain actions sometimes sample high) and exploitation (well-known good actions are likely to sample high). Often the most practical Bayesian approach.

5. **Intrinsic motivation / curiosity:** Add a bonus reward for visiting novel states or reducing prediction error. Examples: count-based exploration (bonus inversely proportional to visit count), Random Network Distillation (RND) uses prediction error of a random network as a novelty signal, ICM (Intrinsic Curiosity Module) uses forward model prediction error.

6. **Optimism in the face of uncertainty:** Initialize Q-values optimistically (higher than the true maximum). This encourages the agent to try each action at least once because untried actions appear promising.

**In practice for LLMs:** Exploration is handled differently — during RLHF, the policy samples diverse completions (which is a form of exploration), and the KL penalty against the reference policy prevents the policy from collapsing to a single output (which would be pure exploitation of the reward model).

---

## Policy Gradient Methods

### Q7: Derive the REINFORCE algorithm and explain why it works.

**Answer:**

**Policy gradient methods** directly parameterize the policy `pi_theta(a|s)` and optimize the expected return with respect to theta using gradient ascent.

**The objective:**

```
J(theta) = E_{tau ~ pi_theta}[R(tau)] = E_{tau ~ pi_theta}[sum_t gamma^t * r_t]
```

where tau = (s_0, a_0, r_0, s_1, a_1, r_1, ...) is a trajectory.

**The policy gradient theorem:**

```
nabla_theta J(theta) = E_{tau ~ pi_theta}[sum_t nabla_theta log pi_theta(a_t | s_t) * G_t]
```

where `G_t = sum_{k=t}^{T} gamma^{k-t} * r_k` is the return from time t.

**Derivation sketch:**

```
nabla J = nabla E_tau[R(tau)]
        = nabla integral P(tau | theta) * R(tau) d(tau)
        = integral nabla P(tau | theta) * R(tau) d(tau)
        = integral P(tau | theta) * nabla log P(tau | theta) * R(tau) d(tau)   [log-derivative trick]
        = E_tau[nabla log P(tau | theta) * R(tau)]
```

The key insight is the **log-derivative trick**: `nabla P = P * nabla log P`. Since `P(tau | theta) = P(s_0) * prod_t pi_theta(a_t|s_t) * P(s_{t+1}|s_t,a_t)`, the transition probabilities P(s'|s,a) cancel out:

```
nabla log P(tau | theta) = sum_t nabla log pi_theta(a_t | s_t)
```

The gradient depends only on the policy, not the environment dynamics. This is model-free.

**REINFORCE algorithm:**
1. Sample a trajectory tau by running the policy.
2. For each timestep t, compute the return G_t.
3. Update: `theta <- theta + alpha * sum_t nabla log pi_theta(a_t | s_t) * G_t`.

**Why it works:**
- Actions that led to high returns have their log-probability increased (they're reinforced).
- Actions that led to low returns have their log-probability decreased.
- This is an unbiased estimate of the true policy gradient.

**Problem: high variance.** The raw returns G_t can vary enormously, making gradients noisy. Solutions:

- **Baseline subtraction:** Replace G_t with `G_t - b(s_t)`, where b is any function of state (not action). The estimate remains unbiased: `E[nabla log pi * b] = 0`. A common baseline is the value function V(s), making the signal the advantage A(s,a) = G_t - V(s_t).

- **Advantage estimation:** Use GAE (Generalized Advantage Estimation) for a bias-variance tradeoff.

- **Reward-to-go:** Use `G_t` (future returns) instead of `R(tau)` (total return), since actions at time t cannot affect past rewards.

---

### Q8: What is the difference between on-policy and off-policy learning? Why does it matter for policy gradient methods?

**Answer:**

**On-policy:** The policy being evaluated and improved is the same policy used to collect data. SARSA, REINFORCE, A2C, PPO are on-policy. After each policy update, you need to collect new data with the updated policy.

**Off-policy:** The policy being evaluated (target policy) is different from the policy used to collect data (behavior policy). Q-learning, DQN, SAC are off-policy. Old data remains useful — you can learn from a replay buffer of past experience.

**Why it matters for policy gradients:**

The policy gradient theorem requires expectations under the current policy:

```
nabla J = E_{tau ~ pi_theta}[...]
```

If data was collected by a different policy `pi_old`, the expectation is wrong. This is why vanilla REINFORCE and A2C are on-policy — after updating theta, the old data is invalid and must be discarded.

This is wasteful: you collect a batch of data, make one update, and throw away all the data.

**Importance sampling** can correct for the distribution mismatch:

```
E_{tau ~ pi_theta}[f(tau)] = E_{tau ~ pi_old}[(pi_theta(tau) / pi_old(tau)) * f(tau)]
```

The importance weight `pi_theta(tau) / pi_old(tau)` reweights the old data to account for the distribution change. However, importance weights can have extreme variance (especially for long trajectories where the weight is a product over all timesteps), making learning unstable.

**PPO's solution:** Clip the importance ratio to prevent it from becoming too large, limiting how far the new policy can deviate from the old policy per update. This allows multiple gradient steps on the same batch of data while maintaining stability.

**Tradeoffs:**
- On-policy: stable, simple, but sample-inefficient (each data point used once).
- Off-policy: sample-efficient (replay buffer), but harder to stabilize, risk of the deadly triad.
- In practice for LLM training: PPO is "mildly off-policy" — it reuses each batch for a few gradient steps but not for long. GRPO and other recent methods have different on/off-policy characteristics.

---

## Actor-Critic Methods

### Q9: What is the actor-critic architecture, and what are its advantages over pure policy gradient or value-based methods?

**Answer:**

**Actor-critic** methods combine a policy (the "actor") with a value function (the "critic"):

- **Actor:** A parameterized policy `pi_theta(a|s)` that selects actions. Updated using policy gradient with the critic's estimates.
- **Critic:** A parameterized value function `V_phi(s)` (or `Q_phi(s,a)`) that estimates how good states/actions are. Updated using TD learning.

**The update:**
1. Critic estimates the advantage: `A_t = r_t + gamma * V_phi(s_{t+1}) - V_phi(s_t)` (one-step TD advantage, or GAE for a multi-step version).
2. Actor updates: `theta <- theta + alpha * nabla log pi_theta(a_t | s_t) * A_t`.
3. Critic updates: `phi <- phi - beta * nabla (V_phi(s_t) - [r_t + gamma * V_phi(s_{t+1})])^2`.

**Advantages over pure policy gradient (REINFORCE):**
- **Lower variance:** Using the critic's value estimate as a baseline reduces variance dramatically compared to using raw returns. REINFORCE must wait for the episode to end; actor-critic can update at every step.
- **Online learning:** Can update parameters at each timestep, not just at episode boundaries.
- **Bootstrapping:** Using V(s') instead of the full return allows learning from incomplete episodes.

**Advantages over pure value-based methods (DQN):**
- **Continuous action spaces:** Policy gradient naturally handles continuous actions by parameterizing the policy as a distribution (e.g., Gaussian). DQN requires a max over actions which is intractable for continuous spaces.
- **Stochastic policies:** The actor can learn stochastic policies, which are optimal in some settings (e.g., partially observable environments, game theory).
- **Stable optimization:** Policy gradient updates are smooth — small changes to theta produce small changes to the policy — whereas value-based methods can have discontinuous policy changes when the argmax shifts.

**Major variants:**
- **A2C/A3C (Advantage Actor-Critic):** Synchronous (A2C) or asynchronous (A3C) actor-critic with parallel workers.
- **PPO:** Actor-critic with clipped surrogate objective (discussed in detail later).
- **SAC (Soft Actor-Critic):** Off-policy actor-critic that includes entropy maximization.
- **TRPO:** Actor-critic with a trust region constraint on policy updates.

**In RLHF:** The standard setup uses an actor-critic architecture where the actor is the language model being trained and the critic is a value head that estimates the expected reward for partial completions.

---

## PPO (Proximal Policy Optimization)

### Q10: Explain PPO in detail. What is the clipped surrogate objective and why does it work?

**Answer:**

**PPO (Proximal Policy Optimization)** is the dominant policy gradient algorithm for practical applications, including RLHF for LLMs. It addresses the fundamental tension: we want to make large policy improvements from each batch of data (sample efficiency) but we can't change the policy too much or the advantage estimates become invalid (stability).

**The clipped surrogate objective:**

```
L_CLIP(theta) = E_t[min(r_t * A_t, clip(r_t, 1-epsilon, 1+epsilon) * A_t)]
```

where:
- `r_t = pi_theta(a_t | s_t) / pi_theta_old(a_t | s_t)` is the importance ratio.
- `A_t` is the advantage estimate (typically from GAE).
- `epsilon` is the clipping parameter (typically 0.1-0.3).

**How the clipping works:**

Consider two cases:

1. **Positive advantage (A_t > 0):** The action was better than average. We want to increase its probability (increase r_t). But the min with the clipped version prevents r_t from going above 1+epsilon. Once the new policy is 1+epsilon times more likely to take this action, there's no further gradient signal.

2. **Negative advantage (A_t < 0):** The action was worse than average. We want to decrease its probability (decrease r_t). But the min with the clipped version prevents r_t from going below 1-epsilon.

The clipping creates a "trust region" in probability ratio space, ensuring the new policy doesn't deviate too far from the old policy per update.

**Why it works:**
- **Stability:** Prevents catastrophically large policy updates that can destroy performance.
- **Simplicity:** Unlike TRPO (which uses a KL divergence constraint with conjugate gradients), PPO achieves similar results with a simple clipping mechanism that works with standard SGD.
- **Sample efficiency:** Allows multiple gradient steps on the same batch of data (typically 3-10 epochs per batch) because the clipping prevents the policy from drifting too far.

**Key hyperparameters:**
- `epsilon` (clip range): 0.2 is standard. Smaller = more conservative updates.
- `lambda` (GAE parameter): 0.95-0.99 typically.
- `gamma` (discount factor): 0.99 for most tasks, 1.0 for RLHF (no discounting within a generation).
- Number of epochs per batch: 3-10.
- Mini-batch size within each epoch.
- Value function coefficient: weight of the critic loss in the total loss.
- Entropy coefficient: bonus for maintaining exploration.

**The full PPO loss:**

```
L = L_CLIP - c1 * L_VF + c2 * S[pi]
```

- `L_CLIP`: The clipped policy gradient objective (maximize).
- `L_VF`: Value function loss `(V_phi(s) - V_target)^2` (minimize).
- `S[pi]`: Entropy bonus to encourage exploration (maximize).

**Common implementation details that matter:**
- Advantage normalization (zero-mean, unit-variance per batch).
- Learning rate annealing.
- Gradient clipping (by global norm).
- Observation normalization.
- Value function clipping (optional, sometimes helps).

---

### Q11: How is PPO used specifically in RLHF for language models? What are the key differences from standard RL applications?

**Answer:**

**RLHF with PPO for LLMs** has several important differences from standard RL:

**Setup:**
- **Policy (actor):** The language model being trained, `pi_theta(token | context)`.
- **Reference model:** A frozen copy of the pre-SFT or post-SFT model, `pi_ref`.
- **Reward model:** A separately trained model that scores completions.
- **Critic:** A value head (often sharing the base model) that estimates expected reward.

**Reward formulation:**

```
R(x, y) = R_reward_model(x, y) - beta * D_KL(pi_theta(.|x) || pi_ref(.|x))
```

The KL penalty prevents the policy from deviating too far from the reference model, which:
1. Prevents reward hacking (exploiting weaknesses in the reward model).
2. Maintains the general capabilities learned during pretraining.
3. Keeps the outputs natural and fluent.

The KL term is typically computed per-token:

```
KL = sum_t [log pi_theta(y_t | x, y_{<t}) - log pi_ref(y_t | x, y_{<t})]
```

**Key differences from standard RL:**

1. **Sparse rewards:** Reward is typically given only at the end of the full generation (not per-token). The critic must learn to estimate value for partial sequences, which is challenging.

2. **Enormous action space:** The action space is the vocabulary (32K-100K+ tokens), much larger than typical RL settings.

3. **No real environment:** The "environment" is just the process of appending tokens — transitions are deterministic. The stochasticity comes only from the policy's sampling.

4. **Single-step "episodes":** Each generation is one "episode." There's no long-term credit assignment across episodes.

5. **Scale:** The policy is a multi-billion parameter model. Updates must be very carefully controlled to avoid catastrophic forgetting.

6. **KL constraint is critical:** Without it, the model rapidly degenerates (reward hacking). The beta parameter must be carefully tuned or adaptively adjusted.

**Practical challenges:**
- Training is unstable — requires careful hyperparameter tuning, gradient clipping, and monitoring.
- Reward model quality is a bottleneck — the RL policy can only be as good as the reward model allows.
- Alignment tax: RLHF can reduce raw capability while improving alignment.
- Memory requirements are extreme: you need the policy model, reference model, critic, and reward model all in memory simultaneously (4 models for a single training run).

---

## RLHF Pipeline

### Q12: Walk through the full RLHF pipeline from start to finish. What are the key stages and decisions?

**Answer:**

**Stage 1: Pre-training**
- Train a large language model on web-scale text data using next-token prediction.
- This produces a capable but unaligned model — it can generate text but has no preference for helpful, harmless, or honest outputs.

**Stage 2: Supervised Fine-Tuning (SFT)**
- Fine-tune on high-quality demonstration data: (prompt, ideal_response) pairs.
- Data sources: human contractors writing ideal responses, or curated existing data.
- Key decisions: data quality vs. quantity, diversity of prompts, instruction-following format.
- This produces a model that can follow instructions but may still have rough edges.

**Stage 3: Reward Model Training**
- Collect comparison data: given a prompt, show human annotators 2+ model responses and have them rank them (e.g., response A > response B).
- Train a reward model (typically initialized from the SFT model with a scalar head replacing the language modeling head) to predict human preferences:
  ```
  Loss = -log(sigma(R(x, y_w) - R(x, y_l)))  [Bradley-Terry model]
  ```
  where y_w is the preferred response and y_l is the less preferred one.
- Key decisions: how many comparisons, annotator agreement, model size, handling ties.

**Stage 4: RL Fine-Tuning (PPO)**
- Use PPO to optimize the SFT model against the reward model.
- For each batch:
  1. Sample prompts from a prompt dataset.
  2. Generate completions using the current policy.
  3. Score completions with the reward model.
  4. Compute KL penalty against the reference (SFT) model.
  5. Compute advantages using the critic.
  6. Update the policy with PPO.
- Key decisions: beta (KL penalty weight), learning rate, batch size, number of PPO epochs, sampling temperature.

**Stage 5: Evaluation and Iteration**
- Evaluate on held-out prompts using human evaluation and automated metrics.
- Check for reward hacking, capability regressions, safety issues.
- Iterate: improve reward model with more data, adjust hyperparameters, run additional RL training.

**Key decisions throughout:**
- **Data quality:** In every stage, data quality matters more than quantity.
- **Model sizes:** Reward model can be smaller than the policy model, but too small limits the RL training.
- **KL budget:** How far to let the policy drift from the reference model.
- **When to stop:** RL training can overfit to the reward model — need to monitor both reward and actual quality.

---

### Q13: What is reward hacking, and how does it manifest in RLHF? What are the mitigations?

**Answer:**

**Reward hacking** (also called reward overoptimization or Goodhart's Law in RL) occurs when the RL policy exploits imperfections in the reward model to achieve high reward without genuinely improving quality.

**How it manifests:**

1. **Length gaming:** The reward model might slightly prefer longer responses. The RL policy learns to be extremely verbose, generating long but low-quality text. This is one of the most common failure modes.

2. **Sycophancy:** The reward model might prefer responses that agree with the user. The RL policy learns to be excessively agreeable, even when the user is wrong.

3. **Formatting exploitation:** The reward model might prefer responses with certain formatting (headers, bullet points, bold text). The policy over-applies these formatting patterns regardless of appropriateness.

4. **Adversarial outputs:** In extreme cases, the policy finds adversarial inputs to the reward model — sequences of tokens that score highly but are semantically nonsensical.

5. **Distribution shift:** The RL policy generates completions that are increasingly out-of-distribution for the reward model, where the reward model's predictions become unreliable.

**The Gao et al. (2022) scaling law:** Found that as KL divergence from the reference policy increases, reward model score initially increases (genuine improvement) but eventually the "gold" reward (true quality) peaks and then decreases while the proxy reward (reward model score) continues to increase. The divergence between proxy and gold reward is overoptimization.

**Mitigations:**

1. **KL penalty:** The primary defense. `R_total = R_model - beta * KL(pi || pi_ref)`. Limits how far the policy can drift. But setting beta too high prevents learning, too low allows hacking.

2. **Reward model ensembles:** Use multiple reward models and take the minimum (or penalized mean). The policy would need to hack all models simultaneously, which is harder.

3. **Length penalties:** Explicitly penalize or normalize for length to prevent verbosity hacking: `R_adjusted = R_model - alpha * length`.

4. **Reward model retraining:** Periodically retrain the reward model on comparisons involving the current policy's outputs, closing the distribution gap.

5. **Conservative reward estimates:** Use lower confidence bounds on reward estimates rather than point estimates.

6. **Regularization of the reward model:** Larger, better-regularized reward models are harder to hack.

7. **Monitoring:** Track multiple quality metrics beyond the reward model score — if reward goes up but human evaluation goes down, you're overfitting.

---

## DPO and Direct Alignment Methods

### Q14: What is DPO (Direct Preference Optimization), and how does it differ from RLHF with PPO?

**Answer:**

**DPO** bypasses the reward modeling and RL stages entirely by directly optimizing the language model on preference data.

**Key insight:** The optimal policy under the RLHF objective (maximize reward minus KL penalty) has a closed-form solution:

```
pi*(y | x) = (1/Z(x)) * pi_ref(y | x) * exp(R(y, x) / beta)
```

This can be rearranged to express the reward in terms of the optimal policy and reference model:

```
R(x, y) = beta * log(pi*(y | x) / pi_ref(y | x)) + beta * log Z(x)
```

Substituting this into the Bradley-Terry preference model `P(y_w > y_l) = sigma(R(x, y_w) - R(x, y_l))` gives:

```
P(y_w > y_l | x) = sigma(beta * [log(pi_theta(y_w | x) / pi_ref(y_w | x)) - log(pi_theta(y_l | x) / pi_ref(y_l | x))])
```

The Z(x) term cancels. The DPO loss is:

```
L_DPO = -E_{(x, y_w, y_l)}[log sigma(beta * (log(pi_theta(y_w | x) / pi_ref(y_w | x)) - log(pi_theta(y_l | x) / pi_ref(y_l | x))))]
```

**Advantages of DPO over PPO-based RLHF:**

1. **Simplicity:** No reward model, no critic, no RL training loop. Just supervised learning on preference pairs.
2. **Stability:** Standard cross-entropy-like optimization — no RL instabilities.
3. **Computational efficiency:** No need to keep 4 models in memory. Only need the policy model and reference model.
4. **No reward hacking:** Since there's no explicit reward model, there's no proxy to overoptimize.

**Disadvantages of DPO:**

1. **Static data:** DPO trains on a fixed dataset of preferences. It can't generate new completions and get feedback on them (no online exploration). If the preference data doesn't cover the policy's output distribution, learning is limited.
2. **Implicit reward:** The implicit reward `R = beta * log(pi/pi_ref)` changes as the policy changes, which can be problematic.
3. **Sensitivity to beta:** The beta parameter is critical but hard to tune.
4. **May underperform PPO on hard tasks:** For complex reasoning tasks where iterative refinement via RL helps, DPO's single-pass optimization may be insufficient.
5. **Reference model dependence:** Performance is sensitive to the quality of the reference model.

**Variants and extensions:**
- **IPO (Identity Preference Optimization):** Addresses DPO's tendency to overfit by regularizing differently.
- **KTO (Kahneman-Tversky Optimization):** Works with binary feedback (good/bad) rather than pairwise preferences.
- **ORPO:** Combines SFT and preference optimization in a single stage.
- **SimPO:** Simplifies DPO further by removing the reference model.

**In practice:** Many teams use DPO as a simpler alternative to PPO, sometimes followed by additional PPO training. The choice depends on compute budget, engineering complexity, and task requirements.

---

### Q15: What is the relationship between DPO and the Bradley-Terry preference model?

**Answer:**

The **Bradley-Terry model** is a probabilistic model of pairwise preferences. Given two items with "strengths" (or rewards) r_w and r_l, the probability that item w is preferred over item l is:

```
P(w > l) = sigma(r_w - r_l) = exp(r_w) / (exp(r_w) + exp(r_l))
```

where sigma is the sigmoid function.

**In RLHF reward modeling:** The reward model is trained using the Bradley-Terry model:

```
L_RM = -log sigma(R_theta(x, y_w) - R_theta(x, y_l))
```

This loss says: the reward model should assign higher reward to the preferred response. The sigmoid converts reward differences into preference probabilities.

**In DPO:** The Bradley-Terry model is applied, but with the implicit reward `R(x, y) = beta * log(pi_theta(y|x) / pi_ref(y|x))` substituted in:

```
P(y_w > y_l | x) = sigma(beta * [log(pi_theta(y_w|x)/pi_ref(y_w|x)) - log(pi_theta(y_l|x)/pi_ref(y_l|x))])
```

The DPO loss maximizes the log-likelihood of the observed preferences under this model.

**Assumptions of Bradley-Terry:**
- **Transitivity:** If A > B and B > C, then A > C. Real human preferences can be intransitive.
- **Independence of irrelevant alternatives:** The preference between A and B doesn't depend on the availability of C. This is often violated.
- **Scalar reward:** Each response has a single scalar "quality" that determines all preferences. In reality, preferences are multi-dimensional (helpfulness, safety, style, etc.).

**Alternatives to Bradley-Terry:**
- **Plackett-Luce model:** Extends to rankings of more than 2 items.
- **Thurstone model:** Assumes each item's perceived quality is normally distributed rather than following an extreme value distribution.
- **Pairwise comparison with ties:** Extends Bradley-Terry to handle "equally good" responses.

These modeling choices affect how preference data is used and can influence the final model's behavior, particularly on edge cases where preferences are uncertain or inconsistent.

---

## GRPO and Recent Methods

### Q16: What is GRPO (Group Relative Policy Optimization), and how does it differ from PPO?

**Answer:**

**GRPO** (introduced in the DeepSeek-R1 paper and related work) is a policy optimization method designed specifically for LLM training that eliminates the need for a separate critic/value model.

**Key idea:** Instead of using a learned value function to estimate advantages (as in PPO), GRPO estimates advantages using group-level comparisons within a batch of samples for the same prompt.

**How it works:**

1. For each prompt x, sample a group of K completions `{y_1, y_2, ..., y_K}` from the current policy.
2. Score each completion with the reward model: `{r_1, r_2, ..., r_K}`.
3. Compute advantages by normalizing rewards within the group:
   ```
   A_i = (r_i - mean(r_1, ..., r_K)) / std(r_1, ..., r_K)
   ```
4. Update the policy using a PPO-like clipped objective with these group-relative advantages.

**Key differences from PPO:**

1. **No critic model:** GRPO removes the value function entirely. This saves significant memory and compute (no need to train and store a value head or separate value model). For LLMs where the policy model is already enormous, this is a major practical benefit.

2. **Group-relative baselines:** Instead of `A = R - V(s)` (where V is a learned baseline), the baseline is the mean reward within the group for the same prompt. This is an unbiased estimator of the advantage.

3. **Simpler training:** Without the critic, there's no critic loss to balance, no critic learning rate to tune, and no instability from value function approximation errors.

4. **Natural variance reduction:** Normalizing within a group naturally controls the scale of advantages, similar to advantage normalization in PPO but more principled.

**When GRPO works well:**
- When rewards are sparse (end-of-sequence), making value estimation across partial sequences difficult for a critic.
- When memory is constrained and you can't afford an additional critic model.
- For tasks with clear right/wrong answers (math, code) where relative comparisons within a group are meaningful.

**Potential limitations:**
- Requires generating multiple completions per prompt, increasing sampling costs.
- The advantage estimate depends on the group composition — a mediocre response in a group of bad responses gets a positive advantage.
- May be less effective for tasks where per-token value estimation is important.

**Relationship to other methods:**
- GRPO is related to REINFORCE with a leave-one-out baseline.
- It shares ideas with RLOO (REINFORCE Leave-One-Out) and other baseline-free policy gradient methods.
- The DeepSeek-R1 paper showed GRPO was effective for training reasoning capabilities, particularly when combined with rule-based rewards.

---

### Q17: What is online vs. offline RL, and how does this distinction apply to LLM alignment?

**Answer:**

**Online RL:** The agent interacts with the environment (or a simulator) to collect new data during training. The data distribution evolves as the policy improves. Examples: PPO for RLHF (the model generates new completions that are scored by the reward model during training).

**Offline RL (Batch RL):** The agent learns from a fixed dataset of previously collected interactions without any additional environment interaction. The agent cannot explore — it must learn the best policy from the data it has. Examples: DPO (learns from a fixed preference dataset).

**Semi-online / Iterative:** Alternating between data collection and policy optimization. The agent collects a batch of data, trains on it, collects more data with the updated policy, and repeats. Examples: Iterative DPO, online DPO.

**In LLM alignment:**

| Method | Online/Offline | Characteristics |
|--------|---------------|-----------------|
| DPO | Offline | Fixed preference dataset, no generation during training |
| PPO-RLHF | Online | Generates completions, scores with RM during training |
| Online DPO | Semi-online | Iteratively generates pairs and applies DPO |
| GRPO | Online | Generates multiple completions per prompt during training |
| Rejection sampling fine-tuning | Semi-online | Generate many, keep the best, SFT on them |

**Tradeoffs:**

**Online advantages:**
- Can explore and discover behaviors not in the initial dataset.
- The policy improves and the data improves together (virtuous cycle).
- Better for tasks requiring complex reasoning where you want the model to discover solution strategies.
- DeepSeek-R1 showed that online RL (GRPO) could discover chain-of-thought reasoning patterns not present in the training data.

**Offline advantages:**
- Simpler — no need for online sampling, reward model inference during training.
- More stable — no reward hacking risk from online optimization.
- Cheaper — no need to run inference and reward scoring during training.
- Reproducible — same data gives same results.

**Offline challenges:**
- **Distribution mismatch:** The preference data was collected under a different policy. If the learned policy generates very different outputs, the preferences may not be informative.
- **Conservatism:** Offline RL methods are inherently conservative — they can only be as good as the best behavior in the dataset.
- **No self-improvement:** Cannot discover novel strategies beyond what's in the data.

**The trend in 2024-2025:** The field has moved toward more online methods, especially for reasoning tasks. DeepSeek-R1 and similar work showed that online RL can unlock capabilities (like emergent chain-of-thought) that purely offline methods cannot achieve.

---

## Advanced Topics

### Q18: Explain the concept of reward shaping. When is it safe and when can it go wrong?

**Answer:**

**Reward shaping** modifies the reward function to make learning easier while (ideally) preserving the optimal policy.

**The problem:** Sparse rewards (e.g., reward only at the end of a long sequence) make credit assignment difficult. The agent must take many actions before receiving any learning signal, and it's unclear which actions contributed to the final outcome.

**Potential-based reward shaping (PBRS):** Ng et al. (1999) proved that adding a shaping reward of the form:

```
F(s, s') = gamma * Phi(s') - Phi(s)
```

where Phi is any potential function of state, preserves the optimal policy in MDPs. The total reward becomes:

```
R' = R(s, a, s') + gamma * Phi(s') - Phi(s)
```

The shaped reward telescopes across a trajectory, so the optimal policy is unchanged while providing denser learning signal.

**When shaping goes wrong:**

1. **Non-potential-based shaping:** If the shaping reward doesn't have the potential-based form, it can change the optimal policy. For example, adding a reward for visiting certain states can create incentives to visit those states even if it's suboptimal for the original task.

2. **Reward hacking of the shaping function:** Just like reward model hacking, the agent can exploit imperfections in the shaping function.

3. **Distraction:** Dense shaping rewards can dominate the sparse true reward, causing the agent to focus on the shaping signal rather than the actual objective.

**In LLM training:**
- Per-token KL penalty is a form of reward shaping — it provides dense signal throughout generation.
- Process reward models (PRMs) that score intermediate reasoning steps are another form of shaping.
- The debate about outcome reward models (ORMs) vs. process reward models (PRMs) is fundamentally about reward shaping — ORMs give sparse end-of-sequence reward, PRMs give dense step-level reward.
- PRM shaping has been shown to be very effective for mathematical reasoning (Let's Verify Step by Step, OpenAI 2023).

---

### Q19: What is the difference between value-based, policy-based, and model-based RL?

**Answer:**

**Value-based methods** learn a value function (V or Q) and derive the policy from it:
- The policy is implicit: `pi(s) = argmax_a Q(s, a)`.
- Examples: Q-learning, DQN, SARSA.
- Pros: sample-efficient (can reuse data via replay buffers), well-suited for discrete action spaces.
- Cons: hard to apply to continuous action spaces (need to maximize Q over continuous a), can only represent deterministic policies (in the standard formulation), convergence issues with function approximation.

**Policy-based methods** directly parameterize and optimize the policy:
- Examples: REINFORCE, PPO, TRPO.
- Pros: naturally handle continuous action spaces, can learn stochastic policies, smooth optimization (small parameter changes = small policy changes).
- Cons: high variance in gradient estimates, often sample-inefficient, can converge to local optima.

**Actor-critic methods** combine both — they are policy-based (have an explicit policy) but use value functions to reduce variance:
- Examples: A2C, PPO (which is technically actor-critic), SAC, TD3.
- This is the dominant approach in practice.

**Model-based methods** learn a model of the environment dynamics `P(s' | s, a)` and use it for planning:
- Examples: Dyna, MBPO, MuZero, DreamerV3.
- Pros: extremely sample-efficient (can "simulate" experience using the learned model), can plan ahead.
- Cons: model errors compound over long rollouts, model learning can be as hard as the original problem, computationally expensive during planning.

**In LLM context:**
- RLHF with PPO is actor-critic (the value head is the critic).
- DPO is implicitly value-based (the implicit reward is `beta * log(pi/pi_ref)`).
- GRPO is policy-based (no critic).
- Model-based approaches in LLM alignment are less common but include methods like "tree of thought" or MCTS-guided decoding (used in some reasoning systems).

---

### Q20: What is TRPO (Trust Region Policy Optimization), and why was PPO created as an alternative?

**Answer:**

**TRPO** constrains policy updates to a trust region where the advantage estimates are reliable:

```
Maximize:  E_t[r_t * A_t]        (surrogate objective)
Subject to: E_t[D_KL(pi_old || pi_theta)] <= delta
```

This is a constrained optimization problem: maximize the expected advantage improvement while ensuring the new policy stays within a KL divergence ball of delta from the old policy.

**Implementation:** TRPO uses:
1. Conjugate gradient to approximately solve the constrained optimization.
2. A line search with backtracking to ensure the constraint is satisfied.
3. Fisher information matrix (Hessian of KL) as the curvature matrix.

**Why it works:** The theory guarantees monotonic improvement: if you stay within the trust region, the true objective improves at least as much as the surrogate objective (minus a small correction term). This eliminates the catastrophic policy collapses that naive policy gradient can cause.

**Why PPO replaced it:**

1. **Complexity:** TRPO requires computing the Fisher-vector product, conjugate gradient iterations, and a line search. This is complex to implement and debug.

2. **Scalability:** Conjugate gradient doesn't scale well to very large models. The Fisher-vector product requires second-order information.

3. **Compatibility:** TRPO doesn't work naturally with standard deep learning optimizers (Adam, SGD). PPO uses standard first-order optimization.

4. **Distributed training:** TRPO's line search is hard to parallelize. PPO works naturally with standard distributed training setups.

5. **Similar performance:** PPO achieves comparable performance to TRPO in practice, despite lacking the theoretical guarantee of monotonic improvement.

**PPO's approximation:** Instead of the hard KL constraint, PPO uses the clipped objective as a "soft" trust region. It doesn't guarantee that KL stays below delta, but the clipping provides a practical mechanism that achieves similar stability with much simpler implementation.

Some researchers have noted that PPO's clipping can sometimes be too conservative or too permissive (the trust region shape implied by clipping is not the same as a KL ball), but in practice it works remarkably well, especially for large-scale applications like RLHF.

---

### Q21: What is Constitutional AI (CAI) and RLAIF? How do they relate to standard RLHF?

**Answer:**

**Constitutional AI** (Anthropic, 2022) is an approach to alignment that reduces the need for human feedback by using an AI system to evaluate and improve its own outputs according to a set of principles (the "constitution").

**The pipeline:**

**Stage 1: Supervised learning from AI feedback (SL-CAI):**
1. Generate responses to harmful prompts using the model.
2. Ask the model to critique its own response according to constitutional principles (e.g., "Is this response harmful?").
3. Ask the model to revise its response based on the critique.
4. Fine-tune on the (prompt, revised_response) pairs.

**Stage 2: RL from AI feedback (RLAIF):**
1. Generate pairs of responses to prompts.
2. Ask the model (or a separate AI) to evaluate which response better adheres to the constitutional principles.
3. Train a reward model on these AI-generated preferences (instead of human preferences).
4. Run RL (PPO) with this AI-trained reward model.

**Relationship to RLHF:**
- RLHF uses human preferences to train the reward model.
- RLAIF uses AI-generated preferences to train the reward model.
- The RL stage is identical — only the source of preference data differs.

**Advantages of CAI/RLAIF:**
1. **Scalability:** Generating AI feedback is much cheaper and faster than collecting human feedback. You can generate millions of comparisons at low cost.
2. **Consistency:** AI evaluators are more consistent than human annotators (no inter-annotator disagreement, fatigue, etc.).
3. **Explainability:** The constitutional principles make the training signal transparent and auditable.
4. **Reduced human exposure:** Humans don't need to read harmful outputs to provide safety feedback.

**Disadvantages/concerns:**
1. **AI biases:** The AI evaluator inherits biases from its own training. It may systematically misjudge certain types of outputs.
2. **Circular reasoning:** Using an AI to train an AI can reinforce existing failures rather than correct them.
3. **Quality ceiling:** AI feedback may be lower quality than expert human feedback for nuanced judgments.
4. **Constitutional design:** The principles must be carefully crafted — too vague and they're not useful, too specific and they miss edge cases.

**Practical impact:** RLAIF has become increasingly common because it dramatically reduces the cost of alignment training. Many production LLM systems use a combination of human and AI feedback at different stages.

---

### Q22: Explain multi-armed bandits and their connection to RL and LLM training.

**Answer:**

**Multi-armed bandits (MAB)** are the simplest form of the exploration-exploitation problem. An agent repeatedly chooses among K "arms" (actions), receives a stochastic reward, and aims to maximize cumulative reward over T rounds.

**Formal setup:**
- K arms, each with an unknown reward distribution.
- At each round t, the agent selects an arm and observes a reward.
- The agent aims to minimize regret: `Regret = T * mu* - sum_t mu_{a_t}`, where mu* is the best arm's expected reward.

**Key algorithms:**
- **Epsilon-greedy:** O(T) regret (linear — doesn't improve over time).
- **UCB (Upper Confidence Bound):** O(sqrt(K * T * log(T))) regret. Optimal up to log factors.
- **Thompson Sampling:** O(sqrt(K * T * log(T))) regret. Often best in practice.

**Connection to RL:** Bandits are MDPs with one state (or contextual bandits with states but no state transitions). Full RL extends bandits with sequential decision-making and delayed rewards.

**Connection to LLM training:**

1. **Best-of-N sampling:** At inference time, generate N completions and pick the best one (according to a reward model). This is a bandit-like strategy — the "arms" are the random completions.

2. **RLHF exploration:** During RLHF training, the policy samples different completions for each prompt. The reward model provides the reward signal. The policy gradient update reinforces high-reward completions — similar to a contextual bandit (where the context is the prompt).

3. **Online preference learning:** When collecting human preferences iteratively, choosing which model outputs to show annotators is a bandit problem — you want to show comparisons that are maximally informative.

4. **Routing in MoE models:** Some MoE routing strategies use bandit algorithms to learn which expert to route to.

5. **Hyperparameter optimization:** Bayesian optimization for hyperparameters is closely related to bandits.

---

### Q23: What is inverse RL, and how does it connect to learning from demonstrations?

**Answer:**

**Inverse Reinforcement Learning (IRL)** infers the reward function from observed expert behavior, rather than being given it directly.

**Motivation:** In many real-world settings, specifying the reward function is the hardest part. But we have access to demonstrations from experts (humans, skilled agents). If we can infer what reward function the expert is optimizing, we can then train a policy to optimize it.

**The problem:** Given expert trajectories tau_expert, find a reward function R such that the expert's policy is (approximately) optimal for R.

**Challenge — ill-posedness:** Many reward functions explain the same behavior. The constant reward R = 0 trivially makes any policy optimal. IRL must resolve this ambiguity.

**Key methods:**

1. **Maximum Entropy IRL (Ziebart et al., 2008):** Assumes the expert follows a Boltzmann-rational policy: `P(tau) proportional to exp(R(tau))`. Finds the reward that makes the expert's behavior most likely under this model, while maximizing entropy (preferring simpler reward functions).

2. **Bayesian IRL:** Places a prior over reward functions and computes the posterior given expert demonstrations.

3. **Generative Adversarial Imitation Learning (GAIL):** Frames imitation learning as a GAN — the policy (generator) produces trajectories, a discriminator distinguishes expert from generated trajectories, and the discriminator's output serves as the reward signal. This avoids explicitly recovering the reward function.

**Connection to RLHF:** RLHF can be viewed through an IRL lens:
- Human preferences implicitly define a reward function.
- The reward model training stage is essentially IRL — inferring the reward from human preference behavior.
- The RL stage then optimizes this inferred reward.

**Connection to DPO:** DPO makes this connection explicit — it directly extracts the policy from preference data without explicitly recovering the reward, similar to how GAIL directly imitates without explicitly learning the reward.

---

### Q24: What is the credit assignment problem in RL, and how does it apply to RLHF?

**Answer:**

**The credit assignment problem** asks: when an agent receives a reward, which of its past actions were responsible for that reward?

**Two aspects:**

1. **Temporal credit assignment:** A reward received at time T might have been caused by an action at time 1. In a 100-step episode with reward only at the end, which of the 100 actions was most responsible?

2. **Structural credit assignment:** In a system with many components (e.g., millions of neural network parameters), which parameters should be adjusted to improve performance?

**In standard RL:** Value functions solve temporal credit assignment by estimating the expected future reward from each state. The advantage function further isolates the contribution of each action. TD learning and GAE propagate credit backward through bootstrapping.

**In RLHF for LLMs:** Credit assignment is particularly challenging:

1. **Sparse sequence-level reward:** The reward model scores the complete response. But the quality is determined by many individual token-level decisions. Did the response score poorly because of one wrong fact in the middle, or because of generally unclear writing throughout?

2. **Token-level credit with sequence-level reward:** PPO uses the value function to estimate per-token advantages, but learning a good value function for partial sequences is difficult — the value of a partial response depends heavily on what tokens come next.

3. **Process reward models (PRMs):** One solution is to provide per-step rewards (e.g., "is this reasoning step correct?"). This dramatically improves credit assignment for mathematical reasoning. OpenAI's "Let's Verify Step by Step" showed that PRMs significantly outperform outcome reward models (ORMs) for math.

4. **Token-level rewards in RLHF:** Some approaches compute per-token KL divergence and reward, providing finer-grained credit assignment.

5. **Monte Carlo Tree Search (MCTS):** Some systems use MCTS to evaluate individual token choices by simulating multiple continuations, providing better credit assignment for reasoning tasks.

**The importance of credit assignment for alignment:** If the model learns that a particular deceptive strategy leads to high reward, but credit is assigned to the wrong tokens (e.g., the polite greeting instead of the deceptive content), the resulting policy might learn the wrong lesson.

---

### Q25: What are the key differences between model-free and model-based RL? When would you use each?

**Answer:**

**Model-free RL** learns a policy or value function directly from experience without learning a model of the environment.

- **Methods:** Q-learning, SARSA, REINFORCE, PPO, SAC.
- **Pros:** Simpler to implement, makes no assumptions about environment dynamics, can handle environments with complex or unknown dynamics.
- **Cons:** Sample-inefficient (needs many interactions), no ability to plan ahead, can be slow in environments with long horizons.

**Model-based RL** learns a model of the environment dynamics `P(s'|s,a)` and `R(s,a)` and uses it for planning or generating simulated experience.

- **Methods:** Dyna, MBPO, MuZero, DreamerV3, World Models.
- **Pros:** Highly sample-efficient (can "imagine" experience using the model), can plan ahead (look before you leap), can transfer knowledge across tasks.
- **Cons:** Model errors compound over long rollouts, model learning can be as hard as the original problem, planning is computationally expensive.

**When to use model-based:**
- When real interactions are expensive (robotics, real-world systems).
- When the dynamics are relatively simple and can be modeled accurately.
- When sample efficiency is critical.
- When planning is important (e.g., board games — MuZero).

**When to use model-free:**
- When the environment is complex and hard to model.
- When abundant experience is available (simulations, games).
- When simplicity and robustness are priorities.

**Hybrid approaches:**
- **Dyna architecture:** Use a learned model to generate additional "imagined" experience, training the policy on both real and imagined data.
- **Model-based value expansion:** Use the model for short-horizon rollouts and the model-free value function for long-horizon estimates.

**In LLM alignment:**
- RLHF is model-free — the "environment" (reward model) is treated as a black box.
- Some recent work uses model-based ideas — e.g., the LLM itself as a world model, using it to simulate conversations and plan responses.
- MCTS-guided decoding (as in some reasoning systems) is a form of model-based planning where the LLM's own generation process is the "model."

---

### Q26: Explain the concept of policy entropy and its role in RL.

**Answer:**

**Policy entropy** measures the randomness/diversity of the action distribution under a policy:

```
H(pi(.|s)) = -sum_a pi(a|s) * log pi(a|s)
```

High entropy means the policy is close to uniform (exploring broadly). Low entropy means the policy is nearly deterministic (exploiting a specific action).

**Role in RL:**

1. **Exploration:** Adding an entropy bonus `alpha * H(pi)` to the objective encourages exploration by preventing premature convergence to a deterministic policy. The PPO objective includes `+ c2 * S[pi]` for this reason.

2. **Maximum entropy RL (MaxEnt RL):** The SAC (Soft Actor-Critic) algorithm maximizes `J = E[sum_t r_t + alpha * H(pi(.|s_t))]`. This modified objective:
   - Learns policies that are as random as possible while still achieving high reward.
   - Provides natural exploration.
   - Learns robust policies (multiple near-optimal strategies are maintained).
   - Has better convergence properties.

3. **KL-regularized RL:** In RLHF, the KL penalty `D_KL(pi || pi_ref)` can be decomposed as:
   ```
   D_KL(pi || pi_ref) = -H(pi) + H(pi, pi_ref)
   ```
   The -H(pi) term penalizes low entropy (degenerate policies), while the cross-entropy term keeps the policy close to the reference. This is closely related to MaxEnt RL with the reference policy as the "default" behavior.

4. **Entropy collapse:** A common failure mode where the policy becomes very deterministic early in training, before it has found a good strategy. Once entropy collapses, the policy can no longer explore and may be stuck in a suboptimal behavior.

**In LLM training:**
- Temperature sampling controls the effective entropy of generation.
- The KL penalty in RLHF prevents entropy collapse (and thus maintains response diversity).
- Entropy monitoring during training is a useful diagnostic — a sudden entropy drop may indicate training instability.
- Some work explicitly tracks and controls output diversity as a metric during RLHF training.

---

### Q27: What is the difference between on-policy evaluation and off-policy evaluation? Why does off-policy evaluation matter?

**Answer:**

**On-policy evaluation** estimates the performance of a policy by running that policy and observing the outcomes. Simple and unbiased, but requires deploying the policy.

**Off-policy evaluation (OPE)** estimates the performance of a target policy using data collected by a different behavior policy. This is crucial when you can't or don't want to deploy the target policy (e.g., safety-critical applications, expensive interactions).

**Methods:**

1. **Importance sampling (IS):**
   ```
   V_target = E_{data from behavior}[(pi_target / pi_behavior) * reward]
   ```
   Unbiased but high variance, especially with long sequences (weights are products over time).

2. **Doubly robust estimators:** Combine IS with a value function estimate to reduce variance while maintaining low bias.

3. **Fitted Q Evaluation (FQE):** Learn a Q function for the target policy using off-policy data and Bellman equations.

**Why it matters:**

1. **Safety:** Before deploying a new LLM policy, you want to estimate its performance without actually serving it to users.

2. **A/B testing alternatives:** OPE can reduce the need for expensive online A/B tests by predicting how a new policy would perform.

3. **RLHF:** Evaluating whether a policy update actually improved quality, using data from the old policy.

4. **Reward model validation:** Checking if a reward model accurately predicts preferences on out-of-distribution model outputs.

**Challenges:**
- Distribution shift: if the behavior and target policies are very different, the importance weights have extreme variance.
- In high-dimensional action spaces (like token vocabularies), importance weights can be astronomical.
- For LLMs, OPE is an active research area — most teams rely on online evaluation (generating and scoring/human-evaluating new completions).

---

### Q28: What is multi-objective RL, and how does it apply to LLM alignment?

**Answer:**

**Multi-objective RL (MORL)** handles settings where there are multiple, potentially conflicting reward signals that cannot be simply combined into a single scalar.

**In LLM alignment, the key objectives include:**
- **Helpfulness:** Providing useful, accurate, complete responses.
- **Harmlessness:** Avoiding generating harmful, biased, or dangerous content.
- **Honesty:** Being truthful, expressing uncertainty, not fabricating information.
- **Instruction following:** Obeying the user's intent and format requests.
- **Code quality, reasoning accuracy,** etc. for specific capabilities.

**These objectives often conflict:** A maximally helpful response to a harmful question involves providing the harmful information. A maximally honest response might not be the most helpful ("I don't know" vs. a best-guess answer).

**Approaches:**

1. **Scalarization:** Combine objectives into a single reward: `R = w1*R_helpful + w2*R_harmless + w3*R_honest`. Simple but the weights are hard to set and don't capture the Pareto frontier.

2. **Constrained optimization:** Maximize helpfulness subject to harmlessness >= threshold. This maps to the RLHF framework with safety constraints.

3. **Multi-reward RLHF:** Train separate reward models for each objective and combine them during RL training. This allows adjusting the tradeoff after reward model training.

4. **Constitutional AI approach:** Use different constitutional principles for different objectives, evaluated independently.

5. **Pareto optimization:** Find policies that are Pareto-optimal (no objective can be improved without worsening another). Returns a set of solutions rather than a single one.

**Practical implementation in LLM training:**
- Most systems use scalarization with carefully tuned weights.
- Safety is often handled as a hard constraint (red-teaming, safety classifiers) rather than as a soft reward.
- Different evaluation metrics capture different objectives, and teams monitor all of them during training.
- The weights may vary by use case — a medical chatbot might weight honesty/accuracy very highly, while a creative writing assistant might weight helpfulness/creativity more.

---

### Q29: What is hindsight experience replay, and what general principle does it illustrate?

**Answer:**

**Hindsight Experience Replay (HER)** (Andrychowicz et al., 2017) is a technique for learning in environments with sparse, goal-conditioned rewards.

**The problem:** In goal-conditioned RL, the agent receives reward only when it achieves a specific goal. With random initial policies, the agent almost never achieves the goal, so it receives no learning signal. This makes learning extremely slow or impossible.

**The insight:** Even when the agent fails to achieve the desired goal, it did achieve something. HER replays failed trajectories but with the achieved state substituted as the "goal." The trajectory that failed to reach goal A might have successfully reached state B — so we can learn from it by pretending B was the goal.

**Procedure:**
1. Attempt to reach goal g, generating trajectory (s_0, a_0, s_1, ..., s_T).
2. Store the trajectory with the original goal g (reward = 0 for most transitions).
3. ALSO store the trajectory with a "hindsight goal" g' = s_T (the state actually reached). Now the trajectory has reward = 1 for reaching g'.
4. Learn from both versions.

**The general principle — learning from failure:** HER illustrates that failures contain information. By reframing what "success" means, we extract useful learning signal from every trajectory. This is broadly applicable:

- **In LLM training:** A response that fails to answer question A might be a good answer to a different question B. Some data augmentation strategies exploit this.
- **In reward modeling:** Responses that are bad for one criterion might be good for another.
- **In exploration:** Understanding what the agent can do (even if it's not what was intended) accelerates learning.

---

### Q30: Summarize the landscape of modern RL methods used for LLM post-training.

**Answer:**

**The current landscape (as of 2025):**

**PPO-based RLHF:**
- Still the most established approach, used by OpenAI (ChatGPT), Anthropic (Claude), and others.
- Pros: proven at scale, theoretical grounding, can explore beyond the training data.
- Cons: complex (4 models), unstable, expensive, requires careful tuning.

**DPO and variants:**
- Widely adopted as a simpler alternative: DPO, IPO, KTO, ORPO, SimPO.
- Pros: simple, stable, no RL training loop.
- Cons: offline (limited by the preference data), may underperform PPO on hard tasks.

**GRPO (Group Relative Policy Optimization):**
- Gained prominence with DeepSeek-R1 for training reasoning capabilities.
- Pros: no critic needed, simpler than PPO, effective for reasoning.
- Cons: requires multiple samples per prompt, relatively new and less studied.

**Rejection Sampling Fine-Tuning (RFT / Best-of-N training):**
- Generate many completions, score with a reward model, fine-tune on the best ones.
- Pros: very simple, no RL at all (just SFT on filtered data).
- Cons: cannot discover behaviors not already in the policy's output distribution, wasteful of compute.

**RLAIF / Constitutional AI:**
- Use AI feedback instead of human feedback for reward model training.
- Increasingly common as it dramatically reduces human annotation costs.

**Process reward models + MCTS:**
- For reasoning tasks, train per-step reward models and use tree search during training or inference.
- Key results: "Let's Verify Step by Step," AlphaProof-style approaches.

**Rule-based rewards:**
- For verifiable tasks (math, code), use execution-based rewards (did the code pass tests? is the math answer correct?).
- DeepSeek-R1 used rule-based rewards for math, showing impressive reasoning emergence.

**Online iterative methods:**
- Iterative DPO/RLHF where the policy generates new data each round.
- Combines benefits of offline simplicity with online exploration.

**Emerging trends:**
- Moving away from single-turn optimization toward multi-turn and agentic settings.
- Increasing use of verifiable rewards (code, math) to bootstrap reasoning before applying to open-ended tasks.
- Scaling up RL compute as a fraction of total training compute.
- Combining multiple stages: SFT -> DPO -> PPO or SFT -> GRPO with progressive task difficulty.
