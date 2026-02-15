"""
Exercise 12: Tabular RL from Sutton & Barto
============================================

Implement core tabular RL algorithms from the first few chapters of
Reinforcement Learning: An Introduction (Sutton & Barto, 2nd ed).

Covers:
- Ch 2: k-armed bandits (epsilon-greedy, incremental updates, UCB)
- Ch 3: MDPs / Bellman equations
- Ch 4: Dynamic programming (policy evaluation, value iteration, policy improvement)
- Ch 5: Monte Carlo methods (first-visit MC prediction, MC control with exploring starts)
- Ch 6: TD learning (TD(0) prediction, SARSA, Q-learning)
- Ch 7: n-step bootstrapping (n-step TD prediction)
- Ch 8: Planning and learning (Dyna-Q)

All environments use finite state/action spaces represented as numpy arrays.
Do NOT use any RL libraries. Build everything from numpy operations.

Dependencies: numpy
"""

import numpy as np


def epsilon_greedy_action(
    q_values: np.ndarray,
    epsilon: float,
    rng: np.random.Generator,
) -> int:
    """Select an action using the epsilon-greedy strategy.

    With probability epsilon, pick a random action (explore).
    With probability 1-epsilon, pick the action with the highest estimated
    value (exploit). Break ties randomly among the maximizers.

    This is the simplest exploration strategy for the k-armed bandit and
    the foundation of many tabular methods.

    Args:
        q_values: Array of shape (k,) — current estimated value for each action.
        epsilon: Exploration probability in [0, 1].
        rng: numpy random Generator for reproducibility.

    Returns:
        Integer action index in [0, k).
    """
    raise NotImplementedError()


def incremental_update(
    old_estimate: float,
    target: float,
    step_size: float,
) -> float:
    """Apply the incremental update rule.

    This is the general form used throughout the book:
        NewEstimate = OldEstimate + StepSize * (Target - OldEstimate)

    For sample-average (bandit ch 2): step_size = 1/n
    For constant step-size (non-stationary): step_size = alpha
    For TD(0) (ch 6): Target = R + gamma * V(S'), step_size = alpha

    Args:
        old_estimate: Current value estimate.
        target: Observed target (e.g., reward, TD target).
        step_size: Learning rate / step size.

    Returns:
        Updated estimate (float).
    """
    raise NotImplementedError()


def ucb_action(
    q_values: np.ndarray,
    action_counts: np.ndarray,
    t: int,
    c: float = 2.0,
) -> int:
    """Select an action using Upper Confidence Bound (UCB).

    UCB balances exploration and exploitation by adding a bonus for
    uncertainty. Actions that have been tried fewer times get a larger bonus:

        A_t = argmax_a [ Q_t(a) + c * sqrt(ln(t) / N_t(a)) ]

    Actions with N_t(a) = 0 should be selected first (infinite bonus).
    Break ties randomly.

    Args:
        q_values: Array of shape (k,) — current value estimates.
        action_counts: Array of shape (k,) — number of times each action was taken.
        t: Current timestep (>=1).
        c: Exploration parameter controlling the confidence level.

    Returns:
        Integer action index in [0, k).
    """
    raise NotImplementedError()


def policy_evaluation(
    transition_probs: np.ndarray,
    rewards: np.ndarray,
    policy: np.ndarray,
    gamma: float = 1.0,
    theta: float = 1e-6,
) -> np.ndarray:
    """Iterative policy evaluation (prediction problem).

    Given a policy pi, compute the state-value function V^pi by repeatedly
    applying the Bellman expectation backup until convergence:

        V(s) = sum_a pi(a|s) * sum_{s'} P(s'|s,a) * [R(s,a,s') + gamma * V(s')]

    Sweep over all states, updating in-place, until the maximum change
    across all states is less than theta.

    Args:
        transition_probs: Array of shape (S, A, S) — P(s'|s,a).
        rewards: Array of shape (S, A, S) — R(s,a,s').
        policy: Array of shape (S, A) — pi(a|s), probability of taking
                action a in state s. Each row sums to 1.
        gamma: Discount factor in [0, 1].
        theta: Convergence threshold.

    Returns:
        Array of shape (S,) — the state-value function V^pi.
    """
    raise NotImplementedError()


def value_iteration(
    transition_probs: np.ndarray,
    rewards: np.ndarray,
    gamma: float = 1.0,
    theta: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Value iteration (combined policy improvement + evaluation).

    Repeatedly apply the Bellman optimality backup:

        V(s) = max_a sum_{s'} P(s'|s,a) * [R(s,a,s') + gamma * V(s')]

    until convergence, then extract the greedy policy.

    Args:
        transition_probs: Array of shape (S, A, S) — P(s'|s,a).
        rewards: Array of shape (S, A, S) — R(s,a,s').
        gamma: Discount factor in [0, 1].
        theta: Convergence threshold.

    Returns:
        Tuple of:
            values: Array of shape (S,) — the optimal value function V*.
            policy: Array of shape (S,) — the optimal policy (action index per state).
    """
    raise NotImplementedError()


def policy_improvement(
    values: np.ndarray,
    transition_probs: np.ndarray,
    rewards: np.ndarray,
    gamma: float = 1.0,
) -> np.ndarray:
    """Extract the greedy policy from a value function.

    For each state, pick the action that maximizes the expected return:

        pi(s) = argmax_a sum_{s'} P(s'|s,a) * [R(s,a,s') + gamma * V(s')]

    This is the "policy improvement" step in policy iteration.

    Args:
        values: Array of shape (S,) — state-value function.
        transition_probs: Array of shape (S, A, S) — P(s'|s,a).
        rewards: Array of shape (S, A, S) — R(s,a,s').
        gamma: Discount factor in [0, 1].

    Returns:
        Array of shape (S,) — greedy action for each state (int).
    """
    raise NotImplementedError()


# ============================================================================
# Ch 5: Monte Carlo Methods
# ============================================================================


def first_visit_mc_prediction(
    episodes: list[list[tuple[int, int, float]]],
    num_states: int,
    gamma: float = 1.0,
) -> np.ndarray:
    """First-visit Monte Carlo prediction for estimating V^pi.

    Given a list of completed episodes (generated by some policy pi),
    estimate the state-value function by averaging the returns observed
    the first time each state is visited in each episode.

    Each episode is a list of (state, action, reward) tuples.
    The return from timestep t is: G_t = R_t + gamma*R_{t+1} + gamma^2*R_{t+2} + ...

    Algorithm:
        For each episode:
            Compute G for each timestep (working backwards)
            For each state's FIRST visit in that episode:
                Append G to returns(s)
        V(s) = average(returns(s))

    Args:
        episodes: List of episodes. Each episode is a list of (state, action, reward)
                  tuples in chronological order.
        num_states: Total number of states in the MDP.
        gamma: Discount factor.

    Returns:
        Array of shape (num_states,) — estimated state values.
        States never visited should have value 0.
    """
    raise NotImplementedError()


def mc_control_epsilon_greedy(
    episodes: list[list[tuple[int, int, float]]],
    num_states: int,
    num_actions: int,
    gamma: float = 1.0,
    epsilon: float = 0.1,
) -> tuple[np.ndarray, np.ndarray]:
    """On-policy first-visit MC control with epsilon-greedy policy.

    Estimate the optimal action-value function Q(s,a) using first-visit
    Monte Carlo, then extract the epsilon-greedy policy.

    For each episode:
        Compute returns for each (state, action) pair at first visit
        Update Q(s,a) as running average of observed returns

    After processing all episodes, extract the greedy policy:
        pi(s) = argmax_a Q(s,a)

    Args:
        episodes: List of episodes. Each episode is a list of (state, action, reward).
        num_states: Total number of states.
        num_actions: Total number of actions.
        gamma: Discount factor.
        epsilon: Exploration rate (not used in the Q update, but the input
                 episodes were generated with this epsilon).

    Returns:
        Tuple of:
            q_values: Array of shape (num_states, num_actions) — action-value estimates.
            policy: Array of shape (num_states,) — greedy action per state.
    """
    raise NotImplementedError()


# ============================================================================
# Ch 6: Temporal-Difference Learning
# ============================================================================


def td_zero_prediction(
    episodes: list[list[tuple[int, int, float, int]]],
    num_states: int,
    alpha: float = 0.1,
    gamma: float = 1.0,
) -> np.ndarray:
    """TD(0) prediction for estimating V^pi.

    Update the value function after each step using the TD(0) rule:
        V(S) <- V(S) + alpha * [R + gamma * V(S') - V(S)]

    Process episodes in order. Within each episode, process transitions
    in order and update V after each step.

    Each transition in an episode is (state, action, reward, next_state).
    The last transition's next_state may be a terminal state.

    Args:
        episodes: List of episodes. Each episode is a list of
                  (state, action, reward, next_state) tuples.
        num_states: Total number of states. Terminal states should have V=0.
        alpha: Learning rate / step size.
        gamma: Discount factor.

    Returns:
        Array of shape (num_states,) — estimated state values.
    """
    raise NotImplementedError()


def sarsa(
    episodes: list[list[tuple[int, int, float, int, int]]],
    num_states: int,
    num_actions: int,
    alpha: float = 0.1,
    gamma: float = 1.0,
) -> np.ndarray:
    """SARSA: on-policy TD control.

    Update Q after each step using the SARSA update:
        Q(S,A) <- Q(S,A) + alpha * [R + gamma * Q(S',A') - Q(S,A)]

    Each transition is (state, action, reward, next_state, next_action).
    For the terminal transition, next_action can be ignored and Q(terminal, .) = 0.

    Args:
        episodes: List of episodes. Each episode is a list of
                  (state, action, reward, next_state, next_action) tuples.
        num_states: Total number of states.
        num_actions: Total number of actions.
        alpha: Learning rate.
        gamma: Discount factor.

    Returns:
        Array of shape (num_states, num_actions) — Q-value estimates.
    """
    raise NotImplementedError()


def q_learning(
    episodes: list[list[tuple[int, int, float, int]]],
    num_states: int,
    num_actions: int,
    alpha: float = 0.1,
    gamma: float = 1.0,
) -> np.ndarray:
    """Q-learning: off-policy TD control.

    Update Q after each step using the Q-learning update:
        Q(S,A) <- Q(S,A) + alpha * [R + gamma * max_a Q(S',a) - Q(S,A)]

    The key difference from SARSA: we use max over next actions (greedy),
    not the action actually taken. This makes Q-learning off-policy.

    Each transition is (state, action, reward, next_state).
    For terminal transitions, max_a Q(terminal, a) = 0.

    Args:
        episodes: List of episodes. Each episode is a list of
                  (state, action, reward, next_state) tuples.
        num_states: Total number of states.
        num_actions: Total number of actions.
        alpha: Learning rate.
        gamma: Discount factor.

    Returns:
        Array of shape (num_states, num_actions) — Q-value estimates.
    """
    raise NotImplementedError()


# ============================================================================
# Ch 7: n-step Bootstrapping
# ============================================================================


def n_step_td_prediction(
    episodes: list[list[tuple[int, int, float, int]]],
    num_states: int,
    n: int = 3,
    alpha: float = 0.1,
    gamma: float = 1.0,
) -> np.ndarray:
    """n-step TD prediction for estimating V^pi.

    Instead of bootstrapping after 1 step (TD(0)), wait n steps:
        G_{t:t+n} = R_t + gamma*R_{t+1} + ... + gamma^{n-1}*R_{t+n-1} + gamma^n * V(S_{t+n})

    Then update:
        V(S_t) <- V(S_t) + alpha * [G_{t:t+n} - V(S_t)]

    For steps near the end of an episode where fewer than n steps remain,
    use the actual returns (no bootstrapping needed if episode ends).

    Args:
        episodes: List of episodes. Each episode is a list of
                  (state, action, reward, next_state) tuples.
        num_states: Total number of states.
        n: Number of steps to look ahead.
        alpha: Learning rate.
        gamma: Discount factor.

    Returns:
        Array of shape (num_states,) — estimated state values.
    """
    raise NotImplementedError()


# ============================================================================
# Ch 8: Planning and Learning with Tabular Methods
# ============================================================================


def dyna_q(
    env_step,
    num_states: int,
    num_actions: int,
    num_episodes: int = 50,
    planning_steps: int = 5,
    alpha: float = 0.1,
    gamma: float = 0.95,
    epsilon: float = 0.1,
    rng: np.random.Generator = None,
) -> np.ndarray:
    """Dyna-Q: integrating learning and planning.

    Dyna-Q augments Q-learning with a learned model. After each real step:
    1. Do the normal Q-learning update (direct RL)
    2. Record the transition in a model: model[s,a] = (r, s')
    3. Do `planning_steps` Q-learning updates on randomly sampled
       previously-seen (s,a) pairs using the model

    This dramatically speeds up learning by replaying experience.

    The env_step function has the signature:
        next_state, reward, done = env_step(state, action)

    Each episode starts at state 0 and runs until done=True.

    Args:
        env_step: Callable(state, action) -> (next_state, reward, done).
        num_states: Total number of states.
        num_actions: Total number of actions.
        num_episodes: Number of episodes to train.
        planning_steps: Number of model-based updates per real step.
        alpha: Learning rate.
        gamma: Discount factor.
        epsilon: Exploration rate for epsilon-greedy.
        rng: numpy random Generator.

    Returns:
        Array of shape (num_states, num_actions) — learned Q-values.
    """
    raise NotImplementedError()
