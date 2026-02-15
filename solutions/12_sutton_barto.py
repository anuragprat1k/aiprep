"""
Solution 12: Tabular RL from Sutton & Barto
"""

import numpy as np


def epsilon_greedy_action(
    q_values: np.ndarray,
    epsilon: float,
    rng: np.random.Generator,
) -> int:
    """Select an action using epsilon-greedy."""
    if rng.random() < epsilon:
        return rng.integers(len(q_values))
    else:
        # Break ties randomly among maximizers
        max_val = q_values.max()
        max_actions = np.where(q_values == max_val)[0]
        return rng.choice(max_actions)


def incremental_update(
    old_estimate: float,
    target: float,
    step_size: float,
) -> float:
    """Apply the incremental update rule."""
    return old_estimate + step_size * (target - old_estimate)


def ucb_action(
    q_values: np.ndarray,
    action_counts: np.ndarray,
    t: int,
    c: float = 2.0,
) -> int:
    """Select an action using Upper Confidence Bound."""
    # Actions never taken get infinite bonus -> select them first
    untried = np.where(action_counts == 0)[0]
    if len(untried) > 0:
        return untried[0]

    ucb_values = q_values + c * np.sqrt(np.log(t) / action_counts)
    return int(np.argmax(ucb_values))


def policy_evaluation(
    transition_probs: np.ndarray,
    rewards: np.ndarray,
    policy: np.ndarray,
    gamma: float = 1.0,
    theta: float = 1e-6,
) -> np.ndarray:
    """Iterative policy evaluation."""
    num_states = transition_probs.shape[0]
    values = np.zeros(num_states)

    while True:
        delta = 0.0
        for s in range(num_states):
            old_val = values[s]
            new_val = 0.0
            for a in range(transition_probs.shape[1]):
                for s_next in range(num_states):
                    new_val += (
                        policy[s, a]
                        * transition_probs[s, a, s_next]
                        * (rewards[s, a, s_next] + gamma * values[s_next])
                    )
            values[s] = new_val
            delta = max(delta, abs(old_val - new_val))
        if delta < theta:
            break

    return values


def value_iteration(
    transition_probs: np.ndarray,
    rewards: np.ndarray,
    gamma: float = 1.0,
    theta: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Value iteration."""
    num_states = transition_probs.shape[0]
    num_actions = transition_probs.shape[1]
    values = np.zeros(num_states)

    while True:
        delta = 0.0
        for s in range(num_states):
            old_val = values[s]
            action_values = np.zeros(num_actions)
            for a in range(num_actions):
                for s_next in range(num_states):
                    action_values[a] += transition_probs[s, a, s_next] * (
                        rewards[s, a, s_next] + gamma * values[s_next]
                    )
            values[s] = action_values.max()
            delta = max(delta, abs(old_val - values[s]))
        if delta < theta:
            break

    # Extract greedy policy
    policy = policy_improvement(values, transition_probs, rewards, gamma)
    return values, policy


def policy_improvement(
    values: np.ndarray,
    transition_probs: np.ndarray,
    rewards: np.ndarray,
    gamma: float = 1.0,
) -> np.ndarray:
    """Extract greedy policy from value function."""
    num_states = transition_probs.shape[0]
    num_actions = transition_probs.shape[1]
    policy = np.zeros(num_states, dtype=int)

    for s in range(num_states):
        action_values = np.zeros(num_actions)
        for a in range(num_actions):
            for s_next in range(num_states):
                action_values[a] += transition_probs[s, a, s_next] * (
                    rewards[s, a, s_next] + gamma * values[s_next]
                )
        policy[s] = np.argmax(action_values)

    return policy


# ============================================================================
# Ch 5: Monte Carlo Methods
# ============================================================================


def first_visit_mc_prediction(
    episodes: list[list[tuple[int, int, float]]],
    num_states: int,
    gamma: float = 1.0,
) -> np.ndarray:
    """First-visit MC prediction."""
    values = np.zeros(num_states)
    returns_count = np.zeros(num_states)
    returns_sum = np.zeros(num_states)

    for episode in episodes:
        # Find the first visit index for each state
        first_visit = {}
        for t, (state, action, reward) in enumerate(episode):
            if state not in first_visit:
                first_visit[state] = t

        # Compute returns backwards
        G = 0.0
        for t in reversed(range(len(episode))):
            state, action, reward = episode[t]
            G = reward + gamma * G
            if first_visit[state] == t:
                returns_sum[state] += G
                returns_count[state] += 1

    mask = returns_count > 0
    values[mask] = returns_sum[mask] / returns_count[mask]
    return values


def mc_control_epsilon_greedy(
    episodes: list[list[tuple[int, int, float]]],
    num_states: int,
    num_actions: int,
    gamma: float = 1.0,
    epsilon: float = 0.1,
) -> tuple[np.ndarray, np.ndarray]:
    """On-policy first-visit MC control."""
    q_values = np.zeros((num_states, num_actions))
    returns_count = np.zeros((num_states, num_actions))
    returns_sum = np.zeros((num_states, num_actions))

    for episode in episodes:
        first_visit = {}
        for t, (state, action, reward) in enumerate(episode):
            if (state, action) not in first_visit:
                first_visit[(state, action)] = t

        G = 0.0
        for t in reversed(range(len(episode))):
            state, action, reward = episode[t]
            G = reward + gamma * G
            if first_visit[(state, action)] == t:
                returns_sum[state, action] += G
                returns_count[state, action] += 1

    mask = returns_count > 0
    q_values[mask] = returns_sum[mask] / returns_count[mask]
    policy = np.argmax(q_values, axis=1)
    return q_values, policy


# ============================================================================
# Ch 6: Temporal-Difference Learning
# ============================================================================


def td_zero_prediction(
    episodes: list[list[tuple[int, int, float, int]]],
    num_states: int,
    alpha: float = 0.1,
    gamma: float = 1.0,
) -> np.ndarray:
    """TD(0) prediction."""
    values = np.zeros(num_states)
    for episode in episodes:
        for state, action, reward, next_state in episode:
            td_target = reward + gamma * values[next_state]
            values[state] += alpha * (td_target - values[state])
    return values


def sarsa(
    episodes: list[list[tuple[int, int, float, int, int]]],
    num_states: int,
    num_actions: int,
    alpha: float = 0.1,
    gamma: float = 1.0,
) -> np.ndarray:
    """SARSA: on-policy TD control."""
    Q = np.zeros((num_states, num_actions))
    for episode in episodes:
        for state, action, reward, next_state, next_action in episode:
            td_target = reward + gamma * Q[next_state, next_action]
            Q[state, action] += alpha * (td_target - Q[state, action])
    return Q


def q_learning(
    episodes: list[list[tuple[int, int, float, int]]],
    num_states: int,
    num_actions: int,
    alpha: float = 0.1,
    gamma: float = 1.0,
) -> np.ndarray:
    """Q-learning: off-policy TD control."""
    Q = np.zeros((num_states, num_actions))
    for episode in episodes:
        for state, action, reward, next_state in episode:
            td_target = reward + gamma * np.max(Q[next_state])
            Q[state, action] += alpha * (td_target - Q[state, action])
    return Q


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
    """n-step TD prediction."""
    values = np.zeros(num_states)
    for episode in episodes:
        T = len(episode)
        states = [ep[0] for ep in episode]
        rewards = [ep[2] for ep in episode]
        # next_state after the last step
        terminal_next = episode[-1][3]

        for t in range(T):
            # Compute n-step return G_{t:t+n}
            G = 0.0
            for i in range(min(n, T - t)):
                G += (gamma ** i) * rewards[t + i]
            # Bootstrap if we haven't reached end of episode
            if t + n < T:
                G += (gamma ** n) * values[states[t + n]]
            elif t + n == T:
                # Bootstrap from terminal next state
                G += (gamma ** n) * values[terminal_next]
            # else: t + n > T, no bootstrap needed (episode ended)

            values[states[t]] += alpha * (G - values[states[t]])
    return values


# ============================================================================
# Ch 8: Planning and Learning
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
    """Dyna-Q."""
    if rng is None:
        rng = np.random.default_rng(42)

    Q = np.zeros((num_states, num_actions))
    # Model: model[(s, a)] = (r, s')
    model = {}

    for _ in range(num_episodes):
        state = 0
        done = False
        while not done:
            # Epsilon-greedy action selection
            if rng.random() < epsilon:
                action = rng.integers(num_actions)
            else:
                action = int(np.argmax(Q[state]))

            next_state, reward, done = env_step(state, action)

            # Direct RL: Q-learning update
            td_target = reward + gamma * np.max(Q[next_state]) * (1 - done)
            Q[state, action] += alpha * (td_target - Q[state, action])

            # Model learning
            model[(state, action)] = (reward, next_state, done)

            # Planning: replay from model
            if model:
                seen_pairs = list(model.keys())
                for _ in range(planning_steps):
                    idx = rng.integers(len(seen_pairs))
                    s, a = seen_pairs[idx]
                    r, s_next, d = model[(s, a)]
                    plan_target = r + gamma * np.max(Q[s_next]) * (1 - d)
                    Q[s, a] += alpha * (plan_target - Q[s, a])

            state = next_state

    return Q
