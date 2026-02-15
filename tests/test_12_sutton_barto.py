"""
Tests for Exercise 12: Tabular RL from Sutton & Barto

Tests verify implementations of epsilon-greedy, incremental update, UCB,
policy evaluation, value iteration, and policy improvement against
hand-computed expected values and known MDP solutions.
"""

import pytest
import numpy as np
import os
import sys

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from tests.conftest import _import_exercise

_mod = _import_exercise("12_sutton_barto")
epsilon_greedy_action = _mod.epsilon_greedy_action
incremental_update = _mod.incremental_update
ucb_action = _mod.ucb_action
policy_evaluation = _mod.policy_evaluation
value_iteration = _mod.value_iteration
policy_improvement = _mod.policy_improvement
first_visit_mc_prediction = _mod.first_visit_mc_prediction
mc_control_epsilon_greedy = _mod.mc_control_epsilon_greedy
td_zero_prediction = _mod.td_zero_prediction
sarsa = _mod.sarsa
q_learning = _mod.q_learning
n_step_td_prediction = _mod.n_step_td_prediction
dyna_q = _mod.dyna_q


# ============================================================================
# Helper: simple grid world MDP
# ============================================================================

def make_two_state_mdp():
    """A 2-state, 2-action deterministic MDP for testing.

    States: 0, 1
    Actions: 0 (stay), 1 (switch)

    From state 0:
        action 0 (stay): -> state 0, reward 1
        action 1 (switch): -> state 1, reward 0
    From state 1:
        action 0 (stay): -> state 1, reward 2
        action 1 (switch): -> state 0, reward 0
    """
    S, A = 2, 2
    P = np.zeros((S, A, S))
    R = np.zeros((S, A, S))

    # State 0, action 0 (stay) -> state 0, reward 1
    P[0, 0, 0] = 1.0
    R[0, 0, 0] = 1.0
    # State 0, action 1 (switch) -> state 1, reward 0
    P[0, 1, 1] = 1.0
    R[0, 1, 1] = 0.0
    # State 1, action 0 (stay) -> state 1, reward 2
    P[1, 0, 1] = 1.0
    R[1, 0, 1] = 2.0
    # State 1, action 1 (switch) -> state 0, reward 0
    P[1, 1, 0] = 1.0
    R[1, 1, 0] = 0.0

    return P, R


def make_three_state_corridor():
    """A simple 3-state corridor with a terminal absorbing state.

    States: 0, 1, 2 (state 2 is terminal/absorbing)
    Actions: 0 (left), 1 (right)

    State 0: left -> stay at 0 (reward 0), right -> go to 1 (reward 0)
    State 1: left -> go to 0 (reward 0), right -> go to 2 (reward 1)
    State 2 (terminal): both actions -> stay at 2 (reward 0)
    """
    S, A = 3, 2
    P = np.zeros((S, A, S))
    R = np.zeros((S, A, S))

    # State 0
    P[0, 0, 0] = 1.0  # left: stay
    P[0, 1, 1] = 1.0  # right: go to 1
    # State 1
    P[1, 0, 0] = 1.0  # left: go to 0
    P[1, 1, 2] = 1.0  # right: go to 2, reward 1
    R[1, 1, 2] = 1.0
    # State 2 (terminal, absorbing)
    P[2, 0, 2] = 1.0
    P[2, 1, 2] = 1.0

    return P, R


# ============================================================================
# Epsilon-Greedy Tests
# ============================================================================


class TestEpsilonGreedy:
    """Tests for epsilon-greedy action selection."""

    def test_greedy_selects_best(self):
        """With epsilon=0, should always select the best action."""
        q = np.array([1.0, 3.0, 2.0])
        rng = np.random.default_rng(42)
        for _ in range(20):
            assert epsilon_greedy_action(q, 0.0, rng) == 1

    def test_full_exploration(self):
        """With epsilon=1, should select all actions over many trials."""
        q = np.array([10.0, 0.0, 0.0, 0.0])
        rng = np.random.default_rng(42)
        actions = [epsilon_greedy_action(q, 1.0, rng) for _ in range(200)]
        # All actions should appear at least once
        assert set(actions) == {0, 1, 2, 3}

    def test_returns_valid_action(self):
        """Should always return an index in [0, k)."""
        q = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        rng = np.random.default_rng(42)
        for eps in [0.0, 0.1, 0.5, 1.0]:
            for _ in range(50):
                a = epsilon_greedy_action(q, eps, rng)
                assert 0 <= a < len(q)

    def test_tie_breaking(self):
        """When multiple actions share the max, should not always pick the first."""
        q = np.array([5.0, 5.0, 5.0])
        rng = np.random.default_rng(42)
        actions = [epsilon_greedy_action(q, 0.0, rng) for _ in range(100)]
        # With random tie-breaking, should see more than one action
        assert len(set(actions)) > 1

    def test_exploration_rate(self):
        """Empirical exploration rate should approximate epsilon."""
        q = np.array([100.0, 0.0, 0.0])  # action 0 clearly best
        rng = np.random.default_rng(42)
        eps = 0.3
        n = 5000
        actions = [epsilon_greedy_action(q, eps, rng) for _ in range(n)]
        explore_rate = sum(1 for a in actions if a != 0) / n
        # Should be roughly eps * (k-1)/k = 0.3 * 2/3 = 0.2
        assert 0.12 < explore_rate < 0.28


# ============================================================================
# Incremental Update Tests
# ============================================================================


class TestIncrementalUpdate:
    """Tests for the incremental update rule."""

    def test_basic(self):
        """Basic incremental update: Q + alpha * (R - Q)."""
        result = incremental_update(2.0, 4.0, 0.5)
        # 2.0 + 0.5 * (4.0 - 2.0) = 3.0
        assert abs(result - 3.0) < 1e-10

    def test_step_size_one(self):
        """With step_size=1, estimate should jump to target."""
        result = incremental_update(1.0, 5.0, 1.0)
        assert abs(result - 5.0) < 1e-10

    def test_step_size_zero(self):
        """With step_size=0, estimate should not change."""
        result = incremental_update(3.0, 100.0, 0.0)
        assert abs(result - 3.0) < 1e-10

    def test_sample_average(self):
        """Simulating sample average: step_size = 1/n converges to true mean."""
        values = [2.0, 4.0, 6.0, 8.0, 10.0]
        estimate = 0.0
        for n, v in enumerate(values, 1):
            estimate = incremental_update(estimate, v, 1.0 / n)
        expected = np.mean(values)
        assert abs(estimate - expected) < 1e-10

    def test_negative_values(self):
        """Should handle negative estimates and targets."""
        result = incremental_update(-3.0, -1.0, 0.25)
        # -3.0 + 0.25 * (-1.0 - (-3.0)) = -3.0 + 0.5 = -2.5
        assert abs(result - (-2.5)) < 1e-10


# ============================================================================
# UCB Tests
# ============================================================================


class TestUCB:
    """Tests for Upper Confidence Bound action selection."""

    def test_untried_actions_first(self):
        """Actions with count=0 should be selected before any others."""
        q = np.array([100.0, 0.0, 0.0])
        counts = np.array([5, 0, 0])
        # Should pick action 1 (first untried), not action 0 (highest Q)
        assert ucb_action(q, counts, t=6) == 1

    def test_all_tried_selects_by_ucb(self):
        """When all actions have been tried, should use UCB formula."""
        q = np.array([1.0, 1.0])
        counts = np.array([10, 1])  # action 1 has much higher bonus
        t = 11
        # UCB for action 0: 1.0 + 2*sqrt(ln(11)/10) ~ 1.0 + 0.98 = 1.98
        # UCB for action 1: 1.0 + 2*sqrt(ln(11)/1)  ~ 1.0 + 3.10 = 4.10
        assert ucb_action(q, counts, t, c=2.0) == 1

    def test_returns_valid_action(self):
        """Should return a valid action index."""
        q = np.array([1.0, 2.0, 3.0])
        counts = np.array([3, 3, 3])
        a = ucb_action(q, counts, t=10)
        assert 0 <= a < 3

    def test_high_q_wins_with_equal_counts(self):
        """With equal counts, the action with highest Q should win."""
        q = np.array([1.0, 5.0, 3.0])
        counts = np.array([10, 10, 10])
        assert ucb_action(q, counts, t=31) == 1


# ============================================================================
# Policy Evaluation Tests
# ============================================================================


class TestPolicyEvaluation:
    """Tests for iterative policy evaluation."""

    def test_two_state_stay_policy(self):
        """Evaluate 'always stay' policy on two-state MDP."""
        P, R = make_two_state_mdp()
        # Policy: always take action 0 (stay)
        policy = np.array([[1.0, 0.0], [1.0, 0.0]])
        gamma = 0.9

        values = policy_evaluation(P, R, policy, gamma=gamma)

        # State 0: always stay, reward 1 each step -> V = 1/(1-0.9) = 10
        # State 1: always stay, reward 2 each step -> V = 2/(1-0.9) = 20
        assert abs(values[0] - 10.0) < 1e-4
        assert abs(values[1] - 20.0) < 1e-4

    def test_corridor_uniform_policy(self):
        """Evaluate uniform random policy on 3-state corridor."""
        P, R = make_three_state_corridor()
        # Uniform: 50% left, 50% right
        policy = np.array([[0.5, 0.5], [0.5, 0.5], [0.5, 0.5]])
        gamma = 1.0

        values = policy_evaluation(P, R, policy, gamma=gamma)

        # State 2 (terminal absorbing, reward 0): V = 0
        assert abs(values[2] - 0.0) < 1e-4
        # State 1: 0.5 * V(0) + 0.5 * (1 + V(2)) = 0.5 * V(0) + 0.5
        # State 0: 0.5 * V(0) + 0.5 * V(1)
        # Solving: V(0) = 0.5 * V(0) + 0.5 * V(1) -> V(0) = V(1)
        #          V(1) = 0.5 * V(1) + 0.5 -> V(1) = 1.0
        assert abs(values[0] - 1.0) < 1e-4
        assert abs(values[1] - 1.0) < 1e-4

    def test_output_shape(self):
        """Output shape should be (S,)."""
        P, R = make_two_state_mdp()
        policy = np.array([[0.5, 0.5], [0.5, 0.5]])
        values = policy_evaluation(P, R, policy, gamma=0.9)
        assert values.shape == (2,)

    def test_gamma_zero(self):
        """With gamma=0, value should be the immediate expected reward."""
        P, R = make_two_state_mdp()
        policy = np.array([[1.0, 0.0], [1.0, 0.0]])  # always stay
        values = policy_evaluation(P, R, policy, gamma=0.0)
        # V(0) = 1.0, V(1) = 2.0 (just immediate reward, no future)
        assert abs(values[0] - 1.0) < 1e-4
        assert abs(values[1] - 2.0) < 1e-4


# ============================================================================
# Value Iteration Tests
# ============================================================================


class TestValueIteration:
    """Tests for value iteration."""

    def test_two_state_optimal(self):
        """Value iteration on two-state MDP should find optimal values."""
        P, R = make_two_state_mdp()
        gamma = 0.9

        values, policy = value_iteration(P, R, gamma=gamma)

        # Optimal: stay in state 1 (reward 2) forever -> V(1) = 20
        # From state 0, best is to switch to state 1: V(0) = 0 + 0.9*20 = 18
        assert abs(values[1] - 20.0) < 1e-3
        assert abs(values[0] - 18.0) < 1e-3
        # Optimal policy: state 0 -> switch (action 1), state 1 -> stay (action 0)
        assert policy[0] == 1
        assert policy[1] == 0

    def test_corridor_optimal(self):
        """Value iteration on corridor should find 'go right' policy."""
        P, R = make_three_state_corridor()
        gamma = 0.9  # discount so reaching goal sooner is preferred

        values, policy = value_iteration(P, R, gamma=gamma)

        # V(2) = 0 (terminal), V(1) = 1 + 0.9*0 = 1, V(0) = 0.9*V(1) = 0.9
        assert abs(values[2] - 0.0) < 1e-4
        assert abs(values[1] - 1.0) < 1e-4
        assert abs(values[0] - 0.9) < 1e-4
        # Policy: go right everywhere (discount breaks ties)
        assert policy[0] == 1
        assert policy[1] == 1

    def test_returns_correct_shapes(self):
        """Should return values of shape (S,) and policy of shape (S,)."""
        P, R = make_two_state_mdp()
        values, policy = value_iteration(P, R, gamma=0.9)
        assert values.shape == (2,)
        assert policy.shape == (2,)

    def test_deterministic_policy(self):
        """Returned policy should contain integer action indices."""
        P, R = make_three_state_corridor()
        _, policy = value_iteration(P, R, gamma=0.9)
        for a in policy:
            assert isinstance(int(a), int)
            assert 0 <= a < 2


# ============================================================================
# Policy Improvement Tests
# ============================================================================


class TestPolicyImprovement:
    """Tests for extracting greedy policy from a value function."""

    def test_two_state_greedy(self):
        """Given optimal values, should extract correct greedy policy."""
        P, R = make_two_state_mdp()
        # Suppose V(0) = 18, V(1) = 20 (the optimal values for gamma=0.9)
        values = np.array([18.0, 20.0])
        gamma = 0.9

        policy = policy_improvement(values, P, R, gamma=gamma)

        # State 0: stay gives 1 + 0.9*18 = 17.2, switch gives 0 + 0.9*20 = 18 -> switch
        # State 1: stay gives 2 + 0.9*20 = 20, switch gives 0 + 0.9*18 = 16.2 -> stay
        assert policy[0] == 1
        assert policy[1] == 0

    def test_corridor_greedy(self):
        """Given optimal corridor values, should extract 'go right'."""
        P, R = make_three_state_corridor()
        values = np.array([1.0, 1.0, 0.0])

        policy = policy_improvement(values, P, R, gamma=1.0)

        # State 0: left gives 0+1*1=1, right gives 0+1*1=1 -> tie, either ok
        # State 1: left gives 0+1*1=1, right gives 1+1*0=1 -> tie, either ok
        # Both actions are equally good with these exact values
        assert policy[0] in [0, 1]
        assert policy[1] in [0, 1]

    def test_output_shape(self):
        """Policy should have shape (S,) with integer actions."""
        P, R = make_two_state_mdp()
        values = np.array([5.0, 10.0])
        policy = policy_improvement(values, P, R, gamma=0.9)
        assert policy.shape == (2,)

    def test_consistent_with_value_iteration(self):
        """Policy from improvement should match policy from value iteration."""
        P, R = make_two_state_mdp()
        gamma = 0.9
        vi_values, vi_policy = value_iteration(P, R, gamma=gamma)
        pi_policy = policy_improvement(vi_values, P, R, gamma=gamma)
        np.testing.assert_array_equal(vi_policy, pi_policy)


# ============================================================================
# Helper: generate episodes for MC and TD tests
# ============================================================================

def make_corridor_episodes_mc():
    """Episodes for the 3-state corridor (state, action, reward).

    Optimal path: 0 -right-> 1 -right-> 2 (terminal, reward 1)
    """
    # Episode 1: optimal path
    ep1 = [(0, 1, 0.0), (1, 1, 1.0)]
    # Episode 2: wander then find goal
    ep2 = [(0, 1, 0.0), (1, 0, 0.0), (0, 1, 0.0), (1, 1, 1.0)]
    # Episode 3: optimal again
    ep3 = [(0, 1, 0.0), (1, 1, 1.0)]
    return [ep1, ep2, ep3]


def make_corridor_episodes_td():
    """Episodes for the 3-state corridor (state, action, reward, next_state).

    State 2 is terminal (absorbing with V=0).
    """
    ep1 = [(0, 1, 0.0, 1), (1, 1, 1.0, 2)]
    ep2 = [(0, 1, 0.0, 1), (1, 0, 0.0, 0), (0, 1, 0.0, 1), (1, 1, 1.0, 2)]
    ep3 = [(0, 1, 0.0, 1), (1, 1, 1.0, 2)]
    return [ep1, ep2, ep3]


def make_corridor_episodes_sarsa():
    """Episodes for SARSA: (state, action, reward, next_state, next_action)."""
    ep1 = [(0, 1, 0.0, 1, 1), (1, 1, 1.0, 2, 0)]
    ep2 = [(0, 1, 0.0, 1, 0), (1, 0, 0.0, 0, 1), (0, 1, 0.0, 1, 1), (1, 1, 1.0, 2, 0)]
    ep3 = [(0, 1, 0.0, 1, 1), (1, 1, 1.0, 2, 0)]
    return [ep1, ep2, ep3]


# ============================================================================
# First-Visit MC Prediction Tests (Ch 5)
# ============================================================================


class TestFirstVisitMCPrediction:
    """Tests for first-visit Monte Carlo prediction."""

    def test_simple_episodes(self):
        """MC prediction on corridor episodes with gamma=1."""
        episodes = make_corridor_episodes_mc()
        values = first_visit_mc_prediction(episodes, num_states=3, gamma=1.0)

        # State 0: visited in all 3 episodes
        #   ep1: G = 0 + 1 = 1, ep2: G = 0+0+0+1 = 1, ep3: G = 0+1 = 1 -> V(0) = 1.0
        assert abs(values[0] - 1.0) < 1e-6
        # State 1: first visit returns
        #   ep1: G = 1, ep2: first visit at t=1 G=0+0+1=1, ep3: G = 1 -> V(1) = 1.0
        assert abs(values[1] - 1.0) < 1e-6
        # State 2 never visited (terminal, episode ends)
        assert abs(values[2] - 0.0) < 1e-6

    def test_discounted(self):
        """MC prediction with gamma < 1."""
        episodes = [[(0, 0, 1.0), (1, 0, 1.0), (2, 0, 1.0)]]
        values = first_visit_mc_prediction(episodes, num_states=3, gamma=0.5)
        # G(0) = 1 + 0.5*1 + 0.25*1 = 1.75
        # G(1) = 1 + 0.5*1 = 1.5
        # G(2) = 1.0
        assert abs(values[0] - 1.75) < 1e-6
        assert abs(values[1] - 1.5) < 1e-6
        assert abs(values[2] - 1.0) < 1e-6

    def test_unvisited_states_are_zero(self):
        """States never visited should have value 0."""
        episodes = [[(0, 0, 5.0)]]
        values = first_visit_mc_prediction(episodes, num_states=5, gamma=1.0)
        assert abs(values[0] - 5.0) < 1e-6
        for s in range(1, 5):
            assert abs(values[s] - 0.0) < 1e-6

    def test_output_shape(self):
        """Output should have shape (num_states,)."""
        episodes = [[(0, 0, 1.0)]]
        values = first_visit_mc_prediction(episodes, num_states=4, gamma=1.0)
        assert values.shape == (4,)

    def test_first_visit_only(self):
        """Only the first visit to a state in an episode should count."""
        # State 0 is visited twice: at t=0 (G=1+0=1) and t=2 (G=0)
        # First-visit: only G=1 counts
        episodes = [[(0, 0, 1.0), (1, 0, 0.0), (0, 0, 0.0)]]
        values = first_visit_mc_prediction(episodes, num_states=2, gamma=1.0)
        # V(0) should be 1.0 (from first visit), not average of 1.0 and 0.0
        assert abs(values[0] - 1.0) < 1e-6


# ============================================================================
# MC Control Tests (Ch 5)
# ============================================================================


class TestMCControlEpsilonGreedy:
    """Tests for on-policy MC control."""

    def test_output_shapes(self):
        """Q-values and policy should have correct shapes."""
        episodes = make_corridor_episodes_mc()
        q, policy = mc_control_epsilon_greedy(episodes, num_states=3, num_actions=2)
        assert q.shape == (3, 2)
        assert policy.shape == (3,)

    def test_learns_right_action(self):
        """Given enough optimal episodes, should learn to go right."""
        # Many episodes that always go right
        episodes = [[(0, 1, 0.0), (1, 1, 1.0)] for _ in range(50)]
        q, policy = mc_control_epsilon_greedy(episodes, num_states=3, num_actions=2, gamma=1.0)
        # Q(0, right) should be higher than Q(0, left)
        assert q[0, 1] > q[0, 0]
        # Q(1, right) should be positive
        assert q[1, 1] > 0
        # Greedy policy should say "go right"
        assert policy[0] == 1
        assert policy[1] == 1

    def test_unvisited_pairs_are_zero(self):
        """Q-values for unvisited (s,a) pairs should be 0."""
        episodes = [[(0, 1, 1.0)]]
        q, _ = mc_control_epsilon_greedy(episodes, num_states=3, num_actions=2)
        assert abs(q[0, 0]) < 1e-6  # action 0 never taken
        assert abs(q[1, 0]) < 1e-6  # state 1 never visited
        assert abs(q[1, 1]) < 1e-6


# ============================================================================
# TD(0) Prediction Tests (Ch 6)
# ============================================================================


class TestTDZeroPrediction:
    """Tests for TD(0) prediction."""

    def test_single_transition(self):
        """Single transition should update the starting state."""
        episodes = [[(0, 0, 1.0, 1)]]  # state 0 -> reward 1 -> state 1
        values = td_zero_prediction(episodes, num_states=2, alpha=0.1, gamma=1.0)
        # V(0) = 0 + 0.1 * (1.0 + 1.0*0 - 0) = 0.1
        assert abs(values[0] - 0.1) < 1e-6
        assert abs(values[1] - 0.0) < 1e-6

    def test_repeated_episodes_converge(self):
        """Repeated episodes should converge toward true values."""
        # Deterministic: 0 -> 1 -> terminal(2), reward 1 at last step
        episodes = [[(0, 1, 0.0, 1), (1, 1, 1.0, 2)] for _ in range(200)]
        values = td_zero_prediction(episodes, num_states=3, alpha=0.05, gamma=1.0)
        # True V(0) = 1, V(1) = 1, V(2) = 0
        assert abs(values[0] - 1.0) < 0.15
        assert abs(values[1] - 1.0) < 0.1
        assert abs(values[2] - 0.0) < 1e-6

    def test_output_shape(self):
        """Output should be (num_states,)."""
        episodes = [[(0, 0, 1.0, 0)]]
        values = td_zero_prediction(episodes, num_states=5, alpha=0.1, gamma=1.0)
        assert values.shape == (5,)

    def test_alpha_controls_step_size(self):
        """Larger alpha should produce larger updates."""
        episodes = [[(0, 0, 1.0, 1)]]
        v_small = td_zero_prediction(episodes, num_states=2, alpha=0.01, gamma=1.0)
        v_large = td_zero_prediction(episodes, num_states=2, alpha=0.5, gamma=1.0)
        assert abs(v_large[0]) > abs(v_small[0])


# ============================================================================
# SARSA Tests (Ch 6)
# ============================================================================


class TestSARSA:
    """Tests for SARSA on-policy TD control."""

    def test_single_update(self):
        """Single SARSA step should update Q correctly."""
        # (s=0, a=1, r=1.0, s'=1, a'=0)
        episodes = [[(0, 1, 1.0, 1, 0)]]
        Q = sarsa(episodes, num_states=2, num_actions=2, alpha=0.1, gamma=1.0)
        # Q(0,1) = 0 + 0.1 * (1.0 + 1.0 * Q(1,0) - 0) = 0.1 * 1.0 = 0.1
        assert abs(Q[0, 1] - 0.1) < 1e-6
        # Everything else should be 0
        assert abs(Q[0, 0]) < 1e-6
        assert abs(Q[1, 0]) < 1e-6
        assert abs(Q[1, 1]) < 1e-6

    def test_output_shape(self):
        """Q should have shape (num_states, num_actions)."""
        episodes = [[(0, 0, 0.0, 0, 0)]]
        Q = sarsa(episodes, num_states=3, num_actions=2, alpha=0.1, gamma=1.0)
        assert Q.shape == (3, 2)

    def test_converges_with_many_episodes(self):
        """SARSA should converge on a simple problem."""
        # Corridor: always go right
        episodes = make_corridor_episodes_sarsa() * 100
        Q = sarsa(episodes, num_states=3, num_actions=2, alpha=0.05, gamma=1.0)
        # Q(1, right) should be close to 1 (immediate reward)
        assert Q[1, 1] > 0.5


# ============================================================================
# Q-Learning Tests (Ch 6)
# ============================================================================


class TestQLearning:
    """Tests for Q-learning off-policy TD control."""

    def test_single_update(self):
        """Single Q-learning step should use max over next actions."""
        episodes = [[(0, 1, 1.0, 1)]]
        Q = q_learning(episodes, num_states=2, num_actions=2, alpha=0.1, gamma=1.0)
        # Q(0,1) = 0 + 0.1 * (1.0 + 1.0 * max(Q(1,:)) - 0) = 0.1
        assert abs(Q[0, 1] - 0.1) < 1e-6

    def test_output_shape(self):
        """Q should have shape (num_states, num_actions)."""
        episodes = [[(0, 0, 0.0, 0)]]
        Q = q_learning(episodes, num_states=4, num_actions=3, alpha=0.1, gamma=1.0)
        assert Q.shape == (4, 3)

    def test_converges_to_optimal(self):
        """Q-learning should learn optimal Q on a simple corridor."""
        episodes = make_corridor_episodes_td() * 200
        Q = q_learning(episodes, num_states=3, num_actions=2, alpha=0.05, gamma=1.0)
        # Optimal: Q(1, right) ~ 1.0, Q(0, right) ~ 1.0
        assert Q[1, 1] > 0.5
        assert Q[0, 1] > 0.5
        # Going right should be preferred
        assert np.argmax(Q[0]) == 1
        assert np.argmax(Q[1]) == 1

    def test_off_policy_learns_from_suboptimal(self):
        """Q-learning should learn optimal Q even from suboptimal episodes."""
        # Episodes where agent sometimes goes left (suboptimal)
        episodes = [
            [(0, 0, 0.0, 0), (0, 1, 0.0, 1), (1, 1, 1.0, 2)],
            [(0, 1, 0.0, 1), (1, 0, 0.0, 0), (0, 1, 0.0, 1), (1, 1, 1.0, 2)],
        ] * 200
        Q = q_learning(episodes, num_states=3, num_actions=2, alpha=0.05, gamma=1.0)
        # Should still learn that going right is optimal
        assert np.argmax(Q[0]) == 1
        assert np.argmax(Q[1]) == 1


# ============================================================================
# n-step TD Prediction Tests (Ch 7)
# ============================================================================


class TestNStepTDPrediction:
    """Tests for n-step TD prediction."""

    def test_n1_equals_td0(self):
        """With n=1, n-step TD should give the same result as TD(0)."""
        episodes = make_corridor_episodes_td()
        v_td0 = td_zero_prediction(episodes, num_states=3, alpha=0.1, gamma=1.0)
        v_n1 = n_step_td_prediction(episodes, num_states=3, n=1, alpha=0.1, gamma=1.0)
        np.testing.assert_allclose(v_td0, v_n1, atol=1e-6)

    def test_output_shape(self):
        """Output should be (num_states,)."""
        episodes = [[(0, 0, 1.0, 1)]]
        values = n_step_td_prediction(episodes, num_states=3, n=2, alpha=0.1, gamma=1.0)
        assert values.shape == (3,)

    def test_converges(self):
        """n-step TD should converge on a simple problem."""
        episodes = make_corridor_episodes_td() * 200
        values = n_step_td_prediction(episodes, num_states=3, n=3, alpha=0.05, gamma=1.0)
        assert values[0] > 0.5
        assert values[1] > 0.5
        assert abs(values[2]) < 0.1


# ============================================================================
# Dyna-Q Tests (Ch 8)
# ============================================================================


def make_simple_env():
    """A simple deterministic 5-state corridor environment.

    States: 0, 1, 2, 3, 4 (state 4 is the goal)
    Actions: 0 (left), 1 (right)
    Start: state 0
    Goal: state 4 (reward +1, episode ends)
    """
    def env_step(state, action):
        if action == 1:  # right
            next_state = min(state + 1, 4)
        else:  # left
            next_state = max(state - 1, 0)
        done = next_state == 4
        reward = 1.0 if done else 0.0
        return next_state, reward, done
    return env_step


class TestDynaQ:
    """Tests for Dyna-Q."""

    def test_output_shape(self):
        """Q should have shape (num_states, num_actions)."""
        env_step = make_simple_env()
        Q = dyna_q(env_step, num_states=5, num_actions=2, num_episodes=5,
                   rng=np.random.default_rng(42))
        assert Q.shape == (5, 2)

    def test_learns_to_go_right(self):
        """Dyna-Q should learn that going right leads to the goal."""
        env_step = make_simple_env()
        Q = dyna_q(env_step, num_states=5, num_actions=2, num_episodes=50,
                   planning_steps=10, alpha=0.1, gamma=0.95, epsilon=0.1,
                   rng=np.random.default_rng(42))
        # For all non-terminal states, going right should be preferred
        for s in range(4):
            assert Q[s, 1] > Q[s, 0], f"State {s}: right ({Q[s,1]:.3f}) should beat left ({Q[s,0]:.3f})"

    def test_planning_helps(self):
        """More planning steps should lead to faster convergence."""
        env_step = make_simple_env()
        Q_no_plan = dyna_q(env_step, num_states=5, num_actions=2, num_episodes=10,
                           planning_steps=0, alpha=0.1, gamma=0.95, epsilon=0.1,
                           rng=np.random.default_rng(42))
        Q_with_plan = dyna_q(env_step, num_states=5, num_actions=2, num_episodes=10,
                             planning_steps=20, alpha=0.1, gamma=0.95, epsilon=0.1,
                             rng=np.random.default_rng(42))
        # With planning, Q-values for the right action should generally be higher
        # (better learned) after the same number of real episodes
        right_vals_no_plan = sum(Q_no_plan[s, 1] for s in range(4))
        right_vals_with_plan = sum(Q_with_plan[s, 1] for s in range(4))
        assert right_vals_with_plan > right_vals_no_plan
